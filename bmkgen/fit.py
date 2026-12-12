"""Search a project's configuration against the cheap judges, instead of one pipeline round per guess.

12-11/12 I ran this loop by hand a dozen times: change a scale or a container in the yaml, run the preflight,
run s5, read the rejection, change it again. Each pass is seconds and the answer is a handful of numbers, so
the loop belongs in a command. ST-2 L2's working scales came out of twelve preflight runs in fifteen seconds;
twelve positions for L3 took half a minute and ruled position out entirely.

    python -m bmkgen.cli fit projects/fine/fine_st2_l2.yaml \
        --set "assets[id=cup_mid].scale=0.46,0.50,0.54" --set "assets[id=cup_small].scale=0.30,0.336" [--s5]

Each --set is a dotted path into the project file and the values to try; every combination is checked. The
preflight (about a second, no GPU) runs first and anything it calls a problem is dropped without a word to a
host. With --s5 the survivors go through s5_layout, which is a couple of minutes on the layout host and is the
first judge that knows whether the arm can actually plan the task.

There is deliberately no model in here. Every judge is arithmetic or IK: what the colliders measure, what the
jaws open to, what the reach table says. A language model asked the same question answers in prose, cannot
check itself, and -- exec_doctor on 12-11 -- spends sim rounds on parameters when the problem is geometry.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, List, Optional, Tuple

import yaml


def _seg(node, s: str):
    """one path step: a key, [i], or [k=v]"""
    m = re.fullmatch(r"\[(\d+)\]", s)
    if m:
        return node[int(m.group(1))], int(m.group(1))
    m = re.fullmatch(r"\[(\w+)=([^\]]+)\]", s)
    if m:
        k, v = m.group(1), m.group(2)
        for i, x in enumerate(node):
            if str(x.get(k)) == v:
                return x, i
        raise KeyError(f"no item with {k}={v}")
    return node.get(s), s


def split_path(path: str) -> List[str]:
    return [p for p in re.split(r"\.|(?=\[)", path) if p]


def get_set(doc: dict, path: str, value=None, do_set=False):
    node, parts = doc, split_path(path)
    for s in parts[:-1]:
        nxt, _ = _seg(node, s)
        if nxt is None:
            if not do_set or s.startswith("["):
                raise KeyError(f"{path}: nothing at {s}")
            nxt = node[s] = {}        # a value the project file leaves to the defaults (a cloth spec, say)
        node = nxt
    last = parts[-1]
    m = re.fullmatch(r"\[(\d+)\]|\[(\w+)=([^\]]+)\]", last)
    if m:
        child, idx = _seg(node, last)
        if do_set:
            node[idx] = value
        return child
    if do_set:
        node[last] = value
    return node.get(last)


def _cast(s: str):
    s = s.strip()
    if s[:1] in "[{":                       # a list or a mapping, e.g. a cloth size [0.32,0.24]
        return yaml.safe_load(s)
    for f in (int, float):
        try:
            return f(s)
        except ValueError:
            pass
    if s in ("true", "false"):
        return s == "true"
    return s


def split_values(v: str) -> List[str]:
    """comma-separated, except inside brackets: '[0.32,0.24],[0.26,0.2]' is two values"""
    out, buf, depth = [], "", 0
    for ch in v:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(buf)
            buf = ""
            continue
        buf += ch
    out.append(buf)
    return [x for x in out if x.strip()]


def combos(sets: List[str]) -> Tuple[List[str], List[tuple]]:
    paths, vals = [], []
    for s in sets:
        path, _, v = s.rpartition("=")   # the last one: a selector such as [id=cup_mid] holds one too
        paths.append(path.strip())
        vals.append([_cast(x) for x in split_values(v)])
    return paths, list(itertools.product(*vals))


def apply(doc: dict, paths, combo) -> dict:
    d = copy.deepcopy(doc)
    for p, v in zip(paths, combo):
        get_set(d, p, v, do_set=True)
    return d


# A value the pipeline bakes into an artifact is invisible to a later stage unless that artifact is rebuilt:
# s0_ingest applies the project's asset `scale` to the ingested usd, so a scale probe that only runs s5 measures
# the geometry of the previous probe. 12-12: five of six probes came back identical before this was spotted.
FORCE_FOR = [("assets", ["s0_ingest"])]


def forced_stages(paths: List[str]) -> List[str]:
    out: List[str] = []
    for p in paths:
        head = split_path(p)[0] if split_path(p) else ""
        for pref, stages in FORCE_FOR:
            if head == pref:
                out += [s for s in stages if s not in out]
    return out


def _s5(path: str, force: Optional[List[str]] = None, log=print) -> Tuple[bool, str]:
    """s5_layout on this project file: the first judge that knows whether the task can be planned"""
    cmd = [sys.executable, "-m", "bmkgen.cli", "run", path, "--only", "s5_layout", "--yes"]
    if force:
        cmd += ["--force"] + list(force)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    out = r.stdout + r.stderr
    hit = [ln for ln in out.splitlines() if "layouts in" in ln or "plan rejected" in ln]
    got = 0
    for ln in hit:
        m = re.search(r"(\d+)/(\d+) layouts", ln)
        if m:
            got = int(m.group(1))
    why = ""
    for ln in hit:
        if "plan rejected" in ln:
            why = ln.split("plan rejected", 1)[1].strip()[:110]
            break
    return got > 0, (f"{got} layouts" + (f"; {why}" if not got and why else ""))


def run(project: str, sets: List[str], with_s5: bool = False, keep_notes: bool = False, log=print) -> int:
    from . import preflight
    doc = yaml.safe_load(open(project))
    paths, cs = combos(sets)
    log(f"{len(cs)} combination(s) of {', '.join(paths)}")
    ok: List[tuple] = []
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="bmkfit_")
    for combo in cs:
        d = apply(doc, paths, combo)
        f = os.path.join(tmp, os.path.basename(project))
        yaml.safe_dump(d, open(f, "w"), allow_unicode=True, sort_keys=False)
        lines = preflight.check(f)
        bad = [ln for ln in lines if not ln.startswith("NOTE")]
        tag = " ".join(f"{p.split('.')[-1].split('[')[0] or p}={v}" for p, v in zip(paths, combo))
        tag = " ".join(f"{v}" for v in combo) if len(tag) > 90 else tag
        if bad:
            log(f"  x  {tag}: {bad[0][:110]}")
            continue
        notes = "; ".join(ln[5:] for ln in lines if ln.startswith("NOTE") and "clears" in ln)
        log(f"  ok {tag}" + (f"  ({notes[:90]})" if notes and keep_notes else ""))
        ok.append((combo, f, notes))
    log(f"preflight: {len(ok)} of {len(cs)} in {time.time()-t0:.1f} s")
    if not with_s5 or not ok:
        return 0 if ok else 1
    passed = 0
    force = forced_stages(paths)
    if force:
        log(f"s5 probes rebuild {' '.join(force)} first: the pipeline bakes these values into an artifact")
    for combo, f, _ in ok:
        t1 = time.time()
        good, msg = _s5(f, force, log)
        tag = " ".join(str(v) for v in combo)
        log(f"  {'ok' if good else ' x'} s5 {tag}: {msg} ({time.time()-t1:.0f} s)")
        passed += good
    log(f"s5: {passed} of {len(ok)} plan")
    return 0 if passed else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("bmkgen fit")
    ap.add_argument("project")
    ap.add_argument("--set", action="append", default=[], dest="sets",
                    help="dotted path into the project file = comma-separated values to try, e.g. "
                         "'assets[id=cup_mid].scale=0.46,0.50'")
    ap.add_argument("--s5", action="store_true", help="also run s5_layout on everything the preflight passes")
    ap.add_argument("--notes", action="store_true", help="print the preflight's measurements for each survivor")
    a = ap.parse_args(argv)
    if not a.sets:
        ap.error("give at least one --set")
    return run(a.project, a.sets, a.s5, a.notes)


if __name__ == "__main__":
    sys.exit(main())
