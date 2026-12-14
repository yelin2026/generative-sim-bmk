"""Run s5's heavy passes on another machine over ssh (project `layout.host`): the layout sampling (s5_layout
_fill_parallel, CPU) and the genie IK recheck (reach_check expand, geniesim python). The workstation is shared and often
at load 60-140; the 4-GPU devbox has 256 idle cores.

    layout:
      host: gpu4                     # local (default) | an ssh host of the site file (bmkgen/sitecfg.py) or a layout.remote entry
      verify_host: gpu4              # where verify_expand runs (default: host)
      remote:                   # optional overrides per host
        gpu4: {workers: 64, verify_procs: 48}

What is shipped (one tar stream through ssh into <root>/bmkgen_s5_<stamp>_<pid>, removed afterwards): the bmkgen
package, the upstream artifacts s5 reads (s0_ingest metas, s1_annotate, s1b_physics, s2_scene, s3_robot), the IRM
cache, and the job (project section, task states). Absolute host paths in those JSON files are rewritten with the
host's path_map (assets / genie_sim mirrors there; the out dir -> the job dir). Before sampling the remote side
compares the content digest of everything it reads from outside the out dir (scene layers, asset files, URDF) with the
workstation's: a stale mirror aborts the remote pass (s5 then samples locally) instead of producing other layouts.
Results come back as xz-compressed JSON (layouts with numpy types kept, rng state, seed buffer) and are merged into the task states, so the stage
writes its outputs exactly as a local run. Draws are pure functions of (task, seed): a remote run gives the same
layouts as a local one (same numpy / scipy versions on both venvs).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
from . import sitecfg  # noqa: E402

# Per-host config from the site (bmkgen/sitecfg.py, hosts.<name>: bmkgen_python -> python, isaac_python, tmp_root ->
# root, path_map, isaac_path_map, genie_versions, s5_workers -> workers, s5_verify_procs -> verify_procs). 4-GPU devbox (site defaults):
# 80 tasks: 64 workers 107 s, 248 workers 159 s. Capped at 64 / 48 (2026-11-28): bursts of hundreds of processes plus
# Isaac starts hit the devbox pid limit set outside the container (pids.events max 7500; Kit then dies with
# std::system_error "Resource temporarily unavailable" creating a thread)
# genie_versions: genie_sim version dirs a batch left there (tools/sim_host_run.sh --genie-sync); used by verify when the
# workstation version is among them, else the shared /workspace copy, if its digest matches
REMOTE_DEFAULTS = sitecfg.remote_defaults()
ART_DIRS = ("s0_ingest", "s1_annotate", "s1b_physics", "s2_scene", "s3_robot")
TIMEOUT_S = 4 * 3600
ONE_THREAD = ("OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "
              "NUMEXPR_NUM_THREADS=1")   # one math-library thread per worker / verify process (devbox pid limit)


def remote_cfg(w, host: str) -> dict:
    c = dict(REMOTE_DEFAULTS.get(sitecfg.canon_host(host), {}))      # old host names through site host_aliases
    c.update(((w.cfg.get("remote") or {}).get(host)) or {})
    if not c.get("python") or not c.get("root"):
        raise RuntimeError(f"layout.host {host!r}: no remote config (python, root, path_map) in layout.remote or the site file (bmkgen/sitecfg.py hosts)")
    return c


# ----------------------------------------------------------------------------- transport
def _remap(text: str, pairs) -> str:
    """replace path prefixes (longest first, only whole path components: /a/b does not touch /a/bb)"""
    import re
    for a, b in sorted(pairs, key=lambda p: -len(p[0])):
        text = re.sub(re.escape(a) + r"(?=[/\"'\s]|$)", lambda m: b, text)
    return text


def _tar_job(entries) -> bytes:
    """entries: [(arcname, bytes)] -> tar.gz bytes (the workstation -> devbox link moves ~1.5 MB/s)"""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=3) as tf:
        for name, data in entries:
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), int(time.time()), 0o644
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _remote_out(out, rdir: str, path_map) -> tuple:
    """(remote out dir, shell suffix making its links). s0 assets reference their source USDs relative to the out dir
    (e.g. @../../../../../background/...@ from <assets_root>/bmkgen_out/<project>/artifacts/s0_ingest/<id>/): when
    the workstation out dir sits under a path_map prefix (the assets root), the job keeps the same relative position
    under <rdir>/root and links the other top-level entries of the remote mirror next to it, so those references
    resolve (before 11-29 they pointed into the shared tmp dir: "Could not open asset" for the microwave)"""
    out = str(out).rstrip("/")
    for loc, rem in path_map:
        loc = str(loc).rstrip("/")
        if out.startswith(loc + "/"):
            rel = out[len(loc) + 1:]
            top = rel.split("/", 1)[0]
            q = shlex.quote
            root = f"{rdir}/root"
            links = (f" && mkdir -p {q(root)} && for e in {q(str(rem).rstrip('/'))}/*; do n=$(basename \"$e\"); "
                     f"[ \"$n\" = {q(top)} ] || ln -sfn \"$e\" {q(root)}/\"$n\"; done")
            return f"{root}/{rel}", links
    return f"{rdir}/out", ""


def _code_entries() -> list:
    out = []
    for f in sorted((REPO / "bmkgen").rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts and f.suffix in (".py", ".json", ".yaml", ".txt", ".urdf", ".usda"):
            out.append((f"code/{f.relative_to(REPO)}", f.read_bytes()))
    from . import robot_api              # robot plugin packages (robots/<repo>/bmk_robot_*): the remote run loads them too
    out += [(f"code/{rel}", b) for rel, b in robot_api.plugin_code_entries()]
    return out


_CODE_DIRS: Dict[tuple, str] = {}      # (host, code dir) known complete there (this process)


def _code_dir(host: str, rc: dict, log=print) -> str:
    """the bmkgen package on host under <root>/code_cache/<content sha>/code, shipped once per code version.
    12-14: every s5 call shipped the package (202 files, 1.1 MB tgz) into a fresh job dir on CPFS and removed it
    afterwards: 3-7 s a call of tar + small-file writes, ~900 calls on 12-10..13 for the cloth verify alone. A
    version appears atomically (unpacked beside it, .ok written, then renamed), so a reader never sees half a tree;
    two writers racing keep the first."""
    entries = _code_entries()
    h = hashlib.sha256()
    for name, data in entries:
        h.update(name.encode() + b"\0" + data + b"\0")
    d = f"{rc['root'].rstrip('/')}/code_cache/{h.hexdigest()[:16]}"
    key = (host, d)
    if key in _CODE_DIRS:
        return d
    q = shlex.quote
    tmp = f"{d}.tmp_{os.getpid()}_{int(time.time())}"
    t0 = time.time()
    out = _ssh(host, f"if [ -e {q(d)}/.ok ]; then cat >/dev/null; echo HAVE; else rm -rf {q(tmp)} && mkdir -p {q(tmp)} && "
                     f"tar -C {q(tmp)} -xzf - && touch {q(tmp)}/.ok && "
                     f"{{ mv -T {q(tmp)} {q(d)} 2>/dev/null || rm -rf {q(tmp)}; }}; echo SHIPPED; fi",
               _tar_job(entries), timeout=900)
    if "SHIPPED" in out:
        log(f"[s5] code {Path(d).name} shipped to {host} ({time.time() - t0:.0f} s)")
    _CODE_DIRS[key] = d
    return d


def _ssh(host: str, cmd: str, data: Optional[bytes] = None, timeout: float = 600, log=None) -> str:
    """run cmd on host (bash -lc), stdin = data; streams the output to log when given; raises on failure"""
    p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", host,
                          "bash -c " + shlex.quote(cmd)], stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if data is not None:
        p.stdin.write(data)
        p.stdin.close()
    lines, t0 = [], time.time()
    for raw in p.stdout:
        line = raw.decode(errors="replace").rstrip()
        lines.append(line)
        if log:
            log(f"[{host}] {line}")
        if time.time() - t0 > timeout:
            p.kill()
            raise TimeoutError(f"ssh {host}: {cmd[:80]} > {timeout} s")
    rc = p.wait()
    if rc:
        raise RuntimeError(f"ssh {host} exit {rc}: {' | '.join(lines[-6:])[-600:]}")
    return "\n".join(lines)


def _fetch(host: str, path: str, raw: bool = False) -> bytes:
    """file content from host (gzip on the wire unless raw: already compressed)"""
    import gzip
    cmd = f"cat {shlex.quote(path)}" if raw else f"gzip -6 -c {shlex.quote(path)}"
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], capture_output=True, timeout=1800)
    if r.returncode:
        raise RuntimeError(f"fetch {host}:{path} failed: {r.stderr.decode(errors='replace')[-300:]}")
    return r.stdout if raw else gzip.decompress(r.stdout)


def _cleanup(host: str, rdir: str):
    """remove the job dir in the background (CPFS deletes are slow; nothing waits for them)"""
    try:
        subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"nohup rm -rf {shlex.quote(rdir)} >/dev/null 2>&1 &"],
                       timeout=60, capture_output=True)
    except Exception:  # noqa: BLE001
        pass


def _job_dir(rc: dict) -> str:
    return f"{rc['root'].rstrip('/')}/bmkgen_s5_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"


# ----------------------------------------------------------------------------- inputs digest
def _tree_sha(p: Path) -> str:
    h = hashlib.sha256()
    if p.is_dir():
        for f in sorted(x for x in p.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
            h.update(str(f.relative_to(p)).encode())
            h.update(hashlib.sha256(f.read_bytes()).digest())
    elif p.exists():
        h.update(hashlib.sha256(p.read_bytes()).digest())
    else:
        h.update(b"missing")
    return h.hexdigest()[:16]


def inputs_digest(raw: dict, card_urdf: Optional[str]) -> dict:
    """content digest of what s5 reads from outside the out dir (paths as this machine sees them)"""
    from . import primitives
    d = {"assets": {a.get("id"): _tree_sha(Path(a["path"])) for a in raw.get("assets") or [] if a.get("path")},
         "urdf": _tree_sha(Path(card_urdf)) if card_urdf else None}
    usd = (raw.get("scene") or {}).get("usd")
    if usd and ((raw.get("layout") or {}).get("drive_clearance", True)):
        d["scene"] = primitives.scene_key(usd)
    return d


# ----------------------------------------------------------------------------- state encoding
def _tag(o):
    """JSON-able copy that keeps numpy scalars / arrays typed (Layout.to_dict rounds python floats to 6 digits but writes
    numpy scalars in full, so the type must survive the trip for the stage to save the same files)"""
    import numpy as np
    if isinstance(o, np.ndarray):
        return {"__nd__": o.dtype.str, "v": o.tolist()}
    if isinstance(o, np.generic):
        return {"__np__": o.dtype.str, "v": o.item()}
    if isinstance(o, dict):
        return {k: _tag(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_tag(v) for v in o]
    return o


def _untag(o):
    import numpy as np
    if isinstance(o, dict):
        if "__np__" in o and len(o) == 2:
            return np.dtype(o["__np__"]).type(o["v"])
        if "__nd__" in o and len(o) == 2:
            return np.asarray(o["v"], dtype=np.dtype(o["__nd__"]))
        return {k: _untag(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_untag(v) for v in o]
    return o


def _pk(layouts) -> list:
    """layouts as exact JSON (no machine paths in layouts); compressed ~40x by xz with the rest of the result (the
    devbox -> workstation direction moves only tens of KB/s)"""
    import dataclasses as dc
    return [_tag(dc.asdict(L)) for L in layouts]


def _unpk(d: list) -> list:
    from .schema import Layout
    return [Layout.from_dict(_untag(x)) for x in d]


def encode_states(states: Dict[str, dict], ids: List[str]) -> dict:
    out = {}
    for tid in ids:
        st = states[tid]
        out[tid] = {"task": st["task"].to_dict(), "acc": _pk(st["acc"]), "rej": st["rej"],
                    "tries": st["tries"], "done": st["done"], "skip": st.get("skip") or {},
                    "tries_cap": st.get("tries_cap"), "rng": st["rng"].bit_generator.state,
                    "seed_buf": list(st.get("seed_buf") or [])}
        if st.get("want") is not None:          # s5 verify refill target (verify_refill_want) and its genie stats
            out[tid]["want"] = int(st["want"])
        if st.get("vstat"):
            out[tid]["vstat"] = list(st["vstat"])
        for k in ("feas", "feas_new"):          # layout.feas_prior labelled draws (the gate data travels along)
            if st.get(k):
                out[tid][k] = list(st[k])
    return out


def decode_state(d: dict) -> dict:
    import numpy as np
    from .schema import TaskSpec
    rng = np.random.default_rng()
    rng.bit_generator.state = d["rng"]
    st = {"task": TaskSpec.from_dict(d["task"]), "acc": _unpk(d["acc"]), "rej": dict(d["rej"]),
          "tries": int(d["tries"]), "done": bool(d["done"]), "skip": d.get("skip") or {}, "rng": rng,
          "seed_buf": list(d.get("seed_buf") or [])}
    if d.get("tries_cap"):
        st["tries_cap"] = d["tries_cap"]
    if d.get("want") is not None:
        st["want"] = int(d["want"])
    if d.get("vstat"):
        st["vstat"] = [int(x) for x in d["vstat"]]
    if d.get("feas"):
        st["feas"] = [(f, int(y)) for f, y in d["feas"]]
    if d.get("feas_new"):
        st["feas_new"] = list(d["feas_new"])
    return st


# ----------------------------------------------------------------------------- host side
def fill(ctx, w, states: Dict[str, dict], ids: List[str], log=print):
    """sample the tasks `ids` on layout.host; merges the results into states (raises on any failure)"""
    host = w.cfg["host"]
    rc = remote_cfg(w, host)
    host = rc.get("ssh") or host                       # the ssh target of that site host
    t0 = time.time()
    raw = json.loads(json.dumps(getattr(ctx.p, "raw", None) or {}, default=str))
    raw.setdefault("layout", {})["host"] = "local"
    raw["layout"]["verify_host"] = "local"
    card_urdf = getattr(w.card, "urdf", None) if w.card is not None else None
    job = {"project": raw, "ids": ids, "states": encode_states(states, ids), "workers": int(rc.get("workers") or 0),
           "digest": inputs_digest(raw, card_urdf)}
    rdir = _job_dir(rc)
    rout, links = _remote_out(ctx.out, rdir, rc.get("path_map") or [])
    pairs = [[str(ctx.out), rout]] + [list(p) for p in rc.get("path_map") or []]
    job["out"] = rout[len(rdir) + 1:]          # job-relative out dir (the remote side reads it)
    code = _code_dir(host, rc, log)
    entries = []
    for sub in ART_DIRS:
        for f in sorted((ctx.art / sub).rglob("*")) if (ctx.art / sub).exists() else []:
            if not f.is_file():
                continue
            data = f.read_bytes()
            if f.suffix == ".json":
                data = _remap(data.decode(), pairs).encode()
            entries.append((f"{rout[len(rdir) + 1:]}/artifacts/{f.relative_to(ctx.art)}", data))
    for f in sorted((ctx.out / "irm_cache").glob("*.npz")) if (ctx.out / "irm_cache").exists() else []:
        entries.append((f"{rout[len(rdir) + 1:]}/irm_cache/{f.name}", f.read_bytes()))
    entries.append(("job.json", _remap(json.dumps(job), pairs).encode()))
    blob = _tar_job(entries)
    q = shlex.quote
    try:
        _ssh(host, f"mkdir -p {q(rdir)} && tar -C {q(rdir)} -xzf -" + links, blob, timeout=900)
        log(f"[s5] remote {host}: shipped {len(blob) / 1e6:.1f} MB to {rdir} ({time.time() - t0:.0f} s); sampling {len(ids)} tasks")
        _ssh(host, f"cd {q(code)}/code && {ONE_THREAD} BMKGEN_SCENE_CACHE={q(rc['root'])}/scene_cache {rc['python']} -u -m bmkgen.s5_remote "
                   f"--fill {q(rdir)}/job.json --out {q(rdir)}/result.json.xz", timeout=TIMEOUT_S, log=log)
        t1 = time.time()
        import lzma
        res = json.loads(_remap(lzma.decompress(_fetch(host, f"{rdir}/result.json.xz", raw=True)).decode(), [[rout, str(ctx.out)]]))
        log(f"[s5] remote {host}: result fetched ({time.time() - t1:.0f} s)")
    finally:
        _cleanup(host, rdir)
    for tid, d in res["states"].items():
        states[tid] = decode_state(d)
    log(f"[s5] remote {host}: {len(ids)} tasks in {time.time() - t0:.0f} s ({res.get('sample_s')} s sampling, "
        f"{res.get('workers')} workers)")


def verify(ctx, w, plans: Dict[str, dict], scene: Optional[str], log=print) -> Dict[str, dict]:
    """reach_check expand of the plans on layout.verify_host in the geniesim python there; same result format as
    reach_check.verify"""
    host = w.cfg.get("verify_host") or w.cfg.get("host")
    rc = remote_cfg(w, host)
    host = rc.get("ssh") or host                       # the ssh target of that site host
    if not rc.get("isaac_python"):
        raise RuntimeError(f"verify_host {host!r}: no isaac_python configured")
    t0 = time.time()
    rdir = _job_dir(rc)
    pairs = [list(p) for p in rc.get("isaac_path_map") or []]
    code = _code_dir(host, rc, log)
    entries = [("expand_in.json", _remap(json.dumps([{"key": k, "plan": p} for k, p in plans.items()]),
                                                           pairs).encode())]
    procs = int(w.cfg.get("verify_procs") or rc.get("verify_procs") or 64)
    sc = f"--scene {shlex.quote(_remap(scene, pairs))}" if scene else ""
    if w.cfg.get("plan_timeout_s") is not None:
        sc += f" --plan-timeout {float(w.cfg['plan_timeout_s']):g}"
    q = shlex.quote
    from . import sim_version
    sv = sim_version.describe(ctx.p.raw)
    entries.append(("sim_spec.json", json.dumps(sim_version.spec(ctx.p.raw)).encode()))
    try:
        _ssh(host, f"mkdir -p {q(rdir)} && tar -C {q(rdir)} -xzf -", _tar_job(entries), timeout=900)
        groot = _remote_genie(host, rc, rdir, sv, log, code=code)
        _ssh(host, f"cd {q(code)}/code && {ONE_THREAD} BMKGEN_GENIE_ROOT={q(groot)} BMKGEN_SCENE_CACHE={q(rc['root'])}/scene_cache_isaac {rc['isaac_python']} -u -m "
                   f"bmkgen.reach_check --expand {q(rdir)}/expand_in.json --out {q(rdir)}/expand_out.json --procs {procs} {sc}",
             timeout=TIMEOUT_S, log=lambda m: log(m) if ("] [" in m or "Error" in m or "Traceback" in m) else None)
        res = json.loads(_fetch(host, f"{rdir}/expand_out.json").decode())
    finally:
        _cleanup(host, rdir)
    secs = sorted(v.get("sec", 0) for v in res.values())
    log(f"[reach_check] expand on {host}: {sum(v['ok'] for v in res.values())}/{len(res)} plannable "
        f"({time.time() - t0:.0f} s, {procs} procs, per plan median {secs[len(secs) // 2] if secs else 0} s, max {secs[-1] if secs else 0} s)")
    return res


def _remote_genie(host: str, rc: dict, rdir: str, sv: dict, log=print, code: Optional[str] = None) -> str:
    """the genie_sim tree on host whose digest is the workstation's sim version (bmkgen/sim_version.py): the batch
    version dir <genie_versions>/<id> when one exists, else the shared /workspace copy; raises when it differs (the
    caller then verifies in the local container: genie's IK there is the version s6 built for)"""
    q = shlex.quote
    gv = f"{rc['genie_versions']}/{sv.get('id')}" if rc.get("genie_versions") and sv.get("id") else ""
    out = _ssh(host, f"G=/workspace; V={q(gv)}; if [ -n \"$V\" ] && [ -e \"$V/.bmkgen_ok\" ]; then G=$V; fi; echo ROOT=$G; "
                     f"python3 {q(code or rdir)}/code/bmkgen/sim_version.py digest --spec {q(rdir)}/sim_spec.json --genie \"$G\"",
               timeout=300)
    root = next((ln[5:] for ln in out.splitlines() if ln.startswith("ROOT=")), "/workspace")
    js = next((ln for ln in reversed(out.splitlines()) if ln.startswith("{")), "{}")
    got = (json.loads(js).get("genie") or {}).get("digest")
    want = (sv.get("genie") or {}).get("digest")
    if not want or got != want:
        raise RuntimeError(f"genie_sim on {host} ({root}) is not sim version {sv.get('id')}: genie digest "
                           f"{str(got)[:12]} vs workstation {str(want)[:12]}")
    log(f"[s5] genie_sim on {host}: {root} matches sim version {sv.get('id')}")
    return root


# ----------------------------------------------------------------------------- remote side
def _remote_fill(job_path: str, out_path: str):
    from types import SimpleNamespace

    from .pipeline import Project
    from .stages import s5_layout as S5
    import dataclasses as dc
    t0 = time.time()
    job = json.loads(Path(job_path).read_text())
    raw = job["project"]
    fields = {f.name for f in dc.fields(Project)}
    proj = Project(**{k: v for k, v in raw.items() if k in fields})
    proj.raw = raw
    out = Path(job_path).parent / job.get("out", "out")

    class _Review:
        items: dict = {}

        def add(self, *a, **k):
            pass

    ctx = SimpleNamespace(p=proj, out=out, art=out / "artifacts", local=lambda p: p, log=lambda m: print(m, flush=True),
                          review=_Review())
    w = S5.World(ctx)
    dg = inputs_digest(raw, getattr(w.card, "urdf", None) if w.card is not None else None)
    if dg != job["digest"]:
        bad = {k: (job["digest"].get(k), dg.get(k)) for k in set(dg) | set(job["digest"]) if dg.get(k) != job["digest"].get(k)}
        raise SystemExit(f"[s5_remote] inputs differ from the workstation (sync the mirror): {json.dumps(bad)[:800]}")
    if w.cfg.get("plan_check"):
        w.scene()
        w.irm_map()
    states = {tid: decode_state(d) for tid, d in job["states"].items()}
    workers = int(job.get("workers") or 0) or max(1, (os.cpu_count() or 9) - 8)
    t1 = time.time()
    S5._fill_parallel(w, states, list(job["ids"]), workers, ctx.log)
    res = {"states": encode_states(states, list(job["ids"])), "workers": workers, "sample_s": round(time.time() - t1, 1),
           "setup_s": round(t1 - t0, 1)}
    import lzma
    txt = json.dumps(res)
    Path(out_path).write_bytes(lzma.compress(txt.encode(), preset=6))
    print(f"[s5_remote] done: setup {t1 - t0:.0f} s, sampling {time.time() - t1:.0f} s, {workers} workers, "
          f"result {len(txt) / 1e6:.1f} MB ({Path(out_path).stat().st_size / 1e3:.0f} KB xz)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill", required=True, help="job.json written by s5_remote.fill")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    _remote_fill(a.fill, a.out)
    sys.stdout.flush()
    os._exit(0)          # skip the interpreter teardown of the forked pool / scene cloud / IRM (nothing left to flush)


if __name__ == "__main__":
    sys.path.insert(0, str(REPO))
    main()
