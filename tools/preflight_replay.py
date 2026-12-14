#!/usr/bin/env python3
"""Replay a preflight check over every BMK on disk and measure it against what actually happened.

A check that refuses a task before the simulator runs is only worth having if it never refuses a task that
would have worked. Intuition is not evidence for that: the first version of grasp_gate looked obviously
correct and would have killed five working tasks (s1b had tried exactly one grasp kind on the lotion, it
failed, and five tasks holding that lotion each passed five layouts). This harness is what caught it, and
every check added from here goes through it before it is wired into a stage.

For each check it reports, over the tasks that have s8 results:
    true positives   refused, and the task never produced a passing layout
    FALSE POSITIVES  refused, but some layout of that task passed   <- must be zero to ship
    missed           no passing layout, and the check kept it anyway

Usage
    python3 tools/preflight_replay.py [--root <bmkgen_out>] [--check <name>] [--verbose]
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _assets(art: Path) -> dict:
    """the s1 / s1b annotations of a project, as s4 loads them"""
    from bmkgen.schema import AssetMeta
    from bmkgen.stages import s1b_physics
    out = {}
    for f in sorted((art / "s1_annotate").glob("*.json")):
        try:
            a = AssetMeta.load(s1b_physics.meta_path(art, f))
            out[a.asset_id] = a
        except Exception:
            continue
    return out


def _template_def(name: str) -> dict:
    from bmkgen import cap_tasks
    from bmkgen.templates import TEMPLATES
    return dict(cap_tasks.CAP_TEMPLATES.get(name) or TEMPLATES.get(name) or {})


def _registry_check(name):
    """a bmkgen/preflight.py check, fed what s4 feeds it: the task's template, bindings and skills, the assets"""
    def fn(art, info):
        from bmkgen import preflight
        spec = info.get("spec")
        if not spec:
            return None
        tp = _template_def(spec.get("template") or "")
        tp["skills"] = list(spec.get("skills") or tp.get("skills") or [])
        found = preflight.run(art, spec.get("template") or "", tp, dict(spec.get("bindings") or {}),
                              info["assets_meta"], only={name})
        if not found:
            return None
        return {"why": f"{name}: {str(found[0][1])[:120]}"}
    return fn


def _checks():
    from bmkgen import preflight
    return {c.name: _registry_check(c.name) for c in preflight.REGISTRY}


def summaries(root: Path):
    """every s8 summary on disk: projects sit both directly under bmkgen_out and one batch dir down (until 12-14
    only the second were read, which left 76 of 217 projects out). yl_* dirs are experiment copies of other
    projects and would count their tasks twice."""
    out = []
    for pat in ("*/artifacts/s8_oracle/*/*_summary.json", "*/*/artifacts/s8_oracle/*/*_summary.json"):
        out += [f for f in root.glob(pat) if not any(x.startswith("yl_") for x in f.relative_to(root).parts[:2])]
    return sorted(out)


def survey(root: Path) -> dict:
    """{(artifacts dir, task_id): {"ok", "fail", "assets", "spec", "assets_meta"}} for every task with s8 results"""
    tasks = collections.defaultdict(lambda: {"ok": 0, "fail": 0, "assets": set(), "spec": None, "assets_meta": {}})
    specs, metas = {}, {}
    for f in summaries(root):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        task_id, layout, art = f.parent.name, f.name[: -len("_summary.json")], f.parents[2]
        t = tasks[(art, task_id)]
        t["ok" if d.get("ok") else "fail"] += 1
        if art not in specs:
            try:
                specs[art] = {x["task_id"]: x for x in json.loads((art / "s4_tasks" / "tasks.json").read_text())}
            except Exception:
                specs[art] = {}
            metas[art] = _assets(art)
        t["spec"] = specs[art].get(task_id)
        t["assets_meta"] = metas[art]
        try:
            plan = json.loads((art / "s6_build" / task_id / f"{layout}_plan.json").read_text())
        except Exception:
            continue
        for st in plan.get("steps") or []:
            if st.get("asset_id"):
                t["assets"].add(st["asset_id"])
    return tasks


def replay(tasks: dict, name: str, fn, verbose: bool, blocking: bool = True) -> dict:
    tp, fp, missed = [], [], 0
    for (art, tid), info in tasks.items():
        try:
            v = fn(art, info)
        except Exception as e:
            v = None
            if verbose:
                print(f"  !! {tid}: {type(e).__name__}: {e}")
        if v:
            (fp if info["ok"] else tp).append((art, tid, info, v))
        elif not info["ok"]:
            missed += 1
    print(f"\n=== {name} ({'blocking' if blocking else 'warning'}): flags {len(tp) + len(fp)} of {len(tasks)} tasks")
    print(f"    true positives  {len(tp):3d}   (never produced a passing layout)")
    print(f"    FALSE POSITIVES {len(fp):3d}   {('<- must not block' if blocking else '(warning only)') if fp else 'none'}")
    print(f"    missed          {missed:3d}   (no passing layout, kept anyway)")
    for art, tid, info, v in sorted(tp, key=lambda x: -x[2]["fail"]):
        print("    TP %-30s %-24s %d failed  %s" % (str(art).split("/bmkgen_out/")[-1][:30], tid[:24],
                                                    info["fail"], str(v.get("why"))[:46]))
    for art, tid, info, v in fp:
        print("    FP %-30s %-24s %d ok      %s" % (str(art).split("/bmkgen_out/")[-1][:30], tid[:24],
                                                    info["ok"], str(v.get("why"))[:46]))
    return {"name": name, "tp": len(tp), "fp": len(fp), "missed": missed, "tasks": len(tasks), "blocking": blocking}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BMKROOT", "/geniesim_assets") + "/bmkgen_out")
    ap.add_argument("--check", default=None, help="one check by name (default: all)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    tasks = survey(Path(a.root))
    print(f"{len(tasks)} tasks with s8 results under {a.root}")
    checks = _checks()
    names = [a.check] if a.check else list(checks)
    from bmkgen import preflight
    out = [replay(tasks, n, checks[n], a.verbose, preflight.BY_NAME[n].blocking) for n in names]
    bad = [r for r in out if r["fp"] and r["blocking"]]
    print("\n%d check(s) replayed; %d blocking with false positives" % (len(out), len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
