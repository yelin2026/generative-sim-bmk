"""Offline posture statistics over existing BMK reference trajectories (s8 runs/*/steps.json).

    python3 tools/posture_stats.py [project glob ...] [--root ~/codes/genie_sim_assets/bmkgen_out] [--out raw.json]
                                   [--md table.md]

One row per (project, genie task) = the newest run dir with a steps.json (the executed reference solution of the
layout). For every moving arm: the raw per-trajectory extremes of every posture quantity (no thresholds) and the
result of bmkgen.posture.check_segments with the current rules (rules.POSTURE_RULES). Prints the rejection rate of
each criterion alone and of all together, overall and per project family; --md writes that table as markdown.
These are the numbers the thresholds in rules.POSTURE_RULES were chosen from (docs/posture.md).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmkgen import posture as PO  # noqa: E402

GENIE_ASSETS = os.path.expanduser("~/codes/genie_sim_assets")
G2_URDF = os.path.expanduser("~/codes/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/"
                             "G2_crsB_90D/G2_crsB_90D.urdf")


def host(p: str) -> str:
    return p.replace("/geniesim_assets", GENIE_ASSETS, 1) if p.startswith("/geniesim_assets") else p


def raw(pa: PO.Posture, Q7) -> dict:
    """per-frame raw quantities (torso frame): elbow / hand height over the shoulder, hand x, across-midline y,
    elbow offset angle from the outward horizontal (where the offset > 4 cm), joints (left arm mirrored)"""
    P = pa.points(Q7)
    S, E, W, C = P["shoulder"], P["elbow"], P["wrist"], P["hand"]
    hand_up = np.maximum(W[:, 2], C[:, 2]) - S[:, 2]
    d = W - S
    t = np.clip(np.einsum("ij,ij->i", E - S, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-9), 0, 1)
    v = E - (S + d * t[:, None])
    ang = np.degrees(np.arctan2(v[:, 2], pa.sgn * v[:, 1]))
    return {"elbow_up": E[:, 2] - S[:, 2], "elbow_rel": E[:, 2] - S[:, 2] - np.maximum(0, hand_up),
            "hand_up": hand_up, "hand_x": np.minimum(W[:, 0], C[:, 0]), "cross": -pa.sgn * C[:, 1],
            "flip_ang": np.where(np.linalg.norm(v, axis=1) > 0.04, ang, -180.0), "flip_up": v[:, 2],
            **{f"|q{k}|": np.abs(Q7[:, k - 1]) for k in range(1, 8)}}


def collect(projects, root) -> list:
    rows, arms = [], {}
    for pat in projects:
        for pd in sorted(glob.glob(os.path.join(root, pat))):
            newest = {}
            for f in sorted(glob.glob(os.path.join(pd, "runs", "*", "*", "steps.json"))):
                newest[Path(f).parent.parent.name] = f          # time-stamped run dirs: the last one per task wins
            for task, f in sorted(newest.items()):
                rd = Path(f).parent
                try:
                    plan_f = next(host(json.loads(l)["plan"]) for l in open(rd / "server_log.jsonl")
                                  if json.loads(l).get("event") == "connect")
                    plan = json.loads(Path(plan_f).read_text())
                    steps = json.loads(Path(f).read_text())
                    card = json.loads((Path(pd) / "artifacts" / "s3_robot" / "robot_card.json").read_text())
                except Exception as ex:  # noqa: BLE001
                    print(f"skip {rd}: {type(ex).__name__} {ex}"[:200])
                    continue
                if not str(card.get("robot_id", "")).lower().startswith("g2"):
                    continue
                urdf = card.get("urdf") or ""
                urdf = urdf if os.path.isfile(urdf) else G2_URDF
                segs = PO.jt_segments(steps)
                if not segs:
                    continue
                key = (urdf, tuple(np.round(plan["init_state"]["body_state"], 4)))
                if key not in arms:
                    arms[key] = PO.arms_for_plan(dict(plan, robot_id=card.get("robot_id")), urdf)
                row = {"project": Path(pd).name, "task": task, "run": str(rd), "sides": {}}
                for side, pa in arms[key].items():
                    sl = slice(7, 14) if side == "right" else slice(0, 7)
                    allq = np.concatenate([np.asarray(s["traj"], float)[:, sl] for s in segs])
                    if np.abs(allq - allq[0]).max() < 1e-4:
                        continue                                   # idle arm
                    r = raw(pa, allq)
                    res = PO.check_segments(segs, {side: pa})
                    row["sides"][side] = {
                        "n": len(allq), "min": {k: round(float(v.min()), 3) for k, v in r.items()},
                        "max": {k: round(float(v.max()), 3) for k, v in r.items()},
                        "jump": round(float(np.abs(np.diff(allq, axis=0)).max()) if len(allq) > 1 else 0.0, 3),
                        "ok": res["ok"], "violations": res["violations"]}
                if row["sides"]:
                    rows.append(row)
            print(f"{Path(pd).name}: {sum(r['project'] == Path(pd).name for r in rows)} trajectories", flush=True)
    return rows


def report(rows) -> str:
    arms = [(r, s, d) for r in rows for s, d in r["sides"].items()]
    n = len(arms)
    by = Counter()
    seg = Counter()
    for r, s, d in arms:
        for c, v in d["violations"].items():
            by[c] += 1
            seg[(c, v.get("seg"))] += 1
    bad = sum(1 for _, _, d in arms if not d["ok"])
    fam = Counter(); fam_bad = Counter()
    for r, s, d in arms:
        f = "_".join(r["project"].split("_")[:2])
        fam[f] += 1
        fam_bad[f] += not d["ok"]
    out = [f"{n} arm trajectories ({len(rows)} reference solutions, "
           f"{len({r['project'] for r in rows})} projects)", "",
           "| criterion | rejected alone | rate |", "|---|---:|---:|"]
    for c in PO.CRITERIA:
        out.append(f"| {c} | {by[c]} | {100.0 * by[c] / max(n, 1):.1f} % |")
    out.append(f"| **any** | {bad} | {100.0 * bad / max(n, 1):.1f} % |")
    out += ["", "worst segment (criterion, executor step): " +
            ", ".join(f"{c}@{s} {k}" for (c, s), k in seg.most_common(12)), "",
            "| project family | trajectories | rejected |", "|---|---:|---:|"]
    for f, k in fam.most_common():
        out.append(f"| {f} | {k} | {fam_bad[f]} ({100.0 * fam_bad[f] / k:.0f} %) |")
    P = [50, 90, 98, 100]
    out += ["", "raw extremes per trajectory (percentiles " + "/".join(map(str, P)) + "):", ""]
    for k, w in (("elbow_rel", "max"), ("hand_up", "max"), ("hand_x", "min"), ("cross", "max"),
                 ("|q3|", "max"), ("|q5|", "max")):
        v = [d[w][k] for _, _, d in arms]
        pp = P if w == "max" else [100 - x for x in P]                # min: the low tail (50/10/2/0)
        out.append(f"- {k} ({w}, percentiles " + "/".join(map(str, pp)) + "): "
                   + " / ".join(f"{x:.2f}" for x in np.percentile(v, pp)))
    out.append("- jump (max): " + " / ".join(f"{x:.2f}" for x in np.percentile([d["jump"] for _, _, d in arms], P)))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="*", default=["*"])
    ap.add_argument("--root", default=os.path.join(GENIE_ASSETS, "bmkgen_out"))
    ap.add_argument("--out", default="/tmp/posture_raw.json")
    ap.add_argument("--md", default="")
    a = ap.parse_args(argv)
    rows = collect(a.projects, a.root)
    Path(a.out).write_text(json.dumps(rows, indent=1, default=float))
    txt = report(rows)
    print(txt)
    if a.md:
        Path(a.md).write_text(txt + "\n")


if __name__ == "__main__":
    main()
