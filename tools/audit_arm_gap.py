"""Smallest left / right arm gap (primitives.arms_gap) in the oracle plans of accepted layouts.

    .venv/bin/python tools/audit_arm_gap.py <out dir> [<out dir> ...]      # every artifacts/s8_oracle/*/L*_plan.json

Expands each plan (primitives.expand, as the oracle executes it) and reports, per layout, the smallest surface gap
between the two arm capsules over every joint-trajectory step and the step it happens in. Gaps below
rules.ARM_ARM_CLEAR_M are marked; < 0 means the capsules overlap (the arms pass through each other in the sim, which
has no G2 self-collision). 12-09: DFM-2 towel fold L0/L1.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmkgen import primitives as PR, rules  # noqa: E402


def audit(plan_path: Path) -> dict:
    plan = json.loads(plan_path.read_text())
    try:
        steps = PR.expand(plan, log=lambda *a, **k: None)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:120]}"}
    waist = plan["init_state"]["body_state"]
    arms = {sd: PR.Arm(sd, waist, plan["ik_cfg"], plan.get("posture")) for sd in ("left", "right")}
    best = (float("inf"), None, None)
    for s in steps:
        if s.get("kind") != "jt" or not s.get("traj"):
            continue
        g, k = PR.arms_gap(arms, s["traj"], stride=2)
        if g < best[0]:
            best = (g, s.get("name"), k)
    return {"gap_m": round(best[0], 3), "step": best[1], "at": best[2]}


def main(argv):
    bad = 0
    for out in argv:
        for f in sorted(Path(out).glob("artifacts/s8_oracle/*/L*_plan.json")):
            r = audit(f)
            flag = "" if "error" in r or r["gap_m"] >= rules.ARM_ARM_CLEAR_M else ("  OVERLAP" if r["gap_m"] < 0 else "  CLOSE")
            bad += bool(flag)
            print(f"{Path(out).name}/{f.parent.name}/{f.stem}: {json.dumps(r)}{flag}", flush=True)
    print(f"below {rules.ARM_ARM_CLEAR_M} m: {bad}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
