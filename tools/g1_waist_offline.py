"""Offline sub-test of the G1 reference solution's grasp / place IK (12-08 g1-waist-ik): for every layout of a G1
project, the grasp plan (bmkgen/oracle_server_g1.Oracle.plan_grasp) and the place IK from the plan's grasp / place
stances, arm only (old waist grid {0, +-15 deg}) vs the waist yaw as a free IK variable. Stance perturbations
(SONIC lands 5 cm / 6 deg off, STAND_TOL) are sampled with a fixed seed.

  .venv/bin/python tools/g1_waist_offline.py <out>/<project> --code <evaluate_sim_bmk checkout> [--perturb 4] [--json out.json]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bmkgen"))


def q_yaw(d):
    a = math.radians(d) / 2
    return [math.cos(a), 0.0, 0.0, math.sin(a)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--code", required=True)
    ap.add_argument("--usd", default="")
    ap.add_argument("--perturb", type=int, default=4)
    ap.add_argument("--layouts", default="")
    ap.add_argument("--pelvis-z", type=float, default=0.793)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import oracle_server_g1 as O
    usd = a.usd or os.path.join(a.code, "unitree_g1_loco/assets/g1-29dof_wholebody_dex1/g1_29dof_with_dex1_rev_1_0.usd")
    man = json.load(open(os.path.join(a.project, "manifest_g1.json")))
    rng = np.random.default_rng(0)
    rows = []
    for e in man:
        if a.layouts and e["layout"] not in a.layouts.split(","):
            continue
        p = json.load(open(e["plan"]))
        o = next(x for x in e["objects"] if x["name"] == p["obj"])
        src, dst = e["stances"]["src"], e["stances"]["dst"]
        tgt = np.asarray(next(s for s in p["sites"] if s["key"] == "place")["xyz"], float)
        perts = [(0.0, 0.0, 0.0)] + [(rng.uniform(-.05, .05), rng.uniform(-.05, .05), rng.uniform(-6, 6)) for _ in range(a.perturb)]
        for k, (dx, dy, dyaw) in enumerate(perts):
            row = {"layout": e["layout"], "pert": [round(dx, 3), round(dy, 3), round(dyaw, 1)]}
            for mode in ("arm", "waist"):
                O.WAIST_FREE = mode == "waist"
                orc = O.Oracle(p, usd, None)
                orc.log = lambda *x, **y: None
                obs = {"base_pose": [src[0] + dx, src[1] + dy, a.pelvis_z] + q_yaw(src[2] + dyaw),
                       "truth": {"objects": {p["obj"]: o["xyz"] + q_yaw(o["yaw"])}}}
                t0 = time.time()
                cg = orc.plan_grasp(obs)
                tg = time.time() - t0
                wg = orc.plan_k["waist"]
                # place: palm keeps its planning-pelvis orientation (carry), object rigidly in the palm
                Tb0 = orc.plan_k["Tb"]
                Tg = orc.plan_k["grasp"]
                To = orc.obj_T(obs)
                R_pel = (np.linalg.inv(Tb0) @ Tg)[:3, :3]
                obj_in_palm = np.linalg.inv(Tg) @ To
                Tbp = O.pose_T([dst[0] + dx, dst[1] + dy, a.pelvis_z] + q_yaw(dst[2] + dyaw))
                Tpl = np.eye(4)
                Tpl[:3, :3] = Tbp[:3, :3] @ R_pel
                obj_w = Tpl @ obj_in_palm
                Tpl[:3, 3] += tgt + np.array([0, 0, O.PLACE_ABOVE]) - obj_w[:3, 3]
                Tab = Tpl.copy()
                Tab[2, 3] += O.PLACE_PRE_UP
                Ts = [np.linalg.inv(Tbp) @ T for T in (Tab, Tpl)]
                cp, wp = orc.ik_cost(Ts, 0.0), 0.0
                if mode == "waist" and cp > O.WAIST_FREE_ABOVE:
                    _s, w, c1 = orc.waist_solve(Ts)
                    if c1 < cp - 0.002:
                        cp, wp = c1, w
                row[mode] = {"grasp_cost": round(cg, 4), "grasp_waist_deg": round(math.degrees(wg), 1),
                             "place_cost": round(cp, 4), "place_waist_deg": round(math.degrees(wp), 1), "plan_s": round(tg, 1)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    ok = {m: sum(r[m]["grasp_cost"] < O.MAX_IK_COST and r[m]["place_cost"] < O.MAX_IK_COST for r in rows) for m in ("arm", "waist")}
    print(f"SUMMARY {len(rows)} cases, grasp+place IK < {O.MAX_IK_COST}: arm only {ok['arm']}, with the waist {ok['waist']}")
    if a.json:
        json.dump({"rows": rows, "ok": ok}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
