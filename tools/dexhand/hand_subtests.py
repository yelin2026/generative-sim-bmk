"""Isaac sub-tests of the G2 + Sharpa Wave robot (tools/dexhand/build_g2_sharpa.py), headless, physics only.

  T1 load    the robot USD composes, the articulation initializes, every hand joint is a DOF, nothing explodes
  T2 sweep   the gripper drive joint goes 0 -> -0.909 in air: thumb / index pad gap and the pad positions in the
             gripper centre frame per drive angle (expected: hand_model.json, gap ~ the jaw_q width, pads centred)
  T3 hold    s1b grasp_hold / carry on given assets (bmkgen.physics_tests machinery with the hand rig)

  $SIM/bin/geniesim-host-env.sh python3 tools/dexhand/sharpa_subtests.py --usd <robot usd> --out <dir> [--t3 job.json]
Pass: T1 loads; T2 gap within 6 mm of the model at each q and monotone, pad centre |x|,|z| < 1 cm.
"""
import argparse
import json
import os
import sys
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--side", default="right")
ap.add_argument("--hand", default="sharpa")
ap.add_argument("--force", type=float, default=15.0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

from bmkgen import physics_tests as PT  # noqa: E402
from bmkgen import dexhand  # noqa: E402

PT.start_app()
res = {}
try:
    rig = dexhand.rig(a.hand, a.usd, a.side, a.force)
    res["rig"] = rig
    # T2b: finger joints vs the mimic model at a few drive angles (robot in air, PT._robot / _Gripper)
    import numpy as np
    m = dexhand.model(a.hand)["sides"][a.side]
    sc = PT.Scene()
    R, Tcg, pads = PT._robot(sc, rig, np.eye(3), np.array([0.0, 0.0, 1.0]))
    sc.start()
    gr = PT._Gripper(sc, rig, R, Tcg, pads)
    names = list(gr.robot.dof_names)
    res["dofs"] = names
    print("[T1] dofs", len(names), [n for n in names if "thumb" in n or "index" in n][:6], flush=True)
    sc.step(int(0.5 / PT.DT))
    t2b = []
    for qd in (0.0, -0.6):
        gr.set_finger(qd)
        sc.step(int(0.6 / PT.DT))
        q = np.asarray(gr.robot.get_joint_positions(), float).reshape(-1)
        row = {"q_cmd": qd, "q_drive": float(q[gr.jd])}
        for j, g, o in zip(m["fit"]["joints"], m["fit"]["gear"], m["fit"]["offset"]):
            if j in names:
                row[j] = [round(float(q[names.index(j)]), 3), round(g * float(q[gr.jd]) + o, 3)]
        ps = gr.pad_state()
        row["gap"] = round(ps[0]["inner"] + ps[1]["inner"], 4)
        # link origins in the arm flange frame (sim) vs the model (URDF FK of the same joint values)
        from isaacsim.core.prims import RigidPrim
        s_ = "r" if a.side == "right" else "l"
        P_ = a.side + "_"

        def pose(path):
            v = RigidPrim(f"{R}/{path}"); v.initialize()
            p, qq = v.get_world_poses()
            T = np.eye(4); T[:3, :3] = PT.quat_mat(np.asarray(qq).reshape(4)); T[:3, 3] = np.asarray(p).reshape(3)
            return T
        Te = pose(f"arm_{s_}_end_link")
        lks = ((f"hand_{s_}/{P_}hand_flange", f"gripper_{s_}_center_link", f"hand_{s_}/{P_}thumb_fingertip",
                f"hand_{s_}/{P_}index_fingertip") if a.hand == "sharpa" else
               (f"gripper_{s_}_center_link", f"hand_{s_}_thumb_link4", f"hand_{s_}_index_link4"))
        for lk in lks:
            Tl = np.linalg.inv(Te) @ pose(lk)
            row["sim:" + lk.split("/")[-1]] = np.round(Tl[:3, 3], 4).tolist()
        if qd == 0.0:
            row["sim:center_R"] = np.round((np.linalg.inv(Te) @ pose(f"gripper_{s_}_center_link"))[:3, :3], 3).tolist()
        t2b.append(row)
        print("[T2b]", json.dumps(row), flush=True)
    sc.stop()
    res["T2b"] = t2b
    if os.environ.get("T3A_BOX"):
        # T3a: a kinematic box of width T3A_BOX (m, along the closing axis = world y) at the pinch centre; close
        # and record the drive, the follower tracking and the pad gap: a weak coupling shows as drive at closed
        # with the fingers held back on the box (large tracking error), a missed pinch as gap < box width
        bw = float(os.environ["T3A_BOX"])
        sc = PT.Scene()
        R, Tcg, pads = PT._robot(sc, rig, np.eye(3), np.array([0.0, 0.0, 1.0]))
        sc.box("/World/T3Box", (0.0, 0.0, 1.0), (0.03, bw, 0.03), kinematic=True)
        sc.start()
        gr = PT._Gripper(sc, rig, R, Tcg, pads)
        names = list(gr.robot.dof_names)
        sc.step(int(0.5 / PT.DT))
        t3 = []
        for qd in (0.0, -0.3, -0.6, -0.909):
            gr.set_finger(qd)
            sc.step(int(0.8 / PT.DT))
            q = np.asarray(gr.robot.get_joint_positions(), float).reshape(-1)
            err = {j: round(float(q[names.index(j)]) - (g * float(q[gr.jd]) + o), 3)
                   for j, g, o in zip(m["fit"]["joints"], m["fit"]["gear"], m["fit"]["offset"]) if j in names}
            ps = gr.pad_state()
            row = {"q_cmd": qd, "q_drive": round(float(q[gr.jd]), 3), "gap": round(ps[0]["inner"] + ps[1]["inner"], 4),
                   "pad_inner": [round(ps[0]["inner"], 4), round(ps[1]["inner"], 4)],
                   "pad_z": [[round(ps[k]["z0"], 4), round(ps[k]["z1"], 4)] for k in (0, 1)],
                   "max_track_err": max(abs(v) for v in err.values()), "worst": max(err, key=lambda k: abs(err[k]))}
            t3.append(row)
            print("[T3a]", json.dumps(row), flush=True)
        sc.stop()
        res["T3a"] = t3
    rows = PT.rig_table(rig) if os.environ.get("T2_TABLE") else []
    res["T2"] = rows
    for r in rows:
        print(f"[T2] q {r['q']:+.3f}  gap {r['gap'] * 1000:6.1f} mm  pad z {r['z0'] * 1000:5.1f}..{r['z1'] * 1000:5.1f}  "
              f"tip {r['tip'] * 1000:5.1f} mm", flush=True)
    res["T1"] = "ok"
except Exception as e:
    traceback.print_exc()
    res["error"] = f"{type(e).__name__}: {e}"
json.dump(res, open(os.path.join(a.out, "subtests.json"), "w"), indent=1, default=str)
print("RESULT", json.dumps({k: v for k, v in res.items() if k != "T2"}, default=str)[:600], flush=True)
os._exit(0)
