"""Dex1 gripper rig sub-tests (debug mode 2026-11-30): the s1b grasp rig (physics_tests._robot / _Gripper with
robots/g1.rig) checked piece by piece. Run in Isaac's python from the repo root:
    python3 -m bmkgen.robots.dex1_subtests <usd> <out.json> [T1,T2,T3] [--hz 200]
T1 air close: finger 1 commanded open -> closed in steps; per step q1, q2 (finger 2 = PhysX mimic of finger 1),
   pad inner gap (the rig's measure) and the Link1_1-Link2_1 origin distance (run_episode --probe-gripper's measure).
   pass: |q2 - q1| < 1 mm, q1 within 1 mm of the command, gap falls monotonically, no non-finite value
T2 clamp a fixed 40 mm box at the TCP: q at first contact vs the T1 table, both pads touching, box unmoved.
   pass: |q_end - q_table(40 mm)| < 2 mm, both pads within 1 mm of the box faces
T3 hold a free 40 mm box (0.2 kg, mu 1.0) on a pedestal: close, drop the pedestal 10 cm, hold 2 s.
   pass: slip < 5 mm, rotation < 5 deg, not dropped
"""
import json
import sys

import numpy as np

from .. import physics_tests as PT
from . import g1 as G1


def _links(R, side):
    from isaacsim.core.prims import RigidPrim
    out = []
    for n in (f"{side}_hand_Link1_1", f"{side}_hand_Link2_1"):
        p = RigidPrim(f"{R}/{n}")
        p.initialize()
        out.append(p)
    return out


def t1(usd):
    rig = dict(G1.rig("right", usd, 60.0), empty_close_q=None, q_closed_max=G1.DEX1_Q_CLOSED)   # table up to the meeting point
    sc = PT.Scene()
    R, Tcg, pads = PT._robot(sc, rig, np.eye(3), np.array([0.0, 0.0, 1.0]))
    sc.start()
    gr = PT._Gripper(sc, rig, R, Tcg, pads)
    l1, l2 = _links(R, "right")
    i2 = gr.robot.get_dof_index(G1.FINGERS["right"][1])
    sc.step(int(0.5 / PT.DT))
    rows = []
    for qd in np.linspace(rig["q_open"], rig["q_closed"], 15):
        gr.set_finger(float(qd))
        sc.step(int(0.5 / PT.DT))
        q = gr.robot.get_joint_positions()
        ps = gr.pad_state()
        p1 = np.asarray(l1.get_world_poses()[0]).reshape(3)
        p2 = np.asarray(l2.get_world_poses()[0]).reshape(3)
        rows.append({"cmd": round(float(qd), 4), "q1": round(float(q[gr.jd]), 4), "q2": round(float(q[i2]), 4),
                     "pad0_inner": round(ps[0]["inner"], 4), "pad1_inner": round(ps[1]["inner"], 4),
                     "gap": round(ps[0]["inner"] + ps[1]["inner"], 4), "link_dist": round(float(np.linalg.norm(p1 - p2)), 4)})
        print("[T1]", rows[-1], flush=True)
    sc.stop()
    fin = all(np.isfinite(list(r.values())).all() for r in rows)
    ok = fin and all(abs(r["q2"] - r["q1"]) < 0.001 and abs(r["q1"] - r["cmd"]) < 0.001 for r in rows) and \
        all(b["gap"] <= a["gap"] + 0.0005 for a, b in zip(rows, rows[1:]))
    return {"pass": bool(ok), "finite": bool(fin), "rows": rows, "q_open": rig["q_open"], "q_closed": rig["q_closed"]}


def _box(sc, path, size, xyz, kinematic, mass=0.2, mu=(1.0, 0.8)):
    sc.box(path, xyz, size, kinematic=kinematic, mu=mu)
    if not kinematic:
        from pxr import UsdPhysics
        prim = sc.stage.GetPrimAtPath(path)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)


def t23(usd, table, free, kin_then_free=False, force=60.0):
    """free=False: T2 (fixed box). free=True: T3 (free box on a pedestal); kin_then_free: close on the box while it is
    kinematic, then make it dynamic (is closing on a free box the trigger?); force: finger drive cap"""
    rig = G1.rig("right", usd, force)
    sc = PT.Scene()
    p_c = np.array([0.0, 0.0, 1.0])
    # top grasp: approach (centre z) = world -z (fingers down, palm above the box), jaw axis = world y; with the
    # approach +z the palm sat under the box, inside the pedestal (11-30 T3 run 1: PhysX blow-up at the first step)
    R_top = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    R, Tcg, pads = PT._robot(sc, rig, R_top, p_c)
    w = 0.040
    _box(sc, "/World/Box", (0.03, w, 0.03), tuple(p_c), kinematic=(not free) or kin_then_free)
    if free:
        sc.box("/World/Pedestal", (p_c[0], p_c[1], p_c[2] - 0.015 - 0.1), (0.02, 0.02, 0.2), kinematic=True)
    sc.start()
    gr = PT._Gripper(sc, rig, R, Tcg, pads)
    from isaacsim.core.prims import RigidPrim
    box = RigidPrim("/World/Box")
    box.initialize()
    sc.step(int(0.3 / PT.DT))
    b0 = np.asarray(box.get_world_poses()[0]).reshape(3)
    gr.set_finger(rig["q_closed"])
    i2 = gr.robot.get_dof_index(G1.FINGERS["right"][1])
    trace = []

    def rec():
        if len(trace) < 400:
            q = gr.robot.get_joint_positions()
            trace.append([round(sc.t, 3), round(float(q[gr.jd]), 4), round(float(q[i2]), 4),
                          *[round(float(v), 4) for v in np.asarray(box.get_world_poses()[0]).reshape(3)]])
    for _ in range(int(1.0 / PT.DT)):
        sc.step(1)
        rec()
    if kin_then_free:
        from pxr import UsdPhysics
        UsdPhysics.RigidBodyAPI(sc.stage.GetPrimAtPath("/World/Box")).GetKinematicEnabledAttr().Set(False)
        for _ in range(int(0.3 / PT.DT)):
            sc.step(1)
            rec()
    q_end = gr.q()
    ps = gr.pad_state()
    b1 = np.asarray(box.get_world_poses()[0]).reshape(3)
    gaps = np.array([r["gap"] for r in table])
    qs = np.array([r["q1"] for r in table])
    o = np.argsort(gaps)
    q_tab = float(np.interp(w, gaps[o], qs[o]))
    res = {"q_end": round(q_end, 4), "q_table": round(q_tab, 4), "pad_inner": [round(ps[0]["inner"], 4), round(ps[1]["inner"], 4)],
           "box_move_close_mm": round(float(np.linalg.norm(b1 - b0)) * 1000, 2)}
    if not free:
        res["pass"] = bool(abs(q_end - q_tab) < 0.002 and all(abs(x - w / 2) < 0.001 for x in res["pad_inner"])
                           and res["box_move_close_mm"] < 1.0)
        sc.stop()
        return res
    ped = RigidPrim("/World/Pedestal")
    ped.initialize()
    pp, pq = ped.get_world_poses()
    pp, pq = np.asarray(pp).reshape(3), np.asarray(pq).reshape(4)
    Rc, pc = gr.centre()
    rel0 = Rc.T @ (b1 - pc)
    n = int(1.0 / PT.DT)
    for i in range(n):
        ped.set_world_poses(positions=np.asarray([pp - np.array([0, 0, 0.10 * (i + 1) / n])]), orientations=np.asarray([pq]))
        sc.step(1)
    for _ in range(int(2.0 / PT.DT)):
        sc.step(1)
        rec()
    b2, q2 = box.get_world_poses()
    b2 = np.asarray(b2).reshape(3)
    Rc, pc = gr.centre()
    slip = float(np.linalg.norm(Rc.T @ (b2 - pc) - rel0))
    rot = PT.rot_deg(PT.quat_mat(np.asarray(q2).reshape(4)))
    res.update(slip_mm=round(slip * 1000, 2), rot_deg=round(rot, 2), dropped=bool(b2[2] < b1[2] - 0.05))
    res["pass"] = bool(res["slip_mm"] < 5 and res["rot_deg"] < 5 and not res["dropped"])
    bad = next((r for r in trace if abs(r[1]) > 0.06 or abs(r[2]) > 0.06), None)
    res["first_bad"] = bad
    res["trace_head"] = trace[:: max(1, len(trace) // 25)][:25]
    sc.stop()
    return res


def t4(usd, table, h, support_w):
    """side pinch of a box 30 (along the approach) x 40 (jaw) x h mm on a kinematic support support_w wide (s1b's pedestal:
    0.4 x the box footprint; a table: 0.2 m): approach = world +x, jaw = world y, pad width axis vertical (the Dex1 pads
    are 28.4 mm wide, so they reach 14 mm below the grasp point)"""
    rig = G1.rig("right", usd, 60.0)
    sc = PT.Scene()
    p_c = np.array([0.0, 0.0, 1.0])
    ap, cl = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    R_side = np.column_stack([np.cross(cl, ap), cl, ap])
    R, Tcg, pads = PT._robot(sc, rig, R_side, p_c)
    w = 0.040
    _box(sc, "/World/Box", (0.03, w, h), tuple(p_c), kinematic=False)
    top = p_c[2] - h / 2
    sc.box("/World/Pedestal", (p_c[0], p_c[1], top - 0.1), (support_w, support_w, 0.2), kinematic=True)
    sc.start()
    gr = PT._Gripper(sc, rig, R, Tcg, pads)
    from isaacsim.core.prims import RigidPrim
    box = RigidPrim("/World/Box")
    box.initialize()
    # lowest pad point (world z) at the start, vs the support top
    Rc, pc = gr.centre()
    pad_low = min(float(((PT.quat_mat(np.asarray(v.get_world_poses()[1]).reshape(4)) @ gr.pads[k].T).T
                         + np.asarray(v.get_world_poses()[0]).reshape(3))[:, 2].min()) for k, v in gr.padv.items())
    sc.step(int(0.3 / PT.DT))
    b0 = np.asarray(box.get_world_poses()[0]).reshape(3)
    gr.set_finger(rig["q_closed"])
    i2 = gr.robot.get_dof_index(G1.FINGERS["right"][1])
    bad = None
    for k in range(int(1.0 / PT.DT)):
        sc.step(1)
        q = gr.robot.get_joint_positions()
        if bad is None and (abs(q[gr.jd]) > 0.06 or abs(q[i2]) > 0.06):
            bad = round(k * PT.DT, 3)
    q_end = gr.q()
    b1 = np.asarray(box.get_world_poses()[0]).reshape(3)
    res = {"h_mm": h * 1000, "support_w_mm": support_w * 1000, "pad_low_minus_support_top_mm": round((pad_low - top) * 1000, 1),
           "q_end": round(q_end, 4), "blowup_after_s": bad, "box_move_close_mm": round(float(np.linalg.norm(b1 - b0)) * 1000, 2)}
    res["pass"] = bool(bad is None and res["box_move_close_mm"] < 3)
    sc.stop()
    return res


def t5(usd, q_closed, off=0.05, w=0.0124, mass=0.377):
    """top grasp of a block-like bar (0.12 long along the pad width axis, w across the jaw, 0.03 tall, mass) gripped off
    its centre by `off`, finger 1 closing towards q_closed (0.0245 = the BMK1 closed target; 0.05 = the walking USD's
    limit): the clamp force is drive stiffness 3000 N/m x (q_closed - q at contact), capped at 60 N"""
    rig = G1.rig("right", usd, 60.0)
    if q_closed is not None:              # fixed target without the empty-close guard (comparison)
        rig.update(q_closed_max=q_closed, empty_close_q=None)
    sc = PT.Scene()
    p_c = np.array([0.0, 0.0, 1.0])
    R_top = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])   # pad width axis = world x
    R, Tcg, pads = PT._robot(sc, rig, R_top, p_c)
    centre = p_c + np.array([off, 0.0, 0.0])
    _box(sc, "/World/Box", (0.12, w, 0.03), tuple(centre), kinematic=False, mass=mass)
    sc.box("/World/Pedestal", (centre[0], centre[1], p_c[2] - 0.015 - 0.1), (0.02, 0.005, 0.2), kinematic=True)
    sc.start()
    gr = PT._Gripper(sc, rig, R, Tcg, pads)
    from isaacsim.core.prims import RigidPrim
    box = RigidPrim("/World/Box")
    box.initialize()
    sc.step(int(0.3 / PT.DT))
    b0 = np.asarray(box.get_world_poses()[0]).reshape(3)
    gr.set_finger(rig["q_closed"])
    sc.step(int(1.0 / PT.DT))
    q_c = gr.q()
    b1 = np.asarray(box.get_world_poses()[0]).reshape(3)
    ped = RigidPrim("/World/Pedestal")
    ped.initialize()
    pp, pq = ped.get_world_poses()
    pp, pq = np.asarray(pp).reshape(3), np.asarray(pq).reshape(4)
    Rc, pc = gr.centre()
    rel0 = Rc.T @ (b1 - pc)
    n = int(1.0 / PT.DT)
    for i in range(n):
        ped.set_world_poses(positions=np.asarray([pp - np.array([0, 0, 0.10 * (i + 1) / n])]), orientations=np.asarray([pq]))
        sc.step(1)
    sc.step(int(2.0 / PT.DT))
    b2, q2 = box.get_world_poses()
    b2 = np.asarray(b2).reshape(3)
    Rc, pc = gr.centre()
    slip = float(np.linalg.norm(Rc.T @ (b2 - pc) - rel0))
    qt = rig["q_closed"]
    res = {"q_target": qt, "guard": rig.get("empty_close_q"), "q_contact": round(q_c, 4), "clamp_force_n": round(min(60.0, 3000.0 * (qt - q_c)), 1),
           "close_push_mm": round(float(np.linalg.norm(b1 - b0)) * 1000, 2), "slip_mm": round(slip * 1000, 2),
           "rot_deg": round(PT.rot_deg(PT.quat_mat(np.asarray(q2).reshape(4))), 2), "dropped": bool(b2[2] < b1[2] - 0.05)}
    res["pass"] = bool(res["slip_mm"] < 5 and res["rot_deg"] < 5 and not res["dropped"])
    sc.stop()
    return res


def t6(usd):
    """empty close with the guard: target 0.05, finger 1 must stop near 0.0245 (no pass-through). pass: final within
    1.5 mm of 0.0245, never beyond 0.03"""
    rig = G1.rig("right", usd, 60.0)
    sc = PT.Scene()
    R, Tcg, pads = PT._robot(sc, rig, np.eye(3), np.array([0.0, 0.0, 1.0]))
    sc.start()
    gr = PT._Gripper(sc, rig, R, Tcg, pads)
    sc.step(int(0.3 / PT.DT))
    gr.set_finger(rig["q_closed"])
    qmax = -1.0
    for _ in range(int(1.5 / PT.DT)):
        sc.step(1)
        qmax = max(qmax, gr.q())
    res = {"q_target": rig["q_closed"], "q_final": round(gr.q(), 4), "q_max": round(qmax, 4),
           "gap_final": round(sum(v["inner"] for v in gr.pad_state().values()), 4)}
    res["pass"] = bool(abs(res["q_final"] - G1.DEX1_Q_CLOSED) < 0.0015 and qmax < 0.03)
    sc.stop()
    return res


def main(argv):
    usd, out = argv[0], argv[1]
    which = (argv[2] if len(argv) > 2 else "T1,T2,T3").split(",")
    if "--hz" in argv:
        PT.set_rate(float(argv[argv.index("--hz") + 1]))
    import os
    if os.environ.get("DEX1_GPU"):        # host mode with several GPUs: pin Kit like run_episode BMK_GPU (debug only)
        from isaacsim import SimulationApp
        g = int(os.environ["DEX1_GPU"])
        PT._APP = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": 64, "height": 64,
                                 "active_gpu": g, "physics_gpu": g, "multi_gpu": False})
    else:
        PT.start_app()
    res = {"physics_hz": PT.PHYSICS_HZ}
    if "T1" in which:
        res["T1"] = t1(usd)
        print("[T1] pass", res["T1"]["pass"], flush=True)
    if "T2" in which:
        res["T2"] = t23(usd, res["T1"]["rows"], free=False)
        print("[T2]", res["T2"], flush=True)
    if "T3" in which:
        res["T3"] = t23(usd, res["T1"]["rows"], free=True)
        print("[T3]", {k: v for k, v in res["T3"].items() if k != "trace_head"}, flush=True)
    for tag, h, sw in (("T4a", 0.015, 0.012), ("T4b", 0.040, 0.012), ("T4c", 0.015, 0.20)):
        if tag in which or "T4" in which:
            res[tag] = t4(usd, res["T1"]["rows"], h, sw)
            print(f"[{tag}]", res[tag], flush=True)
    for tag, qc, off in (("T5a", None, 0.05), ("T5c", None, 0.0)):
        if tag in which or "T5" in which:
            res[tag] = t5(usd, qc, off)
            print(f"[{tag}]", res[tag], flush=True)
    if "T6" in which:
        res["T6"] = t6(usd)
        print("[T6]", res["T6"], flush=True)
    if "T3k" in which:
        res["T3k"] = t23(usd, res["T1"]["rows"], free=True, kin_then_free=True)
        print("[T3k]", {k: v for k, v in res["T3k"].items() if k != "trace_head"}, flush=True)
    if "T3f" in which:
        res["T3f"] = t23(usd, res["T1"]["rows"], free=True, force=30.0)
        print("[T3f]", {k: v for k, v in res["T3f"].items() if k != "trace_head"}, flush=True)
    open(out, "w").write(json.dumps(res, indent=1))
    PT._APP.close()


if __name__ == "__main__":
    main(sys.argv[1:])
