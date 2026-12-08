"""offline (kinematic, no sim) walk through the R1 Pro reference solution with the cuRobo planner: synthetic
observations (base at the plan's stances, the commanded joints reached, the held object following the hand), every
oracle segment planned, cuRobo status per segment + collision probe of the failing segments' start / goal joints.
Sub-test for bmkgen/oracle_server_r1pro.py + bmkgen/curobo_planner.py. Run on a sim host (CPFS paths), host env:
  CUROBO_GPU=<gpu> python3 tools/r1pro/curobo_offline.py <out dir of the project> <layout> [<layout> ...]
"""
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from bmkgen import oracle_server_r1pro as OS   # noqa: E402


def quat_wxyz(R):
    from bmkgen.curobo_env import _quat_wxyz
    return _quat_wxyz(R)


def obs_of(o, base, q, truth):
    yaw = math.radians(base[2])
    names = list(q)
    return {"joint_names": names, "q": [q[k] for k in names], "base_pose": list(base), "t": 0.0,
            "base_link_pose": [base[0], base[1], 0.0, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
            "truth": {"objects": truth}}


def run(out, layout, cu):
    man = json.load(open(os.path.join(out, "manifest_r1pro.json")))
    e = next(x for x in man if x["layout"] == layout)
    assets = os.environ.get("ASSETS_ROOT", "/mnt/training/robot_learning/users/yelin/sim/genie_sim_assets")
    plan_path = e["plan"].replace("/home/yelin/codes/genie_sim_assets", assets)
    plan = json.load(open(plan_path))
    plan["_path"] = plan_path
    truth = {}
    for ob in e["objects"]:
        oy = math.radians(ob["yaw"])
        truth[ob["name"]] = [ob["xyz"][0], ob["xyz"][1], ob["xyz"][2], math.cos(oy / 2), 0, 0, math.sin(oy / 2)]
    rob = OS.Robot()
    logs = []
    o = OS.Oracle(plan, None, cu=cu)
    o.log = lambda m, **k: logs.append((m, k))
    o.rob = rob
    orig = o.cu_seg

    def cu_seg(obs, seg, q_start, goal, constraint=None, disable=(), exclude=(), **kw):
        r = orig(obs, seg, q_start, goal, constraint=constraint, disable=disable, exclude=exclude, **kw)
        if r is None and os.environ.get("PROBE", "1") == "1":
            qa = o.qnow(obs)
            st = {k: qa[k] for k in qa if k.startswith(("torso_", "left_arm_joint", "right_arm_joint"))}
            st.update(q_start)
            qs = [st] + ([dict(st, **goal["q"])] if "q" in goal else [])
            objs = obs["truth"]["objects"]
            pr = cu.request({"cmd": "probe", "qs": qs, "base_T": o.Tbase(obs).tolist(),
                             "obj_T": {n: OS.pose_T(v).tolist() for n, v in objs.items()}, "exclude": list(exclude),
                             "disable": list(disable)}, timeout=120)
            logs.append((f"PROBE {seg}: start {pr.get('probe', [{}])[0]} goal {pr.get('probe', [{}, {}])[-1] if len(qs) > 1 else '-'}"
                         f" {pr.get('status', '')}", {}))
        return r
    o.cu_seg = cu_seg
    q = {j: 0.0 for j in rob.arm + rob.torso + [f"left_arm_joint{k}" for k in range(1, 8)]}
    o.qcmd = dict(q)
    o.home = dict(q)
    g = next(s for s in plan["sites"] if s["key"] == "grasp")
    pl = next(s for s in plan["sites"] if s["key"] == "place")
    t0 = time.time()
    res = {"layout": layout, "segs": [], "err": None}

    def reached():
        q.update({k: v for k, v in o.qcmd.items() if k in q})

    def follow(T_ho):
        ob = obs_of(o, base, q, truth)
        Tt = o.tool_world(ob, o.gt)
        To = Tt @ T_ho
        truth[plan["obj"]] = list(To[:3, 3]) + list(quat_wxyz(To[:3, :3]))

    try:
        base = g["stance"]
        o.plan_steps = [("grasp", None)]
        o.k = 1
        o.do_grasp(obs_of(o, base, q, truth))
        reached()
        o.do_grasp_in(obs_of(o, base, q, truth))
        ob = obs_of(o, base, q, truth)
        T_ho = np.linalg.inv(o.gplan["Tw"][0]) @ o.obj_T(ob)      # object in the planned grasp tool frame
        reached()
        follow(T_ho)
        o.do_carry(obs_of(o, base, q, truth))
        reached()
        follow(T_ho)
        base = pl["stance"]
        follow(T_ho)
        o.plan_steps = [("place", pl)]
        o.k = 1
        o.do_place(obs_of(o, base, q, truth), pl)
        reached()
        follow(T_ho)
        if hasattr(o, "place_T"):
            o.do_place_in(obs_of(o, base, q, truth))
    except Exception as ex:   # noqa: BLE001
        import traceback
        res["err"] = f"{type(ex).__name__}: {ex} {traceback.format_exc()[-400:]}"
    for m, k in logs:
        c = k.get("curobo")
        if c:
            res["segs"].append(f'{c["seg"]}:{"ok" if c["ok"] else "F/" + str(c.get("status")).replace("MotionGenStatus.", "")}')
    res["fallbacks"] = [m for m, _ in logs if m.startswith("curobo:")]
    res["wall"] = round(time.time() - t0, 1)
    return res, o, logs


def main():
    from bmkgen.oracle_server_r1pro import start_planner
    out = sys.argv[1]
    layouts = sys.argv[2:]
    man = json.load(open(os.path.join(out, "manifest_r1pro.json")))
    e = next(x for x in man if x["layout"] == layouts[0])
    plan = {"task_id": e["task_id"], "layout": e["layout"], "_path": e["plan"].replace(
        "/home/yelin/codes/genie_sim_assets", os.environ.get("ASSETS_ROOT", "/mnt/training/robot_learning/users/yelin/sim/genie_sim_assets"))}
    cu = start_planner(plan, os.environ.get("CU_LOG", "/tmp/curobo_offline.jsonl"))
    print("planner ready", cu.wait_ready(), (cu.init_res or {}).get("t"), flush=True)
    assets = os.environ.get("ASSETS_ROOT", "/mnt/training/robot_learning/users/yelin/sim/genie_sim_assets")
    for L in layouts:
        e = next(x for x in man if x["layout"] == L)
        if L != layouts[0]:
            print("scene", cu.request({"cmd": "scene", "usd": os.path.join(assets, e["scene_usd"])}, timeout=300).get("t"))
        r, o, logs = run(out, L, cu)
        print(json.dumps(r), flush=True)
        if os.environ.get("VERBOSE"):
            for m, k in logs:
                if "trace" not in m:
                    print("   ", m[:200])
    cu.close()


if __name__ == "__main__":
    main()
