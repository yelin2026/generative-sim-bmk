"""retarget a G2 action reference (extract_ref.py) onto another wheeled bimanual robot: per ref sample the robot's
right TCP must reach the same world point with the same approach / closing directions. The robot base follows the
G2 base path with one constant offset (in the G2 base frame) and one torso posture per episode, both searched for
the best reachability. IK: bmkgen.kin on the robot URDF. Output: per-sample base (x, y, yaw), torso, arm and finger
joint targets plus the IK errors. Optional scene boxes (scene_boxes.py): offsets whose link spheres (robot.json
collision_spheres) hit them lose.  usage (PYTHONPATH=<repo>, env XROBOT_MODELS = dir with r1pro/):
  plan_xrobot.py <robot.json> <ref.json> <out.json> [scene_boxes.json]"""
import json, sys, math, itertools, time
import numpy as np
from scipy.spatial.transform import Rotation as R
from bmkgen import kin
cfg = json.load(open(sys.argv[1])); ref = json.load(open(sys.argv[2])); out = sys.argv[3]
import os
MODELS = os.environ.get("XROBOT_MODELS", "/data/yelin/robot_models/r1pro/hf/models")   # dir holding r1pro/{usd,urdf}
U = kin.URDF(cfg["urdf"] if os.path.isabs(cfg["urdf"]) else os.path.join(MODELS, cfg["urdf"]))
# tool frame: z = approach, y = closing, x = y x z, expressed in the ee link frame
az, cy = np.array(cfg["tool_axes"]["approach"], float), np.array(cfg["tool_axes"]["closing"], float)
Rt = np.column_stack([np.cross(cy, az), cy, az])
off = np.eye(4); off[:3, :3] = Rt; off[:3, 3] = Rt.T @ np.zeros(3)
off[:3, 3] = cfg["tcp_xyz"]            # tcp point in the ee link frame; Rt rotates the frame about it
ch = U.chain(cfg["base_link"], cfg["ee_link"], ee_offset=off, q_default=cfg.get("q_rest"))
arm, torso = cfg["arm_joints"], cfg["torso_joints"]
rows = ref["rows"]
def target_world(r, flip):
    z = np.array(r["approach"], float); y = np.array(r["closing"], float) * (-1 if flip else 1)
    y = y - z * (y @ z); y /= np.linalg.norm(y); z /= np.linalg.norm(z)
    T = np.eye(4); T[:3, :3] = np.column_stack([np.cross(y, z), y, z]); T[:3, 3] = r["tcp"]; return T
def base_T(r, d):
    x, y, yaw = r["base"]; c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    bx, by = x + c * d[0] - s * d[1], y + s * d[0] + c * d[1]
    T = np.eye(4); T[:3, :3] = R.from_euler("z", yaw, degrees=True).as_matrix(); T[:3, 3] = [bx, by, 0.0]
    return T, [bx, by, yaw]
key = [r for i, r in enumerate(rows) if i % 10 == 0]             # ~1 s apart for the offset search
P = kin.IKParams(iters=120)
TS = list(cfg.get("torso_search", {}))                            # torso joints the IK moves with the arm (warm-started)
def solve(rs, d, flip, q0=None, n_seeds=4):
    res, q = [], dict(q0 or cfg.get("q_rest") or {})
    for i, r in enumerate(rs):
        Tb, b = base_T(r, d)
        Tl = np.linalg.inv(Tb) @ target_world(r, flip)
        if i == 0 and q0 is None:
            qd, pe, re = ch.ik(Tl, q0=q, joints=arm, extra_search=cfg["torso_search"], n_seeds=12, params=P, q_rest=cfg.get("q_rest"))
        else:
            qd, pe, re = ch.ik(Tl, q0=q, joints=arm + TS, n_seeds=n_seeds, params=P, q_rest=cfg.get("q_rest"))
            if pe > 0.004 or math.degrees(re) > 2.5:              # stuck in a branch (joint limit): global re-solve
                q2, pe2, re2 = ch.ik(Tl, q0=q, joints=arm, extra_search=cfg["torso_search"], n_seeds=16, params=P,
                                     q_rest=cfg.get("q_rest"))
                if pe2 + 0.3 * re2 < pe + 0.3 * re:
                    qd, pe, re = q2, pe2, re2
        q = qd; res.append((qd, pe, math.degrees(re), b))
    return res
BOXES = [(np.array(lo, float), np.array(hi, float), n) for n, lo, hi in json.load(open(sys.argv[4]))] if len(sys.argv) > 4 else []
SPH = cfg.get("collision_spheres", [])          # [link, [x, y, z] in the link frame, radius]
def collisions(qd, Tb):
    hits = []
    for link, off, rad in SPH:
        if link == cfg["base_link"]:
            Tl = np.eye(4)
        else:
            Tl = ch.link_pose(qd, link)
        pw = (Tb @ Tl @ np.array([*off, 1.0]))[:3]
        for lo, hi, n in BOXES:
            if np.linalg.norm(pw - np.clip(pw, lo, hi)) < rad:
                hits.append((link, n))
    return hits
def score(res):
    bad = sum(1 for _, pe, re, _ in res if pe > 0.005 or re > 3)
    coll = sum(1 for qd, _, _, b in res if collisions(qd, base_T({"base": b}, (0, 0))[0]))
    bad = bad + coll
    path = sum(max(abs(res[i][0][k] - res[i - 1][0][k]) for k in arm + TS) for i in range(1, len(res)))
    return bad, round(path, 2)
t0 = time.time(); best = None
cands = [(0.0, 0.0)] + [d for d in itertools.product(np.arange(-0.40, 0.21, 0.10), np.arange(-0.20, 0.21, 0.10)) if any(abs(v) > 1e-9 for v in d)]
for d in cands:
    for flip in (False, True):
        sc = score(solve(key, d, flip, n_seeds=3))
        if best is None or sc < best[0]:
            best = (sc, d, flip)
    if d == (0.0, 0.0) and best[0][0] == 0:
        break                                                     # the G2 base path itself works: keep it
print(f"[plan] search {time.time() - t0:.0f} s best offset {np.round(best[1], 2).tolist()} flip {best[2]} (bad, joint path) {best[0]} over {len(key)} key rows", flush=True)
_, d, flip = best
res = solve(rows, d, flip, n_seeds=4)
out_rows = []; worst = (0, 0)
for r, (qd, pe, re, b) in zip(rows, res):
    worst = (max(worst[0], pe), max(worst[1], re))
    out_rows.append({"t": r["t"], "base": [round(v, 4) for v in b], "torso": [round(qd[k], 4) for k in torso],
                     "arm": [round(qd[k], 4) for k in arm], "closed": r["closed"], "pe_mm": round(pe * 1000, 1), "re_deg": round(re, 2)})
VMAX = float(cfg.get("retime_vmax", 1.0))                       # rad/s: a branch switch gets the time it needs
te = out_rows[0]["t"]; out_rows[0]["t_exec"] = te; stretched = 0.0
for i in range(1, len(out_rows)):
    a0, a1 = out_rows[i - 1], out_rows[i]
    dq = max(abs(x - y) for x, y in zip(a1["arm"] + a1["torso"], a0["arm"] + a0["torso"]))
    seg = a1["t"] - a0["t"]; need = max(seg, dq / VMAX)
    stretched += need - seg; te += need; a1["t_exec"] = round(te, 3)
print(f"[plan] retime: +{stretched:.1f} s for joint jumps (vmax {VMAX} rad/s)")
bad = sum(1 for x in out_rows if x["pe_mm"] > 5 or x["re_deg"] > 3)
coll_rows = []
for x, (qd, _, _, b) in zip(out_rows, res):
    h = collisions(qd, base_T({"base": b}, (0, 0))[0])
    if h:
        x["coll"] = sorted(set(f"{l}|{n}" for l, n in h)); coll_rows.append(x["t"])
print(f"[plan] proxy collisions in {len(coll_rows)} rows" + (f" (t {coll_rows[0]}..{coll_rows[-1]}): " + str(sorted({c for x in out_rows for c in x.get('coll', [])})) if coll_rows else ""))
jump = max(max(abs(a - b) for a, b in zip(out_rows[i]["arm"] + out_rows[i]["torso"], out_rows[i - 1]["arm"] + out_rows[i - 1]["torso"])) for i in range(1, len(out_rows)))
json.dump({"robot": cfg["name"], "ref": sys.argv[2], "offset": list(map(float, d)), "flip": flip,
           "bad_rows": bad, "coll_rows": len(coll_rows), "max_step_rad": round(jump, 3), "worst": {"pe_mm": round(worst[0] * 1000, 1), "re_deg": round(worst[1], 2)}, "rows": out_rows}, open(out, "w"))
print(f"[plan] {out}: {len(out_rows)} rows, unreachable {bad}, worst pe {worst[0]*1000:.1f} mm re {worst[1]:.1f} deg, max joint step {jump:.3f} rad / 0.1 s, total {time.time() - t0:.0f} s")
