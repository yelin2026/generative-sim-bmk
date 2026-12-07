"""retarget a G2 action reference (extract_ref.py) onto another wheeled bimanual robot: per ref sample the robot's
right TCP must reach the same world point with the same approach / closing directions. The robot base follows the
G2 base path with one constant offset (in the G2 base frame) and one torso posture per episode, both searched for
the best reachability. IK: bmkgen.kin on the robot URDF. Output: per-sample base (x, y, yaw), torso, arm and finger
joint targets plus the IK errors. Optional scene boxes (scene_boxes.py): offsets whose link spheres (robot.json
collision_spheres) hit them lose. Per sample: up to K_TRACK IK candidates (continued from every previous
candidate + random seeds); Viterbi over the episode picks reachable, collision-free, smallest joint jumps; torso joints
stay inside torso_search.  usage (PYTHONPATH=<repo>, env XROBOT_MODELS = dir with r1pro/):
  plan_xrobot.py <robot.json> <ref.json> <out.json> [scene_boxes.json] [--ee gripper|wuji_hand]"""
import json, sys, math, itertools, time
import numpy as np
from scipy.spatial.transform import Rotation as R
from bmkgen import kin
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import robot_cfg
EE = robot_cfg.pop_ee(sys.argv)
SPLIT = None
if "--split" in sys.argv:                                          # two base offsets: before / after this ref time
    _i = sys.argv.index("--split"); SPLIT = float(sys.argv[_i + 1]); del sys.argv[_i:_i + 2]
SPLIT_BLEND = 4.0
cfg = robot_cfg.load(sys.argv[1], EE); ref = json.load(open(sys.argv[2])); out = sys.argv[3]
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
    if callable(d):
        d = d(r["t"])
    x, y, yaw = r["base"]; c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    bx, by = x + c * d[0] - s * d[1], y + s * d[0] + c * d[1]
    T = np.eye(4); T[:3, :3] = R.from_euler("z", yaw, degrees=True).as_matrix(); T[:3, 3] = [bx, by, 0.0]
    return T, [bx, by, yaw]
key = [r for i, r in enumerate(rows) if i % 10 == 0]             # ~1 s apart for the offset search
P = kin.IKParams(iters=120)
TS = list(cfg.get("torso_search", {}))                            # torso joints the IK moves with the arm (warm-started)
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
TSR = {k: tuple(v) for k, v in cfg.get("torso_search", {}).items()}   # torso stays inside these ranges all episode
QREST = ch.vec(cfg["q_rest"]) if cfg.get("q_rest") else None
JI = np.array([ch.index[k] for k in arm + TS])                         # joints that count for jumps
JUMP_FREE, W_JUMP, W_COLL, K_TRACK = 0.05, 20.0, 10.0, 12              # rad/sample free; cost per rad; per hit; beam
ACT = ch._active(arm, TSR, P.joint_margin)
def node_cost(pe, re, nc):
    ok = pe <= 0.004 and re <= 2.5
    return (0.0 if ok else 100.0 + 100 * pe + 0.1 * re) + W_COLL * nc + 0.01 * pe
def candidates(Tl, Tb, prev_q, n_rand, rng_seed):
    """IK from every beam track (continuity) plus random seeds: Q (N, n), pe m, re deg, node cost"""
    active, lo, hi = ACT
    S = np.array([np.clip(q, lo, hi) for q in prev_q] + list(ch._seeds(prev_q[0], active, lo, hi, TSR, n_rand + 1, rng_seed)[1:]))
    N = len(S)
    Q, pe, re, _ = ch.solve_batch(np.repeat(Tl[None, :3, 3], N, 0), np.repeat(Tl[None, :3, :3], N, 0), S, active,
                                  lo, hi, "pose", (), QREST if QREST is not None else prev_q[0], P)
    red = np.degrees(re)
    node = np.array([node_cost(float(pe[i]), float(red[i]), len(collisions(ch.dict(Q[i]), Tb)) if BOXES else 0) for i in range(N)])
    return Q, pe, red, node
def solve(rs, d, flip, q0=None, n_seeds=8):
    """beam Viterbi over the episode: node cost (reach, proxy collisions) + W_JUMP x joint jump; K_TRACK tracks kept
    by accumulated cost (deduped 0.05 rad)"""
    layers, bases = [], []
    prevQ = np.array([ch.vec(q0 or cfg.get("q_rest") or {})]); prev_acc = np.zeros(1)
    for i, r in enumerate(rs):
        Tb, b = base_T(r, d)
        Tl = np.linalg.inv(Tb) @ target_world(r, flip)
        Q, pe, red, node = candidates(Tl, Tb, list(prevQ), 24 if i == 0 else n_seeds, rng_seed=i)
        if i == 0:
            acc, bk = node.copy(), np.zeros(len(Q), int)
        else:
            jump = np.abs(prevQ[:, None, JI] - Q[None, :, JI]).max(axis=2)
            tot = prev_acc[:, None] + W_JUMP * np.maximum(0.0, jump - JUMP_FREE)
            bk = tot.argmin(axis=0); acc = tot.min(axis=0) + node
        keep = []
        for k in np.argsort(acc):
            if all(np.abs(Q[k, JI] - Q[j, JI]).max() > 0.05 for j in keep):
                keep.append(k)
            if len(keep) == K_TRACK:
                break
        keep = np.array(keep)
        layers.append((Q[keep], pe[keep], red[keep], bk[keep])); bases.append(b)
        prevQ, prev_acc = Q[keep], acc[keep]
    j = int(prev_acc.argmin()); out = []
    for i in range(len(layers) - 1, -1, -1):
        Qk, pek, rek, bkk = layers[i]
        out.append((ch.dict(Qk[j]), float(pek[j]), float(rek[j]), bases[i])); j = int(bkk[j])
    return out[::-1]
def score(res):
    bad = sum(1 for _, pe, re, _ in res if pe > 0.005 or re > 3)
    coll = sum(1 for qd, _, _, b in res if collisions(qd, base_T({"base": b}, (0, 0))[0]))
    bad = bad + coll
    path = sum(max(abs(res[i][0][k] - res[i - 1][0][k]) for k in arm + TS) for i in range(1, len(res)))
    return bad, round(path, 2)
t0 = time.time()
cands = [(0.0, 0.0)] + [d for d in itertools.product(np.arange(-0.40, 0.21, 0.10), np.arange(-0.20, 0.21, 0.10)) if any(abs(v) > 1e-9 for v in d)]
def search(keys, flips):
    best = None
    for d in cands:
        for flip in flips:
            sc = score(solve(keys, d, flip, n_seeds=6))
            if best is None or sc < best[0]:
                best = (sc, d, flip)
        if d == (0.0, 0.0) and best[0][0] == 0:
            break                                                 # the G2 base path itself works: keep it
    return best
if SPLIT is None:
    best = search(key, (False, True))
    print(f"[plan] search {time.time() - t0:.0f} s best offset {np.round(best[1], 2).tolist()} flip {best[2]} (bad, joint path) {best[0]} over {len(key)} key rows", flush=True)
    _, d, flip = best; OFFSETS = {"offset": list(map(float, d))}
else:
    b1 = search([r for r in key if r["t"] < SPLIT], (False, True))
    b2 = search([r for r in key if r["t"] >= SPLIT], (b1[2],))
    d1, d2, flip = tuple(map(float, b1[1])), tuple(map(float, b2[1])), b1[2]
    def d(t):
        f = min(1.0, max(0.0, (t - SPLIT) / SPLIT_BLEND)); f = 0.5 - 0.5 * math.cos(math.pi * f)
        return (d1[0] + f * (d2[0] - d1[0]), d1[1] + f * (d2[1] - d1[1]))
    print(f"[plan] search {time.time() - t0:.0f} s offsets {np.round(d1, 2).tolist()} (t < {SPLIT}, {b1[0]}) -> {np.round(d2, 2).tolist()} ({b2[0]}) flip {flip}", flush=True)
    OFFSETS = {"offset": list(d1), "offset2": list(d2), "split": SPLIT}
res = solve(rows, d, flip, n_seeds=10)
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
json.dump({"robot": cfg["name"], "ee": cfg["ee_name"], "ref": sys.argv[2], **OFFSETS, "flip": flip,
           "bad_rows": bad, "coll_rows": len(coll_rows), "max_step_rad": round(jump, 3), "worst": {"pe_mm": round(worst[0] * 1000, 1), "re_deg": round(worst[1], 2)}, "rows": out_rows}, open(out, "w"))
print(f"[plan] {out}: {len(out_rows)} rows, unreachable {bad}, worst pe {worst[0]*1000:.1f} mm re {worst[1]:.1f} deg, max joint step {jump:.3f} rad / 0.1 s, total {time.time() - t0:.0f} s")
