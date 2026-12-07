"""tools/dexhand/sharpa_synergy.py <right|left> <sharpa_wave_01 dir> <out dir>

Sharpa Wave as a virtual parallel jaw: per jaw width w, finger joints such that the thumb tip sits at c - a*w/2 and
the index/middle tip midpoint at c + a*w/2 (c, a fixed in the hand flange frame). Outer search over c, a."""
import json, os, sys
import numpy as np
import xml.etree.ElementTree as ET
from scipy.optimize import least_squares, minimize
sys.path.insert(0, ".")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from sharpa_fk import fk

side = sys.argv[1] if len(sys.argv) > 1 else "right"
SHARPA = sys.argv[2] if len(sys.argv) > 2 else "/data/yelin/robot_models/sharpa/src/wave_01"
OUT = sys.argv[3] if len(sys.argv) > 3 else "."
U = f"{SHARPA}/{side}_sharpa_wave/{side}_sharpa_wave_with_flange.urdf"
P = side + "_"
root = ET.parse(U).getroot()
lim = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
       for j in root.findall("joint") if j.get("type") == "revolute"}
TH = [P + n for n in ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP")]
IX = [P + n for n in ("index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP")]
MD = [P + n for n in ("middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP")]
free = TH + IX + MD
lo = np.array([lim[n][0] for n in free]) + 1e-3
hi = np.array([lim[n][1] for n in free]) - 1e-3
EXTRA = {P + "ring_MCP_FE": 1.3, P + "ring_PIP": 1.3, P + "ring_DIP": 0.9,
         P + "pinky_MCP_FE": 1.3, P + "pinky_PIP": 1.3, P + "pinky_DIP": 0.9, P + "pinky_CMC": 0.0}
W_FIT = [0.09, 0.075, 0.06, 0.04, 0.02]
W_TAB = [round(v, 3) for v in np.linspace(0.11, 0.0, 23)]


PAD_DP = os.environ.get("SYN_PAD_DP", "1") == "1"


def _pad_meshes():
    """{(pad group, link): collision vertices in the link frame}: per finger the distal phalanx and its elastomer
    (the DP body reaches further in than the elastomer on the index; SYN_PAD_DP=0: elastomer only)"""
    import trimesh
    from sharpa_fk import T_of
    out = {}
    for l in root.findall("link"):
        n = l.get("name")
        for f in ("thumb", "index", "middle"):
            if n in (P + f + "_elastomer",) or (PAD_DP and n == P + f + "_DP"):
                pts = []
                for c in l.findall("collision"):
                    m = c.find("geometry/mesh")
                    if m is None:
                        continue
                    fn = m.get("filename")
                    fn = fn.split("/", 3)[-1] if fn.startswith("package://") else fn
                    v = np.asarray(trimesh.load(os.path.join(os.path.dirname(U), fn), force="mesh").vertices, float)
                    T = T_of(c.find("origin"))
                    pts.append(v @ T[:3, :3].T + T[:3, 3])
                V = np.vstack(pts)
                if len(V) > 300:
                    V = V[np.random.default_rng(0).choice(len(V), 300, replace=False)]
                out[(P + f + "_elastomer", n)] = V
    return out


PADS2 = _pad_meshes()


def pad_points(x):
    q = dict(EXTRA); q.update(dict(zip(free, x)))
    o = fk(U, P + "hand_flange", q)
    out = {}
    for (g, ln), v in PADS2.items():
        w = v @ o[ln][:3, :3].T + o[ln][:3, 3]
        out[g] = np.vstack([out[g], w]) if g in out else w
    return out


def contacts(x, c, a):
    """pad contact points: the thumb pad point furthest towards the fingers (+a), the index / middle pad points
    furthest towards the thumb (-a); soft max over the extreme vertices"""
    pp = pad_points(x)
    def ext(V, s):
        d = s * ((V - c) @ a)
        k = np.argsort(d)[-8:]
        return V[k].mean(0)
    return ext(pp[P + "thumb_elastomer"], 1), ext(pp[P + "index_elastomer"], -1), ext(pp[P + "middle_elastomer"], -1)


def tips(x):     # kept for the report: contact points with the current c, a
    return contacts(x, C_CUR[0], C_CUR[1])


C_CUR = [np.zeros(3), np.array([0.0, -1.0, 0.0])]


def _body_meshes():
    """collision vertices of every hand link except the pads (link frame), subsampled"""
    import trimesh
    from sharpa_fk import T_of
    out = {}
    for l in root.findall("link"):
        n = l.get("name")
        if "elastomer" in n or "fingertip" in n or "flange" in n or "wrist" in n or (
                PAD_DP and any(n == P + f + "_DP" for f in ("thumb", "index", "middle"))):
            continue
        pts = []
        for c_ in l.findall("collision"):
            m = c_.find("geometry/mesh")
            if m is None:
                continue
            fn = m.get("filename")
            fn = fn.split("/", 3)[-1] if fn.startswith("package://") else fn
            v = np.asarray(trimesh.load(os.path.join(os.path.dirname(U), fn), force="mesh").vertices, float)
            T = T_of(c_.find("origin"))
            pts.append(v @ T[:3, :3].T + T[:3, 3])
        if pts:
            V = np.vstack(pts)
            if len(V) > 120:
                V = V[np.random.default_rng(0).choice(len(V), 120, replace=False)]
            out[n] = V
    return out


BODY = _body_meshes()
CLEAR_M = 0.002          # every non-pad hand point this far outside the object cylinder
CLEAR_LEN_M = 0.05       # object cylinder half length along the centre x (an upright bottle in a side grasp)
W_CLEAR = float(os.environ.get("SYN_W_CLEAR", "300"))
SPHERE = os.environ.get("SYN_CLEAR", "sphere") == "sphere"   # sphere (fruit, a bottle's cross-section) | cylinder


def clearance(x, c, a):
    """non-pad hand points in the centre frame (x = a x z, y = a, z = approach)"""
    q = dict(EXTRA); q.update(dict(zip(free, x)))
    o = fk(U, P + "hand_flange", q)
    zc = np.array([0.0, 0.0, 1.0]) - a[2] * a
    zc /= np.linalg.norm(zc)
    xc = np.cross(a, zc)
    Rm = np.vstack([xc, a, zc])
    pts = np.vstack([(V @ o[k][:3, :3].T + o[k][:3, 3] - c) @ Rm.T for k, V in BODY.items() if k in o])
    return pts


def resid(x, c, a, w):
    C_CUR[0], C_CUR[1] = c, a
    t, i, m = contacts(x, c, a)
    p = clearance(x, c, a)
    # inside the cylinder of radius w/2 + CLEAR_M around the centre x axis, |x| < CLEAR_LEN_M: penetration depth
    r = np.sqrt(p[:, 1] ** 2 + p[:, 2] ** 2)
    if SPHERE:
        r = np.linalg.norm(p, axis=1)
    pen = np.clip(w / 2 + CLEAR_M - r, 0, None) * (np.abs(p[:, 0]) < CLEAR_LEN_M)
    pen = np.sort(pen)[-10:]
    return np.r_[(t - (c - a * w / 2)) * 100, ((i + m) / 2 - (c + a * w / 2)) * 100,
                 (np.linalg.norm(i - m) - 0.022) * 30, pen * W_CLEAR, (x - 0.4) * 0.02]


def axis(th, ph):
    return np.array([np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)])


def solve(c, a, widths, x0=None, seeds=1):
    x = np.clip(np.full(len(free), 0.4) if x0 is None else x0, lo, hi)
    out, errs = [], []
    rng = np.random.default_rng(1)
    for w in widths:
        best = None
        for k in range(seeds):        # warm start, then fresh seeds: keep the lowest residual
            xs = x if k == 0 else np.clip(np.full(len(free), 0.4) if k == 1 else rng.uniform(lo, hi), lo, hi)
            s = least_squares(resid, xs, bounds=(lo, hi), args=(c, a, w), max_nfev=300)
            if best is None or s.cost < best.cost:
                best = s
        s = best
        x = s.x
        t, i, m = contacts(x, c, a)
        p = clearance(x, c, a)
        r = np.linalg.norm(p, axis=1) if SPHERE else np.sqrt(p[:, 1] ** 2 + p[:, 2] ** 2)
        pen = float(np.max(np.clip(w / 2 + CLEAR_M - r, 0, None) * (np.abs(p[:, 0]) < CLEAR_LEN_M)))
        e = max(np.linalg.norm(t - (c - a * w / 2)), np.linalg.norm((i + m) / 2 - (c + a * w / 2)), pen)
        out.append(x.copy()); errs.append(e)
    return out, np.array(errs)


PHI0 = os.environ.get("SYN_PHI0")              # fix the closing axis elevation (rad), e.g. 0 = lateral jaw


def obj(v):
    if PHI0 is not None:
        v = np.r_[v[:4], float(PHI0)]
    c, a = v[:3], axis(v[3], v[4])
    _, e = solve(c, a, W_FIT)
    f = float(np.sum((e * np.array([0.5, 1, 1.5, 2, 2])) ** 2))
    print(np.round(v, 3).tolist(), np.round(e * 1000, 1).tolist(), flush=True)
    return f


import re
if os.environ.get("SYN_FROM_LOG"):           # pick the best evaluated (c, a) of an earlier run's log, all widths equal
    cand = []
    for line in open(os.environ["SYN_FROM_LOG"]):
        m = re.match(r"^\[([^\]]+)\] \[([^\]]+)\]$", line.strip())
        if m:
            v = [float(t) for t in m.group(1).split(",")]; e = [float(t) for t in m.group(2).split(",")]
            cand.append((max(e), v))
    cand.sort()
    print("from log:", cand[0], flush=True)

    class _R: pass
    best = _R(); best.x = np.array(cand[0][1]); best.fun = 0.0
    V0 = []
else:
    best = None
    V0 = None
for v0 in (V0 if V0 is not None else ([0.07, 0.05, 0.16, np.radians(-90), np.radians(-30)], [0.07, 0.04, 0.17, np.radians(-110), 0.0],
           [0.06, 0.05, 0.15, np.radians(-70), np.radians(-45)])):
    r = minimize(obj, v0, method="Nelder-Mead", options={"maxfev": 90, "xatol": 1e-3, "fatol": 1e-9})
    if best is None or r.fun < best.fun:
        best = r
bx = np.r_[best.x[:4], float(PHI0)] if PHI0 is not None else best.x
c, a = bx[:3], axis(bx[3], bx[4])
X, E = solve(c, a, W_TAB[::-1], seeds=4)          # closed -> open, 4 seeds per width
X, E = X[::-1], E[::-1]
print("BEST c", np.round(c, 4).tolist(), "a", np.round(a, 3).tolist())
for w, e in zip(W_TAB, E):
    print(f"w={w:.3f} err={e * 1000:.1f} mm")
json.dump({"side": side, "c": c.tolist(), "a": a.tolist(), "joints": free, "extra": EXTRA,
           "table": [{"w": w, "q": x.tolist(), "err_m": float(e)} for w, x, e in zip(W_TAB, X, E)]},
          open(f"{OUT}/sharpa_wave_{side}.json", "w"), indent=1)
