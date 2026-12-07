import sys, numpy as np, xml.etree.ElementTree as ET
from functools import lru_cache
from scipy.spatial.transform import Rotation as R


def T_of(o):
    xyz = [float(v) for v in (o.get("xyz") or "0 0 0").split()] if o is not None else [0, 0, 0]
    rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()] if o is not None else [0, 0, 0]
    T = np.eye(4); T[:3, :3] = R.from_euler("xyz", rpy).as_matrix(); T[:3, 3] = xyz
    return T


@lru_cache(None)
def _parse(urdf):
    r = ET.parse(urdf).getroot(); ch = {}
    for j in r.findall("joint"):
        ax = j.find("axis")
        ax = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.zeros(3)
        ch.setdefault(j.find("parent").get("link"), []).append(
            (j.get("name"), j.get("type"), T_of(j.find("origin")), ax, j.find("child").get("link")))
    return ch


def rotm(ax, q):
    ax = ax / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    M = np.eye(4); M[:3, :3] = np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K
    return M


def fk(urdf, root, q={}):
    ch = _parse(urdf); out = {root: np.eye(4)}; st = [root]
    while st:
        p = st.pop()
        for n, t, O, ax, c in ch.get(p, []):
            T = out[p] @ O
            if t in ("revolute", "continuous"):
                T = T @ rotm(ax, q.get(n, 0.0))
            out[c] = T; st.append(c)
    return out


if __name__ == "__main__":
    u, root = sys.argv[1], sys.argv[2]; o = fk(u, root)
    for k in sys.argv[3:]:
        T = o[k]
        print(k, np.round(T[:3, 3], 4).tolist(), np.round(R.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True), 1).tolist())


_PADS = {}


def pad_meshes(urdf: str, side: str):
    """collision vertices (link frame) of the thumb / index / middle pads (elastomer links), cached"""
    import os
    import trimesh
    key = (urdf, side)
    if key in _PADS:
        return _PADS[key]
    P = side + "_"
    out = {}
    for l in ET.parse(urdf).getroot().findall("link"):
        n = l.get("name")
        grp = None
        for f in ("thumb", "index", "middle"):
            if n in (P + f + "_elastomer", P + f + "_DP"):      # the distal phalanx + its elastomer = one pad
                grp = P + f + "_elastomer"
        if grp is None:
            continue
        pts = []
        for c in l.findall("collision"):
            fn = c.find("geometry/mesh").get("filename")
            fn = fn.split("/", 3)[-1] if fn.startswith("package://") else fn
            v = np.asarray(trimesh.load(os.path.join(os.path.dirname(urdf), fn), force="mesh").vertices, float)
            T = T_of(c.find("origin"))
            pts.append(v @ T[:3, :3].T + T[:3, 3])
        V = np.vstack(pts)
        if len(V) > 300:
            V = V[np.random.default_rng(0).choice(len(V), 300, replace=False)]
        out[(grp, n)] = V
    _PADS[key] = out
    return out


def pad_contacts(urdf: str, side: str, q: dict, c, a):
    """(thumb, index, middle) pad contact points in the hand flange frame: the thumb pad vertices furthest towards
    +a, the finger pads' furthest towards -a (mean of the 8 extreme vertices)"""
    P = side + "_"
    o = fk(urdf, P + "hand_flange", q)
    c, a = np.asarray(c, float), np.asarray(a, float)
    out = []
    pm = pad_meshes(urdf, side)
    for n, sgn in ((P + "thumb_elastomer", 1), (P + "index_elastomer", -1), (P + "middle_elastomer", -1)):
        W = np.vstack([V @ o[ln][:3, :3].T + o[ln][:3, 3] for (g, ln), V in pm.items() if g == n])
        d = sgn * ((W - c) @ a)
        out.append(W[np.argsort(d)[-8:]].mean(0))
    return tuple(out)
