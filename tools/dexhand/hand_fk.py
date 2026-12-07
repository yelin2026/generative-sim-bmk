"""URDF forward kinematics and collision-mesh helpers for the dexterous hands (tools/dexhand/hand_specs.py)."""
import os
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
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
    """{link: T root->link} of every link below `root`"""
    ch = _parse(urdf); out = {root: np.eye(4)}; st = [root]
    while st:
        p = st.pop()
        for n, t, O, ax, c in ch.get(p, []):
            T = out[p] @ O
            if t in ("revolute", "continuous"):
                T = T @ rotm(ax, q.get(n, 0.0))
            out[c] = T; st.append(c)
    return out


def limits(urdf):
    return {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
            for j in ET.parse(urdf).getroot().findall("joint") if j.get("type") == "revolute"}


PACKAGES = {"genie_sim_robot_model": os.path.expanduser(
    "~/codes/genie_sim/source/geniesim_ros/src/ros_ws/src/genie_sim_robot_model")}


def _mesh_file(urdf, fn):
    if fn.startswith("package://"):
        rest = fn[len("package://"):]
        pkg, sub = (rest.split("/", 1) + [""])[:2]
        if pkg in PACKAGES:
            return os.path.join(PACKAGES[pkg], sub)
        for cand in (rest.split("/", 1)[-1], rest):
            p = os.path.join(os.path.dirname(urdf), cand)
            if os.path.exists(p):
                return p
        return os.path.join(os.path.dirname(urdf), rest.split("/", 1)[-1])
    return fn if os.path.isabs(fn) else os.path.join(os.path.dirname(urdf), fn)


_MESH = {}


def link_vertices(urdf, link, n_max=300):
    """collision vertices of `link` in its own frame (None without collision), subsampled, cached"""
    key = (urdf, link, n_max)
    if key in _MESH:
        return _MESH[key]
    import trimesh
    V = None
    for l in ET.parse(urdf).getroot().findall("link"):
        if l.get("name") != link:
            continue
        pts = []
        for c in l.findall("collision"):
            m = c.find("geometry/mesh")
            if m is None:
                continue
            v = np.asarray(trimesh.load(_mesh_file(urdf, m.get("filename")), force="mesh").vertices, float)
            sc = m.get("scale")
            if sc:
                v = v * np.array([float(x) for x in sc.split()])
            T = T_of(c.find("origin"))
            pts.append(v @ T[:3, :3].T + T[:3, 3])
        if pts:
            V = np.vstack(pts)
            if len(V) > n_max:
                V = V[np.random.default_rng(0).choice(len(V), n_max, replace=False)]
    _MESH[key] = V
    return V


def hand_links(sp):
    """links of the hand below the spec's root"""
    return [k for k in fk(sp["urdf"], sp["root"]) if k.startswith(sp["prefix"])]


def pad_links(sp):
    return {l for v in sp["pads"].values() for l in v}


def body_links(sp):
    pads = pad_links(sp)
    return [l for l in hand_links(sp) if l not in pads and not any(k in l for k in sp["skip_body"])]


def world_points(sp, q, links, n_max=300):
    """{link: vertices in the root frame} for pose q"""
    o = fk(sp["urdf"], sp["root"], q)
    out = {}
    for l in links:
        V = link_vertices(sp["urdf"], l, n_max)
        if V is not None and l in o:
            out[l] = V @ o[l][:3, :3].T + o[l][:3, 3]
    return out


def pad_contacts(sp, q, c, a):
    """(thumb, index, middle) pad contact points in the root frame: the thumb pad vertices furthest towards +a, the
    finger pads' furthest towards -a (mean of the 8 extreme vertices)"""
    c, a = np.asarray(c, float), np.asarray(a, float)
    wp = world_points(sp, q, pad_links(sp))
    out = []
    for f, sgn in (("thumb", 1), ("index", -1), ("middle", -1)):
        W = np.vstack([wp[l] for l in sp["pads"][f] if l in wp])
        d = sgn * ((W - c) @ a)
        out.append(W[np.argsort(d)[-8:]].mean(0))
    return tuple(out)


def hand_q(sp, x):
    """full joint dict: held fingers + the synergy joints x"""
    q = dict(sp["extra"]); q.update({j: 0.0 for j in sp["hold_zero"]}); q.update(dict(zip(sp["free"], x)))
    return q
