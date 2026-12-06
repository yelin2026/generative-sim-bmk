"""Posed people for hand-over tasks (2026-12-06): the BEHAVIOR-1K mannequin stands in an A-pose with its hands at its
hips, a rigid mesh without a skeleton. A hand-over to "the person's hand" needs a hand that is held out: this module
bends one arm of the mesh into a receiving pose (upper arm hanging, forearm forward, palm up) and records where the
palm is, so the layout sampler (cap_tasks._s_handover) puts the hand-over point - and the evaluation's scripted receiver
(evaluate_sim_bmk bmk/human.py: a palm-up hand at BMK_HUMAN.hand) - on the visible palm. (Before: a fixed point 0.35 m
in front of the belly; the orange ended up in front of the person, nowhere near a hand.)

    write_receiving(src_usda, out_usda, side="right")   # src: the stood-up mannequin (feet z = 0, faces +x)
    ensure(out_usda, spec)                              # s0: build / rebuild when missing or older than POSE_VERSION
    palm_of(usda) -> {"side", "palm": [x, y, z], "normal": [..]} or None   # asset frame (= the source's standing frame)

The deformation is a two-joint blend: vertices of the arm (by distance to the shoulder->fingertip axis) rotate about
the shoulder with a smooth weight that ramps over the armpit, then about the elbow (forearm + hand) with a twist
distributed along the forearm that turns the palm up. Joints come from the mesh: fingertip = lowest point on the arm's
side, wrist = the points 16-20 cm from it, shoulder = the arm-side points at the top of the arm. Collision meshes get
the same deformation (PhysX rebuilds their convex hulls from the points). The output references the source and only
overrides points: materials, physics and the rest of the mesh stay the source's.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Optional

POSE_VERSION = 4               # 2: forearm lower + wrist levels the palm; 3: scaled to HEIGHT_M (G2 reach); 4: body footprint
STAMP = "bmkgen_pose.json"
HEIGHT_M = 1.62                          # the posed person is scaled to this height (palm ~0.97 m: G2's top-grasp place
                                         # reach; at 1.74 m the palm sat at 1.04-1.11 m, s5 0/8 'reach', 12-06)
UPPER_DIR = (0.18, -0.20, -1.0)          # upper arm: hanging, slightly forward and out (clear of the chest; right arm, y mirrored)
FORE_DIR = (1.0, 0.05, -0.75)            # forearm: forward and down, the wrist levels the palm
ELBOW_AT = 0.53                          # elbow along shoulder -> wrist


def _np():
    import numpy as np
    return np


def _rot_between(a, b):
    np = _np()
    from scipy.spatial.transform import Rotation as R
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    if np.linalg.norm(v) < 1e-9:
        return R.identity()
    return R.from_rotvec(v / np.linalg.norm(v) * math.acos(max(-1.0, min(1.0, float(a @ b)))))


def _smooth(x, a, b):
    np = _np()
    s = np.clip((x - a) / (b - a), 0.0, 1.0)
    return s * s * (3 - 2 * s)


def landmarks(W, side: str = "right") -> dict:
    """shoulder / elbow / wrist / fingertip of one arm from the standing-frame points W (n, 3)"""
    np = _np()
    sg = -1.0 if side == "right" else 1.0
    y = W[:, 1] * sg
    armside = W[(y > 0.40) & (W[:, 2] < 1.10)]
    tip = armside[np.argmin(armside[:, 2])]
    d = np.linalg.norm(armside - tip, axis=1)
    wrist = armside[(d > 0.16) & (d < 0.20)].mean(0)
    top = W[(y > 0.12) & (W[:, 2] > W[:, 2].max() * 0.765) & (W[:, 2] < W[:, 2].max() * 0.83)]
    shoulder = top.mean(0)
    shoulder[1] = sg * max(0.12, abs(shoulder[1]))
    elbow = shoulder + ELBOW_AT * (wrist - shoulder)
    return {"shoulder": shoulder, "elbow": elbow, "wrist": wrist, "tip": tip, "sign": sg}


def arm_frame(W, lm: dict):
    """t (along shoulder -> fingertip, m), rad (distance to that axis), tW, tE for points W"""
    np = _np()
    S, E, WR, TIP = lm["shoulder"], lm["elbow"], lm["wrist"], lm["tip"]
    ax = (TIP - S) / np.linalg.norm(TIP - S)
    t = (W - S) @ ax
    rad = np.linalg.norm((W - S) - np.outer(t, ax), axis=1)
    return t, rad, float((WR - S) @ ax), float((E - S) @ ax)


def harmonic_weights(W, tris, lm: dict, iters: int = 400):
    """arm membership 0..1 over the visual mesh: 1 on the arm core, 0 on the torso, harmonic (graph Laplacian) in the
    armpit web between them, so the skin there folds in with the arm instead of standing out as a flap (12-06: a
    weight ramp along the arm axis left the A-pose armpit web half-rotated, a wing beside the shoulder blade)"""
    np = _np()
    import scipy.sparse as sp
    t, rad, tW, tE = arm_frame(W, lm)
    sg = lm["sign"]
    ys = W[:, 1] * sg
    # weld duplicated vertices (uv seams) so the weights do not jump across a seam
    key = np.round(W, 5)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = int(inv.max()) + 1
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = inv[e]
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    Wn = sp.diags(1.0 / np.maximum(deg, 1)) @ A
    tn = np.zeros(n); rn = np.zeros(n); yn = np.zeros(n)
    tn[inv], rn[inv], yn[inv] = t, rad, ys
    core = (tn > 0.07) & (rn < 0.065) & (yn > 0.13)
    core |= (tn > tE) & (yn > 0.12) & (rn < 0.13)          # forearm + hand
    torso = (yn < 0.115) | (tn < -0.05) | ((rn > 0.11) & (tn < tE))
    free = ~(core | torso)
    w = core.astype(float)
    for _ in range(iters):
        w[free] = (Wn @ w)[free]
    return w[inv]


def deform(W, lm: dict, ang: Optional[float] = None, w_arm=None, wrist: Optional[float] = None):
    """(posed points, arm mask, palm dict) for standing-frame points W; ang = the forearm twist (rad) solved on the
    visual mesh (None: solve it here from W's hand points; the collision hulls are too coarse for that); w_arm = arm
    membership per point (harmonic_weights; None: a soft radius / side rule); wrist = the wrist extension (rad) that
    levels the palm (solved with ang)"""
    np = _np()
    from scipy.spatial.transform import Rotation as R
    S, E, WR, TIP, sg = lm["shoulder"], lm["elbow"], lm["wrist"], lm["tip"], lm["sign"]
    axis = TIP - S
    ax = axis / np.linalg.norm(axis)
    t = (W - S) @ ax
    rad = np.linalg.norm((W - S) - np.outer(t, ax), axis=1)
    tW, tE = float((WR - S) @ ax), float((E - S) @ ax)
    if w_arm is None:
        r_in = np.where(t > tW - 0.03, 0.13, 0.08) + 0.05 * np.clip(-t / 0.06, 0, 1)
        w_arm = (1.0 - _smooth(rad, r_in, r_in + 0.035)) * _smooth(W[:, 1] * sg, 0.095, 0.135) * (t > -0.06)
    arm = w_arm > 0.5
    m = np.array([1.0, sg * -1.0, 1.0])          # right-arm directions -> this side (mirror y for the left arm)
    u1 = np.asarray(UPPER_DIR) * m
    f1 = np.asarray(FORE_DIR) * m
    u1, f1 = u1 / np.linalg.norm(u1), f1 / np.linalg.norm(f1)
    R1 = _rot_between(E - S, u1)
    E1 = S + R1.apply(E - S)
    R2 = _rot_between(R1.apply(WR - E), f1)
    if ang is None:
        # palm normal of the A-pose hand: thinnest axis of the hand points, pointing to the body (+y for the right hand)
        hand0 = W[arm & (t > tW + 0.02)]
        c0 = hand0.mean(0)
        ev, evec = np.linalg.eigh(np.cov((hand0 - c0).T))
        n0 = evec[:, 0] * (1 if evec[1, 0] * -sg > 0 else -1)
        n2 = (R2 * R1).apply(n0)
        proj = n2 - (n2 @ f1) * f1
        up = np.array([0.0, 0.0, 1.0]) - f1[2] * f1
        ang = math.atan2(float(np.cross(proj, up) @ f1), float(proj @ up))
    w_sh = w_arm
    w_el = _smooth(t, tE - 0.04, tE + 0.04) * w_arm
    w_tw = _smooth(t, tE, tW) * w_arm
    P = W + (S + R1.apply(W - S) - W) * w_sh[:, None]
    idx = np.where(w_el > 0)[0]
    if len(idx):
        q = P[idx] - E1
        rv = R2.as_rotvec()
        q = np.stack([R.from_rotvec(rv * w).apply(v) for v, w in zip(q, w_el[idx])])
        q = np.stack([R.from_rotvec(f1 * ang * w).apply(v) for v, w in zip(q, w_tw[idx])])
        P[idx] = E1 + q
    # wrist: extend the hand about the lateral axis through the wrist so the palm faces up (the forearm points down)
    WR1 = E1 + R2.apply(R1.apply(WR - E))
    lat = np.cross(f1, [0.0, 0.0, 1.0])
    lat = lat / np.linalg.norm(lat)
    hsel = arm & (t > tW + 0.02)
    if wrist is None:
        hand = P[hsel]
        if len(hand) < 10:
            wrist = 0.0
        else:
            c = hand.mean(0)
            ev, evec = np.linalg.eigh(np.cov((hand - c).T))
            n = evec[:, 0] * (1 if evec[2, 0] > 0 else -1)
            nq = n - (n @ lat) * lat
            wrist = math.atan2(float(np.cross(nq, [0.0, 0.0, 1.0]) @ lat), float(nq[2]))
    w_wr = _smooth(t, tW - 0.01, tW + 0.03) * w_arm
    idx = np.where(w_wr > 0)[0]
    if len(idx):
        P[idx] = WR1 + np.stack([R.from_rotvec(lat * wrist * w).apply(v) for v, w in zip(P[idx] - WR1, w_wr[idx])])
    hand = P[hsel]
    if len(hand) < 10:
        return P, arm, {"twist": ang, "wrist": wrist}
    c = hand.mean(0)
    ev, evec = np.linalg.eigh(np.cov((hand - c).T))
    n = evec[:, 0] * (1 if evec[2, 0] > 0 else -1)
    top = float(np.percentile(hand[:, 2], 85))
    palm = {"side": "right" if sg < 0 else "left", "palm": [round(float(c[0]), 4), round(float(c[1]), 4), round(top, 4)],
            "normal": [round(float(v), 3) for v in n], "twist_deg": round(math.degrees(ang), 1),
            "wrist_deg": round(math.degrees(wrist), 1), "twist": ang, "wrist": wrist}
    return P, arm, palm


def write_receiving(src_usda: str, out_usda: str, side: str = "right") -> dict:
    """posed copy of a stood-up mannequin: out_usda references src_usda and overrides the mesh points"""
    np = _np()
    from pxr import Sdf, Usd, UsdGeom, Vt
    src, out = Path(src_usda).resolve(), Path(out_usda)
    out.parent.mkdir(parents=True, exist_ok=True)
    sst = Usd.Stage.Open(str(src))
    meshes = [p for p in Usd.PrimRange(sst.GetPseudoRoot(), Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
    vis = [p for p in meshes if "collision" not in str(p.GetPath()).lower()]
    if not vis:
        raise ValueError(f"{src}: no visual mesh")
    data = {}
    for p in meshes:
        L = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
        M = np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)
        data[p.GetPath()] = (L, M)
    vp = vis[0].GetPath()
    Lv, Mv = data[vp]
    Wv = Lv @ Mv[:3, :3] + Mv[3, :3]
    scale = HEIGHT_M / float(Wv[:, 2].max() - min(0.0, float(Wv[:, 2].min()))) if HEIGHT_M else 1.0
    lm = landmarks(Wv, side)
    mv = UsdGeom.Mesh(sst.GetPrimAtPath(vp))
    cnt, idx = np.asarray(mv.GetFaceVertexCountsAttr().Get()), np.asarray(mv.GetFaceVertexIndicesAttr().Get())
    tris, k = [], 0
    for c in cnt:
        f = idx[k:k + c]
        k += c
        tris += [(f[0], f[j], f[j + 1]) for j in range(1, c - 1)]
    wv = harmonic_weights(Wv, np.asarray(tris), lm)
    _, _, palm = deform(Wv, lm, None, wv)
    ang, wrist = palm.pop("twist"), palm.pop("wrist")
    palm["palm"] = [round(v * scale, 4) for v in palm["palm"]]
    # body footprint (torso + legs, without the held-out arm): the floor footprint the layout keeps the robot base off;
    # the palm is where the robot reaches to (a box over the whole posed mesh kept the base 0.1 m short of the stance)
    Pv, armv, _ = deform(Wv, lm, ang, wv, wrist)
    body = Pv[(~armv) & (np.abs(Pv[:, 1]) < 0.24)] * scale
    palm["body_lo"] = [round(float(v), 4) for v in body.min(0)]
    palm["body_hi"] = [round(float(v), 4) for v in body.max(0)]
    palm["height_m"] = round(float(Wv[:, 2].max()) * scale, 3)
    from scipy.spatial import cKDTree
    tree = cKDTree(Wv)
    if out.exists():
        out.unlink()
    st = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    dp = sst.GetDefaultPrim()
    root = st.DefinePrim(dp.GetPath(), dp.GetTypeName())
    root.GetReferences().AddReference(os.path.relpath(src, out.parent))
    st.SetDefaultPrim(root)
    for path, (L, M) in data.items():
        W = L @ M[:3, :3] + M[3, :3]
        w = wv if path == vp else wv[tree.query(W)[1]]
        P, arm, _ = deform(W, lm, ang, w, wrist)
        P = P * scale                                      # about the feet: the standing frame origin
        if np.abs(P - W).max() < 1e-6:
            continue
        Mi = np.linalg.inv(M)
        Lp = P @ Mi[:3, :3] + Mi[3, :3]
        o = st.OverridePrim(path)
        o.CreateAttribute("points", Sdf.ValueTypeNames.Point3fArray).Set(Vt.Vec3fArray.FromNumpy(Lp.astype(np.float32)))
        ext = UsdGeom.Mesh(o).ComputeExtent(Vt.Vec3fArray.FromNumpy(Lp.astype(np.float32)))
        o.CreateAttribute("extent", Sdf.ValueTypeNames.Float3Array).Set(ext)
    info = {"version": POSE_VERSION, "pose": "receive", "src": str(src), **palm,
            "landmarks": {k: [round(float(x), 4) for x in v] for k, v in lm.items() if k != "sign"},
            "by": "bmkgen/human_pose.py write_receiving"}
    root.SetCustomDataByKey("bmkgen_hand", json.dumps(palm))
    st.GetRootLayer().Save()
    (out.parent / STAMP).write_text(json.dumps(info, indent=1))
    return info


def palm_of(usda: str) -> Optional[dict]:
    """the recorded palm of a posed person (STAMP next to it), asset frame; None for an unposed asset"""
    try:
        d = json.loads((Path(usda).parent / STAMP).read_text())
        return d if d.get("palm") else None
    except (OSError, ValueError):
        return None


def ensure(out_usda: str, spec: dict) -> bool:
    """project asset `pose: {from: <stood-up mannequin usda>, kind: receive, side: right}`: (re)build out_usda when
    missing or older than POSE_VERSION. True when it built."""
    d = palm_of(out_usda)
    if Path(out_usda).exists() and d and int(d.get("version", 0)) >= POSE_VERSION:
        return False
    if (spec or {}).get("kind", "receive") != "receive":
        raise ValueError(f"unknown pose kind {spec.get('kind')}")
    write_receiving(spec["from"], out_usda, spec.get("side", "right"))
    return True
