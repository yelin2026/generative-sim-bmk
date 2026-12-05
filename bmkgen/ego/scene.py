"""Scene facts that can be read off an ego episode without a dense reconstruction.

  floor       from the whole-body foot joints (per-frame lowest foot joint, robust low percentile, minus the joint's
              height above the sole) and, as a cross-check, the densest horizontal layer of the sparse SLAM map near it
  start support   the surface the objects start on: object bottom heights (mesh under the start pose) -> one height;
              its footprint from map points in that layer around the objects
  end state   per object: resting pose after its last release, tilt of its up axis, bottom height above the floor,
              whether anything in the sparse map supports it, and (for objects with a handle) the handle point in the
              world - for cups hung on a rack these are the hook positions
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np

from .. import rules
from .events import HoldSegment
from .reader import SMPLX_FEET, EgoEpisode


@lru_cache(maxsize=16)
def mesh_vertices(path: str) -> np.ndarray:
    import trimesh
    m = trimesh.load(path, force="mesh", process=False)
    return np.asarray(m.vertices, float)


def handle_point(V: np.ndarray) -> Optional[dict]:
    """handle of a mug-like mesh in its own frame: vertices farthest from the body axis (object z). None when the
    radial profile has no clear outlier (no handle)."""
    if len(V) < 50:
        return None
    c = np.median(V[:, :2], axis=0)
    r = np.linalg.norm(V[:, :2] - c, axis=1)
    body_r = float(np.percentile(r, 60))
    thr = np.percentile(r, 100 - rules.EGO_HANDLE_VERTEX_PCT)
    if thr < body_r * rules.EGO_HANDLE_MIN_RADIUS_RATIO:
        return None
    sel = V[r >= thr]
    p = sel.mean(axis=0)
    radial = np.r_[p[:2] - c, 0.0]
    radial /= np.linalg.norm(radial) + 1e-12
    return {"point": p.round(5).tolist(), "radial": radial.round(4).tolist(), "body_radius_m": round(body_r, 4),
            "reach_m": round(float(np.linalg.norm(p[:2] - c)), 4)}


def floor_height(ep: EgoEpisode) -> dict:
    feet = ep.body[:, SMPLX_FEET, 2]
    low = np.nanmin(feet, axis=1)
    low = low[np.isfinite(low)]
    out: dict = {"from_feet": None, "from_map": None, "frames": int(len(low))}
    if len(low):
        out["from_feet"] = round(float(np.percentile(low, rules.EGO_FLOOR_FOOT_PCT)) - rules.EGO_FOOT_JOINT_SOLE_M, 4)
    P = ep.map_points
    if len(P) and out["from_feet"] is not None:
        z = P[:, 2]
        near = z[np.abs(z - out["from_feet"]) < 0.3]
        if len(near) > 20:
            h, e = np.histogram(near, bins=np.arange(near.min(), near.max() + 0.02, 0.02))
            k = int(h.argmax())
            out["from_map"] = round(float(near[(near >= e[k]) & (near < e[k + 1])].mean()), 4)
            out["map_points_in_layer"] = int(h[k])
    out["z"] = out["from_feet"] if out["from_feet"] is not None else out["from_map"]
    return out


def _bottom_z(T: np.ndarray, V: np.ndarray) -> float:
    return float((V @ T[:3, :3].T + T[:3, 3])[:, 2].min())


def _tilt_deg(T: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))


def _layer_footprint(P: np.ndarray, z: float, centre: np.ndarray, radius: float) -> Optional[dict]:
    sel = P[(np.abs(P[:, 2] - z) < rules.EGO_PLANE_TOL_M) & (np.linalg.norm(P[:, :2] - centre, axis=1) < radius)]
    if len(sel) < 8:
        return {"points": int(len(sel))}
    xy = sel[:, :2]
    mu = xy.mean(axis=0)
    U, S, Vt = np.linalg.svd(xy - mu, full_matrices=False)
    proj = (xy - mu) @ Vt.T
    lo, hi = np.percentile(proj, 5, axis=0), np.percentile(proj, 95, axis=0)
    return {"points": int(len(sel)), "centre_xy": (mu + ((lo + hi) / 2) @ Vt).round(4).tolist(),
            "size_m": (hi - lo).round(3).tolist(), "yaw_deg": round(float(np.degrees(np.arctan2(Vt[0, 1], Vt[0, 0]))), 1)}


def analyse(ep: EgoEpisode, segs: List[HoldSegment]) -> dict:
    floor = floor_height(ep)
    fz = floor["z"]
    first: Dict[str, HoldSegment] = {}
    last: Dict[str, HoldSegment] = {}
    for s in segs:
        first.setdefault(s.obj, s)
        last[s.obj] = s
    objs: Dict[str, dict] = {}
    starts = []
    for oid, o in ep.objects.items():
        V = mesh_vertices(o.mesh) if o.mesh else np.zeros((0, 3))
        d: dict = {"name_zh": o.name_zh, "mesh": o.mesh, "mass_kg": o.mass_kg, "extent_m": o.extent_m,
                   "handle": handle_point(V) if len(V) else None}
        for tag, seg, key in (("start", first.get(oid), "pose_before"), ("end", last.get(oid), "pose_after")):
            if seg is None or getattr(seg, key) is None:
                continue
            T = np.asarray(getattr(seg, key))
            e = {"frame": seg.frame_before if tag == "start" else seg.frame_after,
                 "pos": T[:3, 3].round(4).tolist(), "tilt_deg": round(_tilt_deg(T), 1),
                 "yaw_deg": round(float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))), 1)}
            if len(V):
                bz = _bottom_z(T, V)
                e["bottom_z"] = round(bz, 4)
                if fz is not None:
                    e["bottom_above_floor_m"] = round(bz - fz, 4)
                P = ep.map_points
                if len(P):
                    under = P[(np.linalg.norm(P[:, :2] - T[:2, 3], axis=1) < rules.EGO_SUPPORT_RADIUS_M)
                              & (P[:, 2] < bz + 0.01) & (P[:, 2] > bz - rules.EGO_SUPPORT_DEPTH_M)]
                    e["map_support_points"] = int(len(under))
                if d["handle"]:
                    hp = np.asarray(d["handle"]["point"])
                    e["handle_world"] = (T[:3, :3] @ hp + T[:3, 3]).round(4).tolist()
                    # pin axis through the handle loop: normal of the plane spanned by the body axis and the radial
                    # direction of the handle
                    rad = T[:3, :3] @ np.asarray(d["handle"]["radial"])
                    pin = np.cross(T[:3, 2], rad)
                    e["handle_loop_axis_world"] = (pin / (np.linalg.norm(pin) + 1e-12)).round(4).tolist()
            d[tag] = e
            if tag == "start" and "bottom_z" in e:
                starts.append((T[:3, 3], e["bottom_z"]))
        objs[oid] = d
    support = None
    if starts:
        zs = np.array([b for _, b in starts])
        sz = float(np.median(zs))
        centre = np.mean([p[:2] for p, _ in starts], axis=0)
        support = {"top_z": round(sz, 4), "spread_m": round(float(zs.max() - zs.min()), 4),
                   "height_above_floor_m": round(sz - fz, 4) if fz is not None else None,
                   "footprint": _layer_footprint(ep.map_points, sz, centre, rules.EGO_SUPPORT_SEARCH_M)}
    # end state: hung (tilted / unsupported, above the start support) or placed
    hooks = []
    for oid, d in objs.items():
        e = d.get("end")
        if not e:
            continue
        hung = (e.get("map_support_points", 0) < rules.EGO_MIN_SUPPORT_POINTS and e["tilt_deg"] > rules.EGO_HUNG_TILT_DEG)
        e["state"] = "hung" if hung else "resting"
        if hung and "handle_world" in e:
            hooks.append({"obj": oid, "point": e["handle_world"], "loop_axis": e["handle_loop_axis_world"]})
    fixture = None
    if hooks:
        H = np.array([h["point"] for h in hooks])
        fixture = {"kind": "hooks", "hooks": hooks, "centre": H.mean(axis=0).round(4).tolist(),
                   "z_range": [round(float(H[:, 2].min()), 4), round(float(H[:, 2].max()), 4)],
                   "height_above_floor_m": round(float(H[:, 2].mean() - fz), 4) if fz is not None else None}
    head = ep.T_world_head[:, :3, 3]
    hf = head[np.isfinite(head[:, 0])]
    path = float(np.linalg.norm(np.diff(hf[:, :2], axis=0), axis=1).sum()) if len(hf) > 1 else 0.0
    walk = {"head_path_m": round(path, 3),
            "head_height_above_floor_m": round(float(np.median(hf[:, 2]) - fz), 3) if fz is not None and len(hf) else None,
            "start_xy": hf[0, :2].round(3).tolist() if len(hf) else None,
            "end_xy": hf[-1, :2].round(3).tolist() if len(hf) else None}
    if support and fixture:
        walk["support_to_fixture_m"] = round(float(np.linalg.norm(
            np.asarray(fixture["centre"][:2]) - np.mean([p[:2] for p, _ in starts], axis=0))), 3)
    return {"floor": floor, "start_support": support, "end_fixture": fixture, "objects": objs, "walk": walk}
