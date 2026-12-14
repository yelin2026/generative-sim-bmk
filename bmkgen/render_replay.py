"""Render recorded episodes (oracle / null policy / model runs) to mp4: state restore only, no physics step.

    python3 -m bmkgen.render_replay <job.json>        # inside the Isaac container (tools/run_in_isaac.sh / tools/sim_host_run.sh)
    python3 -m bmkgen.render_replay --one <episode.json>   # one episode in this process (what the job loop runs)

job.json = {"episodes": [episode, ...], "speed": 2.0, "fps": 20, "size": [960, 720]}
episode  = {"hook": <hook dir: states.jsonl, snapshots.jsonl, meta.json, result.json>, "out": <mp4>,
            "title": "...", "task": <genie task name, default meta.json task>}
Each episode runs in its own Kit process (a fresh stage per scene; a crash costs one video), sequentially on the GPU
slot the job got; a receipt <out>.json sits next to every mp4 (frames, restore error, wall time, or the error).

What is replayed (bmk hook files, evaluate_sim_bmk bmk/adapters):
  states.jsonl     20 Hz: objects pos + quat (wxyz, rigid body pose), robot.base [x, y, yaw_deg], joints "robot.<dof>"
                   (the 14 arm joints + the 2 gripper drive joints), grippers.{left,right}.pos (gripper centre, used to
                   measure the restore error)
  fluid_particles.json / .bin  (liquid tasks, bmkgen/fluid.py FluidRecorder): sampled particle positions at ~5 Hz;
                   the replay turns the isosurface off, draws the recorded particles as spheres (radius scaled by the
                   sampling) and puts them at the record nearest to each frame, so the video shows the liquid
  cloth_nodes.json / .bin  (towel tasks, bmkgen/cloth.py ClothRecorder): every cloth node at ~10 Hz; the replay
                   takes the deformable body off the towel mesh (no physics step moves it) and sets its points from the
                   record nearest to each frame (authored point -> nearest node of the first record)
  snapshots.jsonl  1 Hz: robot base pose (z, quat), every dof (waist, head, wheels, passive gripper joints),
                   articulated scene objects (microwave door ...): linearly interpolated between snapshots, the 20 Hz
                   values override them
The stage is put together like genie's own replay viewer (geniesim_benchmark/teleop/replay_viewer.py): the task's
background scene_usd at /World, the task scene.usda at /Workspace, the robot USD at the robot cfg base_prim_path, the
articulation re-rooted at <base>/base_link; a frame = set poses / joint positions, update kinematics, render (the
physics time is checked to stay constant). Frames after the hook's early stop (bmkgen_early_stop: copies of the last
state) are cut to HOLD_S.

Views (side by side, title bar on top): "follow" = a camera behind and above the robot base looking past it
(smoothed, so it does not swing with every base turn) and "head" = the robot's head camera (what a policy sees).
The follow camera keeps clear of the background scene: Occluders (world boxes of the scene's meshes: shelf, plant,
wall ...) and SplatField (3D Gaussian splat backgrounds, ParticleField3DGaussianSplat: the opacity-weighted gaussian
density in front of the lens). When its eye sits in / next to one or the near part of its line of sight crosses one,
it moves to the next clear placement of FOLLOW_PLACES_ALL (FOLLOW_PLACES, then a ring all round the robot; none clear:
the least blocked one; 12-06 fine_stack, kosmo_appliances: the default eye looked
through a floater 0.6 m in front of the lens, a third of the frame was blur; the splats were captured from where a
person stands, a camera 2 m up and behind the robot sees the reconstruction's empty-space gaussians up close).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from bisect import bisect_right
from pathlib import Path
from typing import Dict, List, Optional

GENIE_ROOT = os.environ.get("BMKGEN_GENIE_ROOT", "/workspace")
ASSETS_ROOT = os.environ.get("BMKGEN_ASSETS_ROOT", "/geniesim_assets")
GS_REL = "source/geniesim_benchmark/src/geniesim_benchmark"
HEAD_CAM = "head_link3/head_front_Camera"
GRIP_LINK = {"left": "gripper_l_center_link", "right": "gripper_r_center_link"}
HOLD_S = 2.0                 # seconds of the final state kept after the episode's early stop
WARMUP_RENDERS = 40          # renders before the first frame (shader compile, texture streaming)
# Renders per video frame. The rgb annotator returns the image of the state set ~5 renders earlier, and after a camera
# move the RTX lighting / denoiser needs more renders to settle (12-10 NAV-1 on mm-dev8: 1, 2, 4 renders -> the previous
# frame's image, 5 -> a half-way blend, 6 -> current but a grey veil / a bright disc on the floor while the robot drives,
# 12 -> clean; async rendering / waitIdle / sampled lighting settings make no difference). With the old fixed 2 every
# frame showed the state 2-3 frames back and now and then a blend or an empty buffer: judder, objects shaking while the
# robot moves, black / half-drawn frames, brightness pumping. Now: RENDERS_PER_FRAME renders, then one more at a time
# until two consecutive images of every view differ by less than SETTLE_TOL (mean |grey diff| on a 1/4 grid, 0..255),
# at most SETTLE_MAX more: a still scene costs RENDERS_PER_FRAME, a moving camera renders until the image is final
RENDERS_PER_FRAME = int(os.environ.get("BMKGEN_RENDERS_PER_FRAME", "8"))
SETTLE_MAX = int(os.environ.get("BMKGEN_SETTLE_MAX", "16"))
SETTLE_TOL = float(os.environ.get("BMKGEN_SETTLE_TOL", "0.35"))
BLANK_RETRIES = 4            # extra renders when a view still comes back empty / black
FOLLOW_BACK, FOLLOW_SIDE, FOLLOW_UP = 2.3, 0.7, 1.9   # m behind / to the side / above the base
FOLLOW_AHEAD, FOLLOW_LOOK_Z = 0.7, 0.85                # look at a point this far in front of the base, at this height
FOLLOW_SMOOTH_S = 0.8        # time constant of the follow camera (s)
FOLLOW_PLACES = [(2.3, 0.7, 1.9), (2.3, -0.7, 1.9), (1.8, 0.35, 2.1), (1.8, -0.35, 2.1), (2.6, 0.0, 2.5),
                 (1.3, 0.0, 2.3), (1.0, 0.5, 2.0), (1.0, -0.5, 2.0)]   # (back, side, up) tried in order


def _ring_places():
    """more placements all round the robot (12-10 SimReady 3DGS rooms: in the small meeting room / hotel lobby every
    FOLLOW_PLACES eye sat behind a glass wall or in the reconstruction's floaters): azimuth from behind (0) to in front
    (180), nearer distances, two heights; tried after FOLLOW_PLACES, behind / far / high first"""
    out = []
    for d in (2.0, 1.5, 1.1, 0.8):
        for az in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
            for up in (1.9, 1.5):
                out.append((round(d * math.cos(math.radians(az)), 3), round(d * math.sin(math.radians(az)), 3), up))
    return out


FOLLOW_PLACES_ALL = FOLLOW_PLACES + _ring_places()
FOLLOW_RESEARCH_FRAMES = 10  # no clear placement: look again for one every this many frames (the least-blocked is kept)
OCC_PAD = 0.25               # m: clearance kept around the eye and the line of sight
OCC_NEAR_TARGET = 0.9        # m: the last part of the line of sight (robot, its table) may be crossed
OCC_MAX_DIM = 4.0            # m: boxes this large in both horizontal directions (floor, ceiling, room shell) are not
                             # occluders; a wall (long but thin, 12-10 sr33 HRI-2 dining room 5.4 x 0.15 m) is
OCC_THIN = 0.6               # m: a box at most this thick in x or y counts as a wall whatever its length
PHYSX_SWEEP_R = 0.15         # m: sphere swept from the look-at point to the eye against the scene colliders
SPLAT_ROI_M = 10.0           # gaussians within this distance (xy) of the robot's start count
SPLAT_MIN_OPACITY = 0.02
SPLAT_NEAR_M = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)   # sample points along the line of sight from the eye
SPLAT_MAX_DENSITY = 0.5      # sum of opacity x gaussian falloff at a sample point (fine_stack L0: floater 3.4, clear 0)
FOLLOW_FOCAL_MM, FOLLOW_APERTURE_MM = 14.0, 20.955     # follow camera: focal length, horizontal aperture (USD default)
FRUSTUM_RAYS = 0.85          # rays through the image centre, edges and corners at this fraction of the half field of view
DEFAULTS = {"speed": 2.0, "fps": 20, "size": [960, 720]}   # 12-09 HD (was 480x360 / 15 fps / crf 30, ~2 MB per 90 s for the slow
                                                           # 8-GPU host link; devboxes write to CPFS, no transfer limit)
VIDEO_CRF = int(os.environ.get("BMKGEN_VIDEO_CRF", "20"))      # libx264 quality (lower = sharper; was 30)
VIDEO_PRESET = os.environ.get("BMKGEN_VIDEO_PRESET", "medium")
# RTX anti-aliasing (/rtx/post/aa/op: 0 off, 1 TAA, 2 FXAA, 3 DLSS, 4 DLAA). Kit's default DLSS renders at a lower internal
# resolution and reconstructs over time: smeared furniture for a few frames after the view moves and a noisy PET bottle
# (SimReady hotel 12-09); DLAA keeps the native resolution (the ego videos switched 12-07)
VIDEO_AA = int(os.environ.get("BMKGEN_VIDEO_AA", "4"))


# ----------------------------------------------------------------------------- recorded frames (no Isaac)
def yaw_quat(yaw_deg: float) -> List[float]:
    h = math.radians(yaw_deg) / 2
    return [math.cos(h), 0.0, 0.0, math.sin(h)]


def quat_yaw_deg(q) -> float:
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _lerp(a, b, u):
    return [x + (y - x) * u for x, y in zip(a, b)]


class SnapTrack:
    """1 Hz snapshots, linearly interpolated in t: robot dofs, base z, articulated objects"""

    def __init__(self, snaps: List[dict]):
        self.s = sorted(snaps, key=lambda x: x["t"])
        self.t = [x["t"] for x in self.s]
        self.dofs = list(self.s[0]["robot"]["dof_names"]) if self.s else []

    def _pair(self, t):
        i = bisect_right(self.t, t)
        if i <= 0:
            return self.s[0], self.s[0], 0.0
        if i >= len(self.s):
            return self.s[-1], self.s[-1], 0.0
        a, b = self.s[i - 1], self.s[i]
        return a, b, (t - a["t"]) / max(1e-9, b["t"] - a["t"])

    def robot_q(self, t) -> Dict[str, float]:
        a, b, u = self._pair(t)
        return dict(zip(self.dofs, _lerp(a["robot"]["q"], b["robot"]["q"], u)))

    def base_z(self, t) -> float:
        a, b, u = self._pair(t)
        return a["robot"]["base_pos"][2] + (b["robot"]["base_pos"][2] - a["robot"]["base_pos"][2]) * u

    def articulations(self, t) -> Dict[str, List[float]]:
        a, b, u = self._pair(t)
        out = {}
        for k, v in (a.get("articulations") or {}).items():
            w = (b.get("articulations") or {}).get(k, v)
            if len(w.get("q", [])) == len(v.get("q", [])):
                out[k] = _lerp(v["q"], w["q"], u)
        return out


def episode_end(result: dict) -> Optional[float]:
    """sim time after which states.jsonl only repeats the last state (the early stop's static extension)"""
    es = result.get("bmkgen_early_stop") or {}
    return float(es["t"]) if es.get("t") is not None else None


BASE_SMOOTH_S = float(os.environ.get("BMKGEN_BASE_SMOOTH_S", "0.25"))   # half window of the base pose low-pass
_BASE_RE = None


def _base_sample(ln: str):
    """(x, y, yaw) of the 20 Hz robot base from a states.jsonl line without parsing it, or None"""
    global _BASE_RE
    import re
    if _BASE_RE is None:
        _BASE_RE = re.compile(r'"base": \[([-0-9.eE]+), ([-0-9.eE]+), ([-0-9.eE]+)\]')
    i = ln.find('"robot": {')
    m = _BASE_RE.search(ln, i) if i >= 0 else None
    return tuple(float(v) for v in m.groups()) if m else None


def smooth_base(frames: List[dict], samples: List[tuple], half: float = BASE_SMOOTH_S) -> int:
    """zero-phase low-pass of the base x, y, yaw over every 20 Hz state (12-10 sr33 GRS-6: the chassis rocks in place
    while the arms move, yaw flips +-0.5 deg every 0.05 s; the head camera sits on it, so the whole head view shook).
    Triangular window of +-half s; slow motion (driving, turning) passes unchanged, lag-free. Returns frames changed"""
    if half <= 0 or len(samples) < 3:
        return 0
    ts = [a[0] for a in samples]
    yaw, acc = [], 0.0
    for i, a in enumerate(samples):                      # unwrapped yaw
        if i:
            acc += (a[3] - samples[i - 1][3] + 180.0) % 360.0 - 180.0
        yaw.append(samples[0][3] + acc)
    n = 0
    for fr in frames:
        if not fr.get("base_from_state"):
            continue
        t = fr["t"]
        lo, hi = bisect_right(ts, t - half), bisect_right(ts, t + half)
        sw = sx = sy = syaw = 0.0
        for j in range(lo, hi):
            w = 1.0 - abs(ts[j] - t) / half
            if w <= 0:
                continue
            sw += w; sx += w * samples[j][1]; sy += w * samples[j][2]; syaw += w * yaw[j]
        if sw <= 0:
            continue
        y = syaw / sw
        y = fr["yaw"] + ((y - fr["yaw"] + 180.0) % 360.0 - 180.0)
        fr["base_pos"] = [sx / sw, sy / sw, fr["base_pos"][2]]
        fr["yaw"], fr["base_quat"] = y, yaw_quat(y)
        n += 1
    return n


def read_frames(hook: Path, period_s: float, t_end: Optional[float] = None) -> List[dict]:
    """sampled replay frames: every period_s of sim time from states.jsonl (+ snapshots), up to t_end + HOLD_S"""
    snaps = [json.loads(ln) for ln in open(hook / "snapshots.jsonl", encoding="utf-8") if ln.strip()]
    if not snaps:
        raise RuntimeError(f"{hook}: snapshots.jsonl is empty")
    track = SnapTrack(snaps)
    frames, next_t, last = [], None, None
    base = []                                          # every 20 Hz base pose, for smooth_base
    with open(hook / "states.jsonl", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            # cheap prefix check before parsing ~20 kB per line: {"t": 12.35, ...
            try:
                t = float(ln[6:ln.index(",", 6)])
            except ValueError:
                t = json.loads(ln)["t"]
            if t_end is not None and t > t_end + HOLD_S + BASE_SMOOTH_S:
                break
            b = _base_sample(ln)
            if b is not None:
                base.append((t,) + b)
            if t_end is not None and t > t_end + HOLD_S:
                continue
            if next_t is not None and t + 1e-9 < next_t:
                continue
            st = json.loads(ln)
            next_t = (next_t if next_t is not None else t) + period_s
            frames.append(frame_from_state(st, track))
            last = st
    if not frames:
        raise RuntimeError(f"{hook}: no frames in states.jsonl")
    smooth_base(frames, base)
    return frames


def frame_from_state(st: dict, track: SnapTrack) -> dict:
    t = float(st["t"])
    q = track.robot_q(t)
    for k, v in (st.get("joints") or {}).items():
        if k.startswith("robot.") and k[6:] in q:
            q[k[6:]] = float(v)
    rb = (st.get("robot") or {}).get("base")
    if rb:
        base_pos, base_quat, yaw = [rb[0], rb[1], track.base_z(t)], yaw_quat(rb[2]), rb[2]
        from_state = True
    else:                                      # no 20 Hz base: the snapshot pose
        from_state = False
        a, _, _ = track._pair(t)
        base_pos, base_quat = a["robot"]["base_pos"], a["robot"]["base_quat"]
        yaw = quat_yaw_deg(base_quat)
    objs = {n: (o["pos"], o["quat"]) for n, o in (st.get("objects") or {}).items() if "pos" in o and "quat" in o}
    grip = {h: g.get("pos") for h, g in (st.get("grippers") or {}).items() if isinstance(g, dict)}
    closed = {h: bool(g.get("closed")) for h, g in (st.get("grippers") or {}).items() if isinstance(g, dict)}
    return {"t": t, "base_pos": base_pos, "base_quat": base_quat, "yaw": yaw, "q": q, "objects": objs,
            "arts": track.articulations(t), "grip": grip, "closed": closed, "base_from_state": from_state}


class Occluders:
    """axis-aligned world boxes of the background scene's meshes (furniture, shelves, plants ...); boxes larger than
    OCC_MAX_DIM (floor, walls, room shell) and boxes holding the look-at point are left out"""

    def __init__(self, lo, hi):
        import numpy as np
        self.lo = np.asarray(lo, float).reshape(-1, 3)
        self.hi = np.asarray(hi, float).reshape(-1, 3)

    def __len__(self):
        return len(self.lo)

    @classmethod
    def from_stage(cls, stage, root: str = "/World", max_dim: float = OCC_MAX_DIM) -> "Occluders":
        from pxr import Usd, UsdGeom
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                                  useExtentsHint=True)
        lo, hi = [], []
        top = stage.GetPrimAtPath(root)
        if not top or not top.IsValid():
            return cls([], [])
        for prim in Usd.PrimRange(top, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Gprim):
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if r.IsEmpty():
                continue
            a, b = list(r.GetMin()), list(r.GetMax())
            dx, dy = b[0] - a[0], b[1] - a[1]
            if max(dx, dy, b[2] - a[2]) > max_dim and not (min(dx, dy) <= OCC_THIN and max(dx, dy) > max_dim):
                continue
            lo.append(a)
            hi.append(b)
        return cls(lo, hi)

    def cost(self, eye, target) -> float:
        return 100.0 if self.blocked(eye, target) else 0.0

    def blocked(self, eye, target, pad: float = OCC_PAD, near_target: float = OCC_NEAR_TARGET) -> bool:
        """the eye is inside / within pad of a box, or the line of sight (up to near_target before the target) crosses one"""
        import numpy as np
        if not len(self.lo):
            return False
        a, b = np.asarray(eye, float), np.asarray(target, float)
        keep = ~np.all((self.lo <= b) & (b <= self.hi), axis=1)          # boxes around the target: its own table
        lo, hi = self.lo[keep] - pad, self.hi[keep] + pad
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            return bool(np.any(np.all((lo <= a) & (a <= hi), axis=1)))
        u_end = max(0.0, 1.0 - near_target / L)
        d = b - a
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        t1, t2 = (lo - a) / d, (hi - a) / d
        tmin = np.minimum(t1, t2).max(axis=1)
        tmax = np.maximum(t1, t2).min(axis=1)
        return bool(np.any((tmax >= np.maximum(tmin, 0.0)) & (tmin <= u_end)))


class PhysxOccluder:
    """scene colliders between the look-at point and the eye, by a PhysX sphere sweep (12-10 sr33: the 8th-floor
    meeting room's walls are one room-sized collision mesh and only the inside was scanned to gaussians, so neither the
    boxes nor the splat density saw the wall; the follow camera filmed CNT-1 through it). The robot and the task objects
    are not occluders; hits within OCC_NEAR_TARGET of the look-at point (the robot's table) are allowed"""

    def __init__(self, ignore):
        import omni.physx
        self.sq = omni.physx.get_physx_scene_query_interface()
        self.ignore = tuple(x.rstrip("/") + "/" for x in ignore if x)
        self.n = 1
        self.errors = 0

    def __len__(self):
        return self.n

    def _hit(self, eye, target) -> bool:
        L = math.dist(eye, target)
        if L < 1e-6:
            return False
        d = [(e - t) / L for e, t in zip(eye, target)]
        hits = []

        def report(h):
            path = str(h.collision or h.rigid_body or "")
            if not (path + "/").startswith(self.ignore) and h.distance > OCC_NEAR_TARGET:
                hits.append(path)
                return False                     # one is enough
            return True
        try:
            self.sq.sweep_sphere_all(PHYSX_SWEEP_R, target, d, L, report)
        except Exception:                        # noqa: BLE001 - no scene queries: the other checks decide
            self.errors += 1
            return False
        return bool(hits)

    def blocked(self, eye, target) -> bool:
        return self._hit(list(map(float, eye)), list(map(float, target)))

    def cost(self, eye, target) -> float:
        return 100.0 if self.blocked(eye, target) else 0.0


class SplatField:
    """3D Gaussian splat background (ParticleField3DGaussianSplat prims): density(points) = sum over gaussians of
    opacity x exp(-d^2 / 2 s^2), s = the gaussian's largest scale (capped 1.5 m), from KD-trees per scale band.
    blocked(eye, target): the density at SPLAT_NEAR_M along the line of sight exceeds SPLAT_MAX_DENSITY"""

    BANDS = ((0.0, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.5))

    def __init__(self, W, O, S):
        import numpy as np
        from scipy.spatial import cKDTree
        W, O, S = (np.asarray(v, float) for v in (W, O, S))
        self.n = len(W)
        self.trees = []
        for a, b in self.BANDS:
            m = (S > a) & (S <= b) if a > 0 else (S <= b)
            if m.any():
                self.trees.append((cKDTree(W[m]), O[m], S[m], 3.0 * b))

    def __len__(self):
        return self.n

    @classmethod
    def from_stage(cls, stage, center_xy, roi: float = SPLAT_ROI_M) -> Optional["SplatField"]:
        import numpy as np
        from pxr import Usd, UsdGeom
        Ws, Os, Ss = [], [], []
        for prim in stage.Traverse():
            if prim.GetTypeName() != "ParticleField3DGaussianSplat":
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            P = np.asarray(prim.GetAttribute("positions").Get(), np.float32)
            O = np.asarray(prim.GetAttribute("opacities").Get(), np.float32)
            S = np.asarray(prim.GetAttribute("scales").Get(), np.float32)
            if not len(P) or len(O) != len(P) or len(S) != len(P):
                continue
            M = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)
            W = P @ M[:3, :3] + M[3, :3]
            s = S.max(1) * float(np.linalg.norm(M[:3, :3], axis=1).mean())
            keep = (np.linalg.norm(W[:, :2] - np.asarray(center_xy, float)[None, :2], axis=1) < roi) & (O > SPLAT_MIN_OPACITY)
            Ws.append(W[keep])
            Os.append(O[keep])
            Ss.append(np.minimum(s[keep], 1.5))
        if not Ws or not sum(len(w) for w in Ws):
            return None
        return cls(np.concatenate(Ws), np.concatenate(Os), np.concatenate(Ss))

    def density(self, pts):
        import numpy as np
        pts = np.asarray(pts, float).reshape(-1, 3)
        out = np.zeros(len(pts))
        for tr, o, s, r in self.trees:
            for i, idx in enumerate(tr.query_ball_point(pts, r)):
                if idx:
                    d2 = ((tr.data[idx] - pts[i]) ** 2).sum(1)
                    out[i] += float((o[idx] * np.exp(-0.5 * d2 / s[idx] ** 2)).sum())
        return out

    def near_density(self, eye, target, aspect: float = 4.0 / 3.0) -> float:
        """largest density in the near part of the camera's view: SPLAT_NEAR_M along 9 rays (image centre, edge
        midpoints, corners at FRUSTUM_RAYS of the half field of view; a floater at the frame's edge smears it too,
        12-06 hri_handover L0), the centre ray stopping OCC_NEAR_TARGET before the target"""
        import numpy as np
        a, b = np.asarray(eye, float), np.asarray(target, float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            return float(self.density(a[None])[0])
        f = (b - a) / L
        r = np.cross(f, [0.0, 0.0, 1.0])
        r = r / (np.linalg.norm(r) or 1.0)
        u = np.cross(r, f)
        th = FOLLOW_APERTURE_MM / 2 / FOLLOW_FOCAL_MM * FRUSTUM_RAYS
        tv = th / aspect
        pts = [a]
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                d = f + i * th * r + j * tv * u
                d = d / np.linalg.norm(d)
                for k in SPLAT_NEAR_M[1:]:
                    if i == 0 and j == 0 and k >= L - OCC_NEAR_TARGET:
                        continue
                    pts.append(a + d * k)
        k = SPLAT_NEAR_M[-1] + 0.3                 # rest of the centre ray up to the robot: walls / glass in between
        while k < L - OCC_NEAR_TARGET:
            pts.append(a + f * k)
            k += 0.3
        return float(self.density(np.array(pts)).max())

    def blocked(self, eye, target) -> bool:
        return self.near_density(eye, target) > SPLAT_MAX_DENSITY

    def cost(self, eye, target) -> float:
        return self.near_density(eye, target)


class FollowCam:
    """eye behind / beside / above the base, target ahead of it; exponential smoothing of the base pose; with
    Occluders the eye takes the first clear placement of FOLLOW_PLACES (kept while it stays clear) and glides to it"""

    def __init__(self, occ=None):
        self.p = None
        self.occ = [o for o in (occ if isinstance(occ, (list, tuple)) else [occ]) if o is not None and len(o)]
        self.place = 0
        self.eye = None
        self.switches = 0
        self.blocked_frames = 0
        self.cuts = 0

    def _eye(self, px, py, c, s, place):
        back, side, up = place
        return [px - back * c - side * s, py - back * s + side * c, up]

    @staticmethod
    def _target(px, py, c, s, place):
        if place[0] < 0.3:      # beside / in front of the robot: look at the robot, not past it
            return [px + 0.2 * c, py + 0.2 * s, FOLLOW_LOOK_Z]
        return [px + FOLLOW_AHEAD * c, py + FOLLOW_AHEAD * s, FOLLOW_LOOK_Z]

    def update(self, x, y, yaw_deg, dt):
        if self.p is None:
            self.p = [x, y, math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))]
            a = 1.0
        else:
            a = 1 - math.exp(-max(dt, 1e-3) / FOLLOW_SMOOTH_S)
            c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
            self.p = [p + (v - p) * a for p, v in zip(self.p, (x, y, c, s))]
        px, py, c, s = self.p
        n = math.hypot(c, s) or 1.0
        c, s = c / n, s / n
        if not self.occ:
            pl = (FOLLOW_BACK, FOLLOW_SIDE, FOLLOW_UP)
            return self._eye(px, py, c, s, pl), self._target(px, py, c, s, pl)

        def blocked(e, tg):
            return any(o.blocked(e, tg) for o in self.occ)

        def cost(pl):
            e, tg = self._eye(px, py, c, s, pl), self._target(px, py, c, s, pl)
            return sum(o.cost(e, tg) for o in self.occ)
        cur = FOLLOW_PLACES_ALL[self.place]
        self.cooldown = getattr(self, "cooldown", 0) - 1
        if self.cooldown <= 0 and blocked(self._eye(px, py, c, s, cur), self._target(px, py, c, s, cur)):
            best, best_cost = self.place, None
            for i, pl in enumerate(FOLLOW_PLACES_ALL):        # first clear placement in preference order
                cst = cost(pl)                                # clear: every cost <= SPLAT_MAX_DENSITY (boxes: 0 / 100)
                if best_cost is None or cst < best_cost - 1e-6:
                    best, best_cost = i, cst
                if cst <= SPLAT_MAX_DENSITY:
                    best = i
                    break
            else:                                             # none clear: the least blocked, looked for again later
                self.blocked_frames += 1
                self.cooldown = FOLLOW_RESEARCH_FRAMES
            if best != self.place:
                self.switches += 1
                self.place = best
                self.jump = True
        elif self.cooldown > 0:
            self.blocked_frames += 1
        pl = FOLLOW_PLACES_ALL[self.place]
        want, target = self._eye(px, py, c, s, pl), self._target(px, py, c, s, pl)
        if self.eye is None:
            self.eye, self.tgt = want, target
        else:
            self.eye = [e + (w - e) * a for e, w in zip(self.eye, want)]
            self.tgt = [e + (w - e) * a for e, w in zip(self.tgt, target)]
            if getattr(self, "jump", False) or (blocked(self.eye, self.tgt) and not blocked(want, target)):
                self.eye, self.tgt = want, target             # a new placement / gliding would pass a floater: cut
                self.cuts += 1
        self.jump = False
        return list(self.eye), list(self.tgt)


def task_inputs(task: str, genie_root: str = GENIE_ROOT, assets_root: str = ASSETS_ROOT) -> dict:
    """background scene, task scene.usda, robot USD + base prim of a genie eval task"""
    gs = Path(genie_root) / GS_REL
    ev = json.loads((gs / "benchmark/config/eval_tasks" / f"{task}.json").read_text())
    cfg = json.loads((gs / "app/robot_cfg" / ev["robot"]["robot_cfg"]).read_text())
    bg = ev["scene"]["scene_usd"]
    bg = bg if bg.startswith("/") and Path(bg).exists() else str(Path(assets_root) / bg.lstrip("/"))
    return {"background": bg, "scene": str(gs / "benchmark/config/llm_task" / task / "0" / "scene.usda"),
            "robot": str(Path(assets_root) / cfg["robot"]["robot_usd"]), "robot_prim": cfg["robot"]["base_prim_path"]}


# ----------------------------------------------------------------------------- video
def title_bar(img, lines: List[str]):
    import cv2
    import numpy as np
    bar = np.full((44, img.shape[1], 3), 24, np.uint8)
    for i, (txt, col) in enumerate(lines):
        cv2.putText(bar, txt, (10 + i * 0, 17 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return np.vstack([bar, img])


class Encoder:
    def __init__(self, path: Path, w: int, h: int, fps: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = path.with_suffix(".part.mp4")
        self.path = path
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", VIDEO_PRESET, "-crf", str(VIDEO_CRF),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.tmp)]
        self.frames = None
        if os.environ.get("BMKGEN_VIDEO_ENCODER") == "frames":   # hosts without a working ffmpeg (devbox host mode):
            self.frames = path.with_suffix(".frames")             # JPEG frames; encode elsewhere (ffmpeg -i %06d.jpg)
            self.frames.mkdir(parents=True, exist_ok=True)
            self.n = 0
            return
        env = dict(os.environ)
        r = env.get("GENIESIM_ROOTFS")
        if r:   # devbox host mode: the image ffmpeg links pulseaudio / blas / lapack from subdirectories the host env
            #     LD_LIBRARY_PATH does not list (exit 127 -> BrokenPipe on the first frame, mm-dev4 12-03)
            sub = [f"{r}/usr/lib/x86_64-linux-gnu/{d}" for d in ("pulseaudio", "blas", "lapack", "atlas")]
            env["LD_LIBRARY_PATH"] = ":".join([env.get("LD_LIBRARY_PATH", "")] + sub).strip(":")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, env=env)

    def write(self, rgb):
        if self.frames is not None:
            from PIL import Image
            Image.fromarray(rgb).save(self.frames / f"{self.n:06d}.jpg", quality=90)
            self.n += 1
            return
        self.p.stdin.write(rgb.tobytes())

    def close(self):
        if self.frames is not None:
            (self.frames / "DONE").write_text(str(self.n))
            return
        else:
            self.p.stdin.close()
            if self.p.wait() != 0:
                raise RuntimeError(f"ffmpeg exit {self.p.returncode}")
        os.replace(self.tmp, self.path)


# ----------------------------------------------------------------------------- Isaac
def _replay_root_setup(stage, robot_path: str, root_path: str):
    """genie replay_viewer.prepare_replay_root: articulation root on the recorded base link, world anchors off"""
    sys.path.insert(0, str(Path(GENIE_ROOT) / "source/geniesim_benchmark/src"))
    try:
        from geniesim_benchmark.teleop.replay_viewer import prepare_replay_root
        return prepare_replay_root(stage, robot_path, root_path)
    except ImportError:
        from pxr import UsdPhysics
        for prim in stage.Traverse():
            if str(prim.GetPath()).startswith(robot_path) and prim.IsA(UsdPhysics.FixedJoint):
                j = UsdPhysics.FixedJoint(prim)
                if not j.GetBody0Rel().GetTargets() or not j.GetBody1Rel().GetTargets():
                    prim.SetActive(False)
        return {"articulation_view_path": robot_path, "fallback": True}


class Replay:
    def __init__(self, inputs: dict, meta: dict, first: dict, size, hook=None):
        import numpy as np
        import omni.physx
        import omni.replicator.core as rep
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
        from pxr import UsdGeom, UsdLux, UsdPhysics

        self.np, self.rep = np, rep
        self.physx = omni.physx.get_physx_interface()
        self.world = World(stage_units_in_meters=1, physics_dt=1 / 120, device="cpu")
        add_reference_to_stage(inputs["background"], "/World")
        if inputs.get("scene") and Path(inputs["scene"]).exists():   # hand-built kosmo tasks keep their objects in the background
            add_reference_to_stage(inputs["scene"], "/Workspace")
        add_reference_to_stage(inputs["robot"], inputs["robot_prim"])
        stage = self.stage = get_current_stage()
        rp = inputs["robot_prim"]
        self.robot_prim = rp
        self.root_setup = _replay_root_setup(stage, rp, f"{rp}/base_link")
        self.robot = self.world.scene.add(SingleArticulation(self.root_setup["articulation_view_path"], name="bmkgen_robot",
                                                             reset_xform_properties=False))
        self.objects, self.missing = {}, []
        for name, root in (meta.get("objects") or {}).items():
            if name not in first["objects"]:
                continue
            for path in (root + "/entity", root):
                prim = stage.GetPrimAtPath(path)
                if prim and prim.IsValid() and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    en = prim.GetAttribute("physics:rigidBodyEnabled")
                    if en and en.HasAuthoredValue() and not en.Get():
                        # static furniture with a disabled rigid body (the store work table): PhysX has no body for it, a
                        # SingleRigidPrim on it left the physics view None ('max_shapes', mm-dev4 12-03); shown as authored
                        break
                    self.objects[name] = self.world.scene.add(SingleRigidPrim(path, name=f"o_{name}", reset_xform_properties=False))
                    break
            else:
                self.missing.append(name)
        self.arts = {}
        for i, path in enumerate(first["arts"]):
            if stage.GetPrimAtPath(path).IsValid():
                try:
                    self.arts[path] = self.world.scene.add(SingleArticulation(path, name=f"a_{i}", reset_xform_properties=False))
                except Exception as ex:                          # an articulation genie set up differently: shown as authored
                    print(f"[render_replay] articulation {path}: {ex}", flush=True)
        self.fluid = FluidReplay.setup(stage, hook) if hook else None
        self.cloth = ClothReplay.setup(stage, hook) if hook else None
        try:
            self.occ = Occluders.from_stage(stage, "/World")
        except Exception as ex:  # noqa: BLE001 - the camera then keeps its fixed placement
            print(f"[render_replay] occluders: {type(ex).__name__}: {ex}", flush=True)
            self.occ = None
        try:
            self.splats = SplatField.from_stage(stage, first["base_pos"][:2])
        except Exception as ex:  # noqa: BLE001
            print(f"[render_replay] gaussian splats: {type(ex).__name__}: {ex}", flush=True)
            self.splats = None
        if not any(p.HasAPI(UsdLux.LightAPI) or p.IsA(UsdLux.DomeLight) for p in stage.Traverse()):
            UsdLux.DomeLight.Define(stage, "/bmkgen_light").CreateIntensityAttr(1000.0)
        UsdGeom.Camera.Define(stage, "/bmkgen_follow_cam").CreateFocalLengthAttr(14.0)
        self.world.reset()
        self.joint_names = list(self.robot.dof_names)
        self.t_phys = self.world.current_time
        w, h = size
        self.views = {"follow": "/bmkgen_follow_cam"}
        head = f"{rp}/{HEAD_CAM}"
        if stage.GetPrimAtPath(head).IsValid():
            self.views["head"] = head
        if self.fluid is not None and LIQUID_CAM:
            try:
                self.views["liquid"] = self.fluid.side_camera(stage, np.asarray(first["base_pos"], float))
            except Exception as ex:  # noqa: BLE001 - the two usual views still render
                print(f"[render_replay] liquid camera: {type(ex).__name__}: {ex}", flush=True)
        self.ann = {}
        for k, cam in self.views.items():
            prod = rep.create.render_product(cam, (w, h))
            a = rep.AnnotatorRegistry.get_annotator("rgb")
            a.attach([prod])
            self.ann[k] = a
        try:
            ign = [rp] + [root for root in (meta.get("objects") or {}).values()] + list(self.arts)
            self.physx_occ = PhysxOccluder(ign)
        except Exception as ex:  # noqa: BLE001
            print(f"[render_replay] physx occluder: {type(ex).__name__}: {ex}", flush=True)
            self.physx_occ = None
        self.follow = FollowCam([self.occ, self.splats, self.physx_occ])
        self.size = (w, h)
        self.rerenders = 0
        self.renders = 0
        self.frames_rendered = 0
        self.unsettled = 0

    def apply(self, fr: dict, dt: float) -> float:
        np = self.np
        self.robot.set_world_pose(np.asarray(fr["base_pos"]), np.asarray(fr["base_quat"]))
        q = np.asarray([fr["q"].get(n, 0.0) for n in self.joint_names])
        self.robot.set_joint_positions(q)
        self.robot.set_joint_velocities(np.zeros(len(q)))
        for n, o in self.objects.items():
            if n in fr["objects"]:
                p, qu = fr["objects"][n]
                o.set_world_pose(np.asarray(p), np.asarray(qu))
                o.set_linear_velocity(np.zeros(3))
                o.set_angular_velocity(np.zeros(3))
        if self.fluid is not None:
            self.fluid.apply(fr["t"])
        if self.cloth is not None:
            self.cloth.apply(fr["t"])
        for path, a in self.arts.items():
            if path in fr["arts"] and a.num_dof == len(fr["arts"][path]):
                a.set_joint_positions(np.asarray(fr["arts"][path]))
        self.world.physics_sim_view.update_articulations_kinematic()
        self.physx.update_transformations(False, True, True, False)
        eye, target = self.follow.update(fr["base_pos"][0], fr["base_pos"][1], fr["yaw"], dt)
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=np.asarray(eye), target=np.asarray(target), camera_prim_path="/bmkgen_follow_cam")
        return self.grip_error(fr)

    def grip_error(self, fr) -> float:
        from isaacsim.core.utils.xforms import get_world_pose
        err = 0.0
        for hand, pos in (fr.get("grip") or {}).items():
            if pos is None or hand not in GRIP_LINK:
                continue
            try:
                p, _ = get_world_pose(f"{self.robot_prim}/{GRIP_LINK[hand]}")
            except Exception:
                continue
            err = max(err, math.dist([float(x) for x in p], pos))
        return err

    def _blank(self, d) -> bool:
        """no image yet: empty buffer, or (almost) every pixel black"""
        if d is None or getattr(d, "size", 0) == 0:
            return True
        return bool((d[::8, ::8, :3].max(axis=-1) < 8).mean() > 0.95)

    def _small(self):
        np = self.np
        out = []
        for a in self.ann.values():
            d = a.get_data()
            if d is None or getattr(d, "size", 0) == 0:
                out.append(None)
            else:
                out.append(d[::4, ::4, :3].astype(np.float32).mean(axis=-1))
        return out

    def render(self, n=RENDERS_PER_FRAME) -> dict:
        for _ in range(n):
            self.world.render()
        self.frames_rendered += 1
        self.renders += n
        if n < WARMUP_RENDERS:                   # video frame: render until the image stops changing
            prev = self._small()
            for _ in range(SETTLE_MAX):
                self.world.render()
                self.renders += 1
                cur = self._small()
                if all(a is not None and b is not None and float(self.np.abs(a - b).mean()) < SETTLE_TOL
                       for a, b in zip(prev, cur)):
                    break
                prev = cur
            else:
                self.unsettled += 1
        out = {}
        for k, a in self.ann.items():
            d = a.get_data()
            for _ in range(BLANK_RETRIES if n < WARMUP_RENDERS else 0):
                if not self._blank(d):
                    break
                self.world.render()               # a view really looking at black keeps its frame after the retries
                self.rerenders += 1
                d = a.get_data()
            if d is None or getattr(d, "size", 0) == 0:
                d = self.np.zeros((self.size[1], self.size[0], 4), self.np.uint8)
            out[k] = self.np.ascontiguousarray(d[..., :3])
        if self.world.current_time != self.t_phys:
            raise RuntimeError("physics advanced during the state-only replay")
        return out


LIQUID_MIN_SIZE = (960, 720)            # per view, for episodes with a fluid recording

# genie's fluid template paints the particles with an opaque UsdPreviewSurface (OpaqueLiquid, opacity 1), which
# reads as wet gel rather than juice. The replay is only a picture, so it can light them like a liquid (12-13).
LIQUID_OPACITY = float(os.environ.get("BMK_FLUID_OPACITY", "0.32"))
LIQUID_ROUGHNESS = float(os.environ.get("BMK_FLUID_ROUGHNESS", "0.04"))
LIQUID_IOR = float(os.environ.get("BMK_FLUID_IOR", "1.33"))
LIQUID_R_SCALE = float(os.environ.get("BMK_FLUID_R_SCALE", "1.15"))
# "mesh": the recorded particles become one liquid surface per frame (density splat + marching cubes), lit as tinted
# glass; "spheres": the instancer's beads as before. Beads, even see-through ones, read as sand or paste (12-14).
LIQUID_MODE = os.environ.get("BMK_FLUID_MODE", "mesh")
LIQUID_VOXEL = float(os.environ.get("BMK_FLUID_VOXEL", "0.0015"))     # m
LIQUID_KERNEL = float(os.environ.get("BMK_FLUID_KERNEL", "2.4"))      # splat support, x the drawn sphere radius
LIQUID_LEVEL = float(os.environ.get("BMK_FLUID_LEVEL", "0.35"))       # iso level, 1 = one particle's peak
LIQUID_DEPTH = float(os.environ.get("BMK_FLUID_DEPTH", "0.06"))
LIQUID_RENDER = os.environ.get("BMK_FLUID_RENDER", "pt")        # pt: RealTimePathTracing for liquid episodes
LIQUID_CAM = os.environ.get("BMK_FLUID_CAM", "1") != "0"          # a third view beside the receiver
LIQUID_CAM_DIST = float(os.environ.get("BMK_FLUID_CAM_DIST", "0.38"))       # glass absorption depth, m: smaller = deeper tint


def _liquid_material(stage, proto) -> None:
    """the prototype's material, lit like a liquid: see-through, smooth, water's index of refraction"""
    from pxr import Sdf, UsdShade
    mat = UsdShade.MaterialBindingAPI(proto).ComputeBoundMaterial()[0]
    if not mat:
        return
    for sh in (UsdShade.Shader(c) for c in mat.GetPrim().GetChildren()):
        if not sh:
            continue
        for k, v in (("opacity", LIQUID_OPACITY), ("roughness", LIQUID_ROUGHNESS), ("ior", LIQUID_IOR)):
            inp = sh.GetInput(k)
            (inp or sh.CreateInput(k, Sdf.ValueTypeNames.Float)).Set(float(v))


def _liquid_color(stage, proto):
    """diffuse colour of the template's liquid material (tools/fluid_prep.py COLORS), for the surface's tint"""
    from pxr import UsdShade
    mat = UsdShade.MaterialBindingAPI(proto).ComputeBoundMaterial()[0]
    for c in (mat.GetPrim().GetChildren() if mat else []):
        sh = UsdShade.Shader(c)
        inp = sh.GetInput("diffuseColor") if sh else None
        if inp and inp.Get() is not None:
            return tuple(float(x) for x in inp.Get())
    return (0.55, 0.75, 0.95)


class LiquidSurface:
    """one mesh for the recorded liquid, made the way BEHAVIOR / RoboDojo get PhysX to make it (isosurface + smoothing +
    anisotropy), but offline from the recording: each particle is pulled towards its neighbours' mean (smoothing), gets
    an ellipsoidal kernel stretched along its neighbours' principal axis (Yu & Turk 2013 anisotropy, what PhysX
    anisotropy does), is splatted into a density grid on the GPU (warp), and the LIQUID_LEVEL isosurface is extracted
    with warp marching cubes. Same parent and local transform as the particle instancer. Material: an OmniSurface
    liquid preset (OmniSurfacePresets.mdl: ClearWater / OrangeJuice, or ClearWater with the liquid's tint), as
    BEHAVIOR's FluidSystem does; "glass" = OmniGlass (the first try, 12-14: read as a plastic strip)."""

    MAX_VOX = 8_000_000
    KR = 4.0           # largest / smallest kernel axis
    NEIGH = 2.0        # neighbour radius, x the kernel support
    LAMBDA = 0.9       # position smoothing weight

    def __init__(self, stage, pi, r_draw: float, color):
        from pxr import Gf, Sdf, UsdGeom, UsdShade
        import numpy as np
        self.np, self.stage = np, stage
        par = pi.GetPrim().GetParent().GetPath()
        self.mesh = UsdGeom.Mesh.Define(stage, par.AppendChild("bmkgen_liquid_surface"))
        M = UsdGeom.Xformable(pi).GetLocalTransformation()
        xf = UsdGeom.Xformable(self.mesh)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(Gf.Matrix4d(M))
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.CreateDoubleSidedAttr(False)
        self.mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        self.mesh.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
        self.h = r_draw * LIQUID_KERNEL
        self.color = tuple(float(c) for c in color)
        root = par.AppendChild("bmkgen_liquid_looks")
        self.mats = {}
        c = self.color
        # ClearWater for water; drinks = ClearWater with part of the light scattered back in the drink's colour
        # (OrangeJuice's own preset leans on subsurface scattering, which the real-time renderer draws black, 12-14)
        if c[2] > c[0]:
            preset, over = "ClearWater", {}
        else:
            cloudy = c[0] > 0.85 and 0.35 < c[1] < 0.75 and c[2] < 0.3      # orange juice
            wd = 0.55 if cloudy else 0.18
            tint = tuple(min(1.0, 0.1 + 1.0 * x) for x in c)
            preset, over = ("ClearWater", {"diffuse_reflection_weight": wd, "diffuse_reflection_color": c,
                                           "specular_transmission_weight": 1.0 - wd,
                                           "specular_transmission_color": tint,
                                           "specular_transmission_scattering_depth": 0.02,
                                           "specular_transmission_scattering_color": tuple(0.6 * x for x in c)})
            self.drink = "juice" if cloudy else "drink"
        self.preset = preset
        m = UsdShade.Material.Define(stage, root.AppendChild("omni"))
        sh = UsdShade.Shader.Define(stage, m.GetPath().AppendChild("Shader"))
        sh.SetSourceAsset(Sdf.AssetPath("OmniSurfacePresets.mdl"), "mdl")
        sh.SetSourceAssetSubIdentifier(f"OmniSurface_{preset}", "mdl")
        for k, v in over.items():
            if isinstance(v, tuple):
                sh.CreateInput(k, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*v))
            else:
                sh.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
        out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
        for o in (m.CreateSurfaceOutput("mdl"), m.CreateVolumeOutput("mdl"), m.CreateDisplacementOutput("mdl")):
            o.ConnectToSource(out)
        self.mats["omni"] = m
        g = UsdShade.Material.Define(stage, root.AppendChild("glass"))
        gs = UsdShade.Shader.Define(stage, g.GetPath().AppendChild("Shader"))
        gs.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
        gs.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
        gs.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*self.color))
        gs.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(LIQUID_IOR)
        gs.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(LIQUID_DEPTH)
        go = gs.CreateOutput("out", Sdf.ValueTypeNames.Token)
        for o in (g.CreateSurfaceOutput("mdl"), g.CreateVolumeOutput("mdl"), g.CreateDisplacementOutput("mdl")):
            o.ConnectToSource(go)
        self.mats["glass"] = g
        self.set_look("omni")
        self.aniso = True
        self.stats = {}
        self._kern = None

    def set_look(self, name: str) -> None:
        from pxr import UsdShade
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(self.mats[name],
                                                                    UsdShade.Tokens.strongerThanDescendants)

    def set_visible(self, on: bool) -> None:
        from pxr import UsdGeom
        img = UsdGeom.Imageable(self.mesh)
        img.MakeVisible() if on else img.MakeInvisible()

    def kernels(self, P):
        """smoothed centres and per-particle inverse kernel matrices (u = |G d|^2, support u < 1) + support radius"""
        np = self.np
        h = self.h
        n = len(P)
        G = np.tile(np.eye(3) / h, (n, 1, 1))
        ext = np.full(n, h)
        if not self.aniso or n < 4:
            return P, G, ext
        from scipy.spatial import cKDTree
        r = self.NEIGH * h
        tree = cKDTree(P)
        nb = tree.query_ball_point(P, r)
        C = P.copy()
        kr = self.KR
        for i, js in enumerate(nb):
            if len(js) < 4:
                continue
            X = P[js]
            d = np.linalg.norm(X - P[i], axis=1)
            w = np.clip(1.0 - (d / r) ** 3, 0.0, None)
            sw = w.sum()
            if sw <= 0:
                continue
            mu = (w[:, None] * X).sum(0) / sw
            C[i] = (1.0 - self.LAMBDA) * P[i] + self.LAMBDA * mu
            D = X - mu
            cov = (w[:, None, None] * D[:, :, None] * D[:, None, :]).sum(0) / sw
            ev, R = np.linalg.eigh(cov)                 # ascending
            ev = np.sqrt(np.clip(ev[::-1], 1e-12, None))
            R = R[:, ::-1]
            ev = np.maximum(ev, ev[0] / kr)
            a = ev / np.cbrt(ev.prod())                 # volume kept: axis scales with product 1
            G[i] = (R / (h * a)).T                      # rows: axis k / (h a_k)
            ext[i] = h * a.max()
        return C, G, ext

    def _splat_kernel(self):
        if self._kern is None:
            import warp as wp

            @wp.kernel
            def splat(P: wp.array(dtype=wp.vec3), G: wp.array(dtype=wp.mat33), E: wp.array(dtype=float),
                      lo: wp.vec3, vox: float, nx: int, ny: int, nz: int, F: wp.array3d(dtype=float)):
                i = wp.tid()
                p = P[i]
                e = E[i]
                x0 = wp.max(0, int(wp.floor((p[0] - e - lo[0]) / vox)))
                x1 = wp.min(nx - 1, int(wp.ceil((p[0] + e - lo[0]) / vox)))
                y0 = wp.max(0, int(wp.floor((p[1] - e - lo[1]) / vox)))
                y1 = wp.min(ny - 1, int(wp.ceil((p[1] + e - lo[1]) / vox)))
                z0 = wp.max(0, int(wp.floor((p[2] - e - lo[2]) / vox)))
                z1 = wp.min(nz - 1, int(wp.ceil((p[2] + e - lo[2]) / vox)))
                g = G[i]
                for ix in range(x0, x1 + 1):
                    for iy in range(y0, y1 + 1):
                        for iz in range(z0, z1 + 1):
                            q = wp.vec3(lo[0] + float(ix) * vox, lo[1] + float(iy) * vox, lo[2] + float(iz) * vox) - p
                            v = g * q
                            u = wp.dot(v, v)
                            if u < 1.0:
                                t = 1.0 - u
                                wp.atomic_add(F, ix, iy, iz, t * t * t)
            self._kern = splat
        return self._kern

    def field(self, P):
        """density grid over the particles' box on the GPU: (warp field, numpy field, lower corner, voxel)"""
        np = self.np
        import warp as wp
        C, G, ext = self.kernels(P)
        pad = float(ext.max()) + 2 * LIQUID_VOXEL
        lo = C.min(0) - pad
        hi = C.max(0) + pad
        vox = LIQUID_VOXEL
        while np.prod(np.ceil((hi - lo) / vox) + 1) > self.MAX_VOX:
            vox *= 1.25
        n = (np.ceil((hi - lo) / vox) + 1).astype(int)
        dev = self.dev
        F = wp.zeros(tuple(int(x) for x in n), dtype=float, device=dev)
        wp.launch(self._splat_kernel(), dim=len(C), device=dev,
                  inputs=[wp.array(C.astype(np.float32), dtype=wp.vec3, device=dev),
                          wp.array(G.astype(np.float32), dtype=wp.mat33, device=dev),
                          wp.array(ext.astype(np.float32), dtype=float, device=dev),
                          wp.vec3(*[float(x) for x in lo]), float(vox), int(n[0]), int(n[1]), int(n[2]), F])
        Fn = F.numpy()
        try:
            from scipy.ndimage import gaussian_filter
            Fn = gaussian_filter(Fn, 0.6)
            F = wp.array(Fn, dtype=float, device=dev)
        except Exception:  # noqa: BLE001 - unsmoothed still works
            pass
        return F, Fn, lo, vox

    @property
    def dev(self):
        g = os.environ.get("BMKGEN_GPU", "")
        return "cuda:" + (g if g.isdigit() else "0")

    def update(self, P) -> None:
        np = self.np
        from pxr import Vt
        P = np.asarray(P, np.float64)
        P = P[np.isfinite(P).all(1)]
        if len(P) == 0:
            self.mesh.GetPointsAttr().Set(Vt.Vec3fArray())
            self.mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray())
            self.mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray())
            return
        F, Fn, lo, vox = self.field(P)
        import warp as wp
        up = lo + (np.array(Fn.shape) - 1) * vox
        V, I = wp.MarchingCubes.extract_surface_marching_cubes(
            F, float(LIQUID_LEVEL), wp.vec3(*[float(x) for x in lo]), wp.vec3(*[float(x) for x in up]))
        V, I = V.numpy().astype(np.float32), I.numpy().astype(np.int32)
        if len(I) == 0:
            V = np.zeros((0, 3), np.float32)
        gx, gy, gz = np.gradient(Fn)
        f = (V - lo) / vox
        i0 = np.clip(np.floor(f).astype(int), 0, np.array(Fn.shape) - 2)
        t = np.clip(f - i0, 0.0, 1.0)
        N = np.zeros_like(V)
        for dx in (0, 1):                               # trilinear gradient: smooth shading, no voxel facets
            for dy in (0, 1):
                for dz in (0, 1):
                    w = ((t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) *
                         (t[:, 2] if dz else 1 - t[:, 2]))
                    ix = (i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz)
                    N -= w[:, None] * np.stack([gx[ix], gy[ix], gz[ix]], 1)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        tri = I.reshape(-1, 3)
        if len(tri):
            fn = np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]])
            if (fn * N[tri].mean(1)).sum() < 0:
                tri = tri[:, ::-1]
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(V)))
        self.mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(N.astype(np.float32))))
        self.mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(tri)))
        self.mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(tri.ravel())))
        if len(V):
            self.mesh.GetExtentAttr().Set(Vt.Vec3fArray([tuple(map(float, V.min(0))), tuple(map(float, V.max(0)))]))
        self.stats = {"grid": list(map(int, Fn.shape)), "voxel_mm": round(vox * 1000, 2), "verts": int(len(V)),
                      "tris": int(len(tri)), "preset": self.preset, "aniso": self.aniso}


def liquid_render_settings(mode: str) -> None:
    """RTX Real-Time 2.0 (path traced), as BEHAVIOR sets it for its fluids; "rt" = the RaytracedLighting default"""
    import carb
    st = carb.settings.get_settings()
    if mode == "pt":
        st.set_bool("/rtx/rtx/modes/rt/enabled", True)
        st.set_bool("/rtx/rtx/modes/rt2/enabled", True)
        st.set("/rtx/rendermode", "RealTimePathTracing")
        st.set_bool("/rtx/reflections/enabled", True)
        st.set_bool("/rtx/indirectDiffuse/enabled", True)
        st.set_bool("/rtx/raytracing/fractionalCutoutOpacity", True)
    else:
        st.set("/rtx/rendermode", "RaytracedLighting")
    st.set_int("/rtx/translucency/maxRefractionBounces", 12)


class FluidReplay:
    """recorded liquid (bmkgen/fluid.py FluidRecorder) drawn by the particle instancer: isosurface off (it is only
    rebuilt by physics steps, which a state-only replay does not take), prototype radius scaled up by the sampling,
    its material made translucent, positions interpolated between the two records around each frame's time.

    The recording is 5 Hz and a video frame is 0.1 s of sim time (fps 20 at speed 2), so holding the nearest
    record froze the liquid every other frame - which is what made the pour look syrupy (12-13)."""

    def __init__(self, stage, head, times, pos):
        from pxr import Sdf, UsdGeom, Vt
        self.times, self.pos, self.k = times, pos, -1
        self.pi = UsdGeom.PointInstancer(stage.GetPrimAtPath(head["particles"]))
        n = int(head["n"])
        self.pi.GetProtoIndicesAttr().Set(Vt.IntArray([0] * n))
        self.pi.GetVelocitiesAttr().Set(Vt.Vec3fArray([(0.0, 0.0, 0.0)] * n))
        r = 0.001 * (max(1, int(head["count"])) / max(1, n)) ** (1.0 / 3.0) * LIQUID_R_SCALE
        protos = [stage.GetPrimAtPath(t) for t in self.pi.GetPrototypesRel().GetTargets()]
        color = _liquid_color(stage, protos[0]) if protos and protos[0] else (0.55, 0.75, 0.95)
        for t in self.pi.GetPrototypesRel().GetTargets():
            sp = stage.GetPrimAtPath(t)
            if sp and sp.IsA(UsdGeom.Sphere):
                UsdGeom.Sphere(sp).GetRadiusAttr().Set(r)
            if sp:
                _liquid_material(stage, sp)
        rel = self.pi.GetPrim().GetRelationship("physxParticle:particleSystem")
        for t in (rel.GetTargets() if rel else []):
            ps = stage.GetPrimAtPath(t)
            if ps:
                ps.CreateAttribute("physxParticleIsosurface:isosurfaceEnabled", Sdf.ValueTypeNames.Bool).Set(False)
        self.info = {"records": int(len(times)), "particles": n, "of": int(head["count"]), "radius_m": round(r, 4),
                     "t": [round(float(times[0]), 2), round(float(times[-1]), 2)]}
        self.surf = None
        if LIQUID_MODE == "mesh":
            try:
                self.surf = LiquidSurface(stage, self.pi, r, color)
                UsdGeom.Imageable(self.pi).MakeInvisible()
            except Exception as ex:  # noqa: BLE001 - the beads stay
                print(f"[render_replay] liquid surface unavailable, beads kept: {type(ex).__name__}: {ex}", flush=True)
                self.surf = None
        self.info["mode"] = "mesh" if self.surf else "spheres"
        self.info["color"] = [round(c, 3) for c in color]

    def side_camera(self, stage, base_pos) -> str:
        """a fixed camera beside where the liquid ends up (median of the last record = inside the receiver), square to
        the robot's line to it, a little above the rim: the follow and head views look at the pour from behind the
        source container and the arm, and never show the stream (12-14)"""
        import numpy as np
        from pxr import Gf, UsdGeom
        M = np.array(UsdGeom.Xformable(self.pi).ComputeLocalToWorldTransform(0.0), float)   # row vectors
        land = np.median(np.asarray(self.pos[-1], float), axis=0)
        aim = (np.append(land, 1.0) @ M)[:3] + np.array([0.0, 0.0, 0.05])
        d = aim[:2] - np.asarray(base_pos, float)[:2]
        d /= max(1e-6, float(np.linalg.norm(d)))
        side = np.array([-d[1], d[0], 0.0])
        eye = aim + side * LIQUID_CAM_DIST + np.array([0.0, 0.0, 0.17])
        z = eye - aim
        z /= np.linalg.norm(z)
        x = np.cross([0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        T = np.eye(4)
        T[0, :3], T[1, :3], T[2, :3], T[3, :3] = x, y, z, eye
        cam = UsdGeom.Camera.Define(stage, "/bmkgen_liquid_cam")
        cam.CreateFocalLengthAttr(24.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        xf = UsdGeom.Xformable(cam)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(Gf.Matrix4d(*[float(v) for v in T.ravel()]))
        self.info["camera"] = {"eye": [round(float(v), 3) for v in eye], "aim": [round(float(v), 3) for v in aim]}
        return "/bmkgen_liquid_cam"

    @classmethod
    def setup(cls, stage, hook):
        from . import fluid
        try:
            r = fluid.read_recording(hook)
            if r is None:
                return None
            head, times, pos = r
            if not stage.GetPrimAtPath(head["particles"]).IsValid():
                print(f"[render_replay] fluid recording: no prim {head['particles']}", flush=True)
                return None
            return cls(stage, head, times, pos)
        except Exception as ex:  # noqa: BLE001 - the video still renders, without the liquid
            print(f"[render_replay] fluid recording unusable: {type(ex).__name__}: {ex}", flush=True)
            return None

    def apply(self, t: float) -> None:
        import numpy as np
        from pxr import Vt
        k = int(np.clip(np.searchsorted(self.times, t + 1e-6) - 1, 0, len(self.times) - 2))
        t0, t1 = float(self.times[k]), float(self.times[k + 1])
        # a particle keeps its slot in every record, so the two records around t can simply be mixed
        w = 0.0 if t1 <= t0 else float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))
        key = (k, round(w, 3))
        if key != self.k:
            P = self.pos[k] if w <= 0.0 else self.pos[k] * (1.0 - w) + self.pos[k + 1] * w
            self.pi.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(P, np.float32)))
            if self.surf is not None and self.surf.mesh.GetPrim().GetAttribute("visibility").Get() != "invisible":
                self.surf.update(P)
            self.k = key


class ClothReplay:
    """recorded towel (bmkgen/cloth.py ClothRecorder) put back on its mesh: the deformable body schemas come off (the
    state-only replay takes no physics step, and the solver would own the points), each authored point follows its
    nearest node of the first record, points = the record nearest to each frame's time in the mesh's local frame"""

    def __init__(self, stage, head, times, pos):
        import numpy as np
        from pxr import Usd, UsdGeom
        prim = stage.GetPrimAtPath(head["prim"])
        for sch in list(prim.GetAppliedSchemas()):
            if "Deformable" in sch:
                prim.RemoveAppliedSchema(sch)
        self.mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(self.mesh.GetPointsAttr().Get(), float)
        M = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)
        W = pts @ M[:3, :3] + M[3, :3]
        P0 = pos[0].astype(float)
        if len(P0) == len(W) and float(np.abs(W - P0).max()) < 0.03:
            self.idx = np.arange(len(W))
        else:
            self.idx = np.empty(len(W), int)
            for i in range(0, len(W), 512):
                d = ((W[i:i + 512, None, :] - P0[None, :, :]) ** 2).sum(-1)
                self.idx[i:i + 512] = d.argmin(1)
        err = float(np.sqrt(((W - P0[self.idx]) ** 2).sum(-1)).max())
        Mi = np.linalg.inv(M)
        self.R, self.o = Mi[:3, :3], Mi[3, :3]
        self.times, self.pos, self.k = times, pos, -1
        self.info = {"records": int(len(times)), "nodes": int(head["n"]), "points": int(len(W)),
                     "map_err_m": round(err, 4), "t": [round(float(times[0]), 2), round(float(times[-1]), 2)]}

    @classmethod
    def setup(cls, stage, hook):
        from . import fluid
        try:
            r = fluid.read_recording(hook, "cloth_nodes")
            if r is None:
                return None
            head, times, pos = r
            if not head.get("prim") or not stage.GetPrimAtPath(head["prim"]).IsValid():
                print(f"[render_replay] cloth recording: no prim {head.get('prim')}", flush=True)
                return None
            return cls(stage, head, times, pos)
        except Exception as ex:  # noqa: BLE001 - the video still renders, with the towel as authored
            print(f"[render_replay] cloth recording unusable: {type(ex).__name__}: {ex}", flush=True)
            return None

    def apply(self, t: float) -> None:
        import numpy as np
        from pxr import Vt
        k = int(np.clip(np.searchsorted(self.times, t + 1e-6) - 1, 0, len(self.times) - 1))
        if k != self.k:
            L = self.pos[k][self.idx].astype(float) @ self.R + self.o
            self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(L, np.float32)))
            self.k = k


def render_episode(ep: dict, speed: float, fps: int, size) -> dict:
    """one episode in this process (starts Kit)"""
    import numpy as np
    hook, out = Path(ep["hook"]), Path(ep["out"])
    meta = json.loads((hook / "meta.json").read_text())
    result = json.loads((hook / "result.json").read_text()) if (hook / "result.json").exists() else {}
    res = result.get("result") or {}
    task = ep.get("task") or meta["task"]
    period = speed / fps
    t0 = time.time()
    if (hook / "fluid_particles.json").exists() and size[0] < LIQUID_MIN_SIZE[0]:
        size = LIQUID_MIN_SIZE           # liquid tasks: at 480 x 360 the glass / stream are a few pixels
    frames = read_frames(hook, period, episode_end(result))
    inputs = ep.get("inputs") or task_inputs(task)       # hand-built genie tasks: give background / scene / robot directly
    rec = {"hook": str(hook), "out": str(out), "task": task, "frames": len(frames), "speed": speed, "fps": fps,
           "sim_s": round(frames[-1]["t"] - frames[0]["t"], 2), "success": res.get("success"),
           "end_reason": res.get("end_reason"), "inputs": inputs, "read_s": round(time.time() - t0, 1)}
    from isaacsim import SimulationApp
    app_cfg = {"headless": True, "renderer": "RaytracedLighting", "width": size[0], "height": size[1]}
    if os.environ.get("BMKGEN_GPU", "").isdigit():      # one GPU of a shared multi-GPU host, like physics_tests
        g = int(os.environ["BMKGEN_GPU"])
        app_cfg.update(active_gpu=g, physics_gpu=g, multi_gpu=False)
    app = SimulationApp(app_cfg)
    enc = None
    try:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("omni.replicator.core")
        import carb
        carb.settings.get_settings().set_int("/rtx/post/aa/op", int(ep.get("aa", VIDEO_AA)))
        if LIQUID_MODE == "mesh" and (Path(ep["hook"]) / "fluid_particles.json").exists():
            liquid_render_settings(LIQUID_RENDER)
        app.update()
        rp = Replay(inputs, meta, frames[0], size, hook=hook)
        rec.update(views=list(rp.views), missing_objects=rp.missing, articulations=list(rp.arts), root_setup=rp.root_setup,
                   fluid=rp.fluid.info if rp.fluid is not None else None,
                   cloth=rp.cloth.info if rp.cloth is not None else None,
                   occluders=len(rp.occ) if rp.occ is not None else None,
                   splats=len(rp.splats) if rp.splats is not None else None)
        rp.apply(frames[0], period)
        rp.render(WARMUP_RENDERS)
        nv = len(rp.views)
        enc = Encoder(out, size[0] * nv, size[1] + 44, fps)
        verdict = {True: ("SUCCESS", (90, 220, 90)), False: (f"FAIL ({res.get('end_reason') or '?'})", (90, 90, 240))}
        vtxt, vcol = verdict.get(res.get("success"), ("no verdict", (200, 200, 200)))
        title = ep.get("title") or task
        errs, prev_t = [], frames[0]["t"]
        for fr in frames:
            errs.append(rp.apply(fr, fr["t"] - prev_t))
            prev_t = fr["t"]
            imgs = rp.render()
            img = np.hstack([imgs[k] for k in rp.views])
            grip = " ".join(f"{h[0].upper()}:{'closed' if c else 'open'}" for h, c in sorted(fr["closed"].items()))
            enc.write(title_bar(img, [(title[:150], (235, 235, 235)),
                                      (f"t={fr['t']:6.1f}s  x{speed:g}  {grip}   result: {vtxt}   views: {' | '.join(rp.views)}",
                                       vcol)]))
        enc.close()
        enc = None
        rec.update(renders_per_frame=round((rp.renders - WARMUP_RENDERS) / max(1, rp.frames_rendered - 1), 2),
                   unsettled_frames=rp.unsettled, blank_rerenders=rp.rerenders)
        rec.update(physx_occ_errors=rp.physx_occ.errors if rp.physx_occ is not None else None)
        rec.update(cam_switches=rp.follow.switches, cam_blocked_frames=rp.follow.blocked_frames, cam_cuts=rp.follow.cuts)
        rec.update(ok=True, grip_err_max_m=round(max(errs), 4), grip_err_mean_m=round(sum(errs) / len(errs), 4),
                   wall_s=round(time.time() - t0, 1), video_s=round(len(frames) / fps, 1))
    except BaseException as ex:
        rec.update(ok=False, error=f"{type(ex).__name__}: {ex}", wall_s=round(time.time() - t0, 1))
        raise
    finally:
        if enc is not None:
            try:
                enc.p.kill()
            except Exception:
                pass
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(rec, indent=1))
        app.close()
    return rec


def run_job(job_path: str) -> int:
    job = {**DEFAULTS, **json.loads(Path(job_path).read_text())}
    n_ok = 0
    for i, ep in enumerate(job["episodes"]):
        out = Path(ep["out"])
        if out.exists() and not job.get("force"):
            print(f"[render_replay] {i + 1}/{len(job['episodes'])} exists: {out}", flush=True)
            n_ok += 1
            continue
        epf = out.with_suffix(".episode.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        epf.write_text(json.dumps({**ep, "speed": job["speed"], "fps": job["fps"], "size": job["size"]}))
        t0 = time.time()
        rc = subprocess.call([sys.executable, "-m", "bmkgen.render_replay", "--one", str(epf)],
                             timeout=job.get("episode_timeout_s", 3600))
        print(f"[render_replay] {i + 1}/{len(job['episodes'])} rc={rc} {time.time() - t0:.0f}s {out}", flush=True)
        n_ok += int(rc == 0 and out.exists())
        epf.unlink(missing_ok=True)
    print(f"[render_replay] done: {n_ok}/{len(job['episodes'])} videos", flush=True)
    return 0 if n_ok == len(job["episodes"]) else 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["run"]:          # `run <project> --job <job.json>`: the form tools/sim_host_run.sh parses (project sync)
        argv = argv[2:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("job", nargs="?")
    ap.add_argument("--job", dest="job_opt")
    ap.add_argument("--one", help="episode json: render it in this process")
    a, extra = ap.parse_known_args(argv)        # tools/sim_host_run.sh appends pipeline flags (--llm ...): ignored
    a.job = a.job_opt or a.job
    if a.one:
        ep = json.loads(Path(a.one).read_text())
        render_episode(ep, float(ep.get("speed", DEFAULTS["speed"])), int(ep.get("fps", DEFAULTS["fps"])),
                       ep.get("size", DEFAULTS["size"]))
        return 0
    if not a.job:
        ap.error("job.json or --one")
    return run_job(a.job)


if __name__ == "__main__":
    sys.exit(main())
