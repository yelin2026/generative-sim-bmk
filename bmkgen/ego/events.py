"""Grasp / release segments per object.

Source: the tracks' held_by (non-zero = held). Short gaps are merged (EGO_HOLD_GAP_FRAMES), very short holds dropped
(EGO_MIN_HOLD_FRAMES). Each segment is checked against the hands: the median distance from the object to the nearest
wrist while held must be below EGO_HOLD_WRIST_MAX_M, otherwise the segment is flagged (wrong track or wrong hand
data). Which hand held it is taken from the wrist distances, and the held_by code is reported next to it so the code
mapping can be learnt from data instead of assumed (12-05 example: code 3 = both hands - right fingers on the
handle 2.5-3.3 cm, left fingers 4 cm from the cup body).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

from .. import rules
from .reader import EgoEpisode


@dataclass
class HoldSegment:
    obj: str
    grasp: int                 # first held frame
    release: int               # last held frame
    held_by_code: int          # most frequent held_by value in the segment
    hand: str                  # 'left' / 'right' / 'both' / '?' from the finger keypoints (wrists as fallback)
    wrist_dist_m: Dict[str, Optional[float]]   # median distance object origin -> wrist while held
    finger_dist_m: Dict[str, Optional[float]]  # median distance object origin -> nearest hand keypoint
    handle_finger_dist_m: Dict[str, Optional[float]]   # median distance handle -> nearest hand keypoint
    handle_hand: Optional[str]                 # hand on the handle (objects with a handle)
    pose_before: Optional[List[List[float]]]   # T_world_object before the grasp (4x4)
    pose_after: Optional[List[List[float]]]    # T_world_object after the release (4x4)
    frame_before: Optional[int]
    frame_after: Optional[int]
    travel_m: Optional[float]                  # |p_after - p_before|
    ok: bool
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _runs(mask: np.ndarray) -> List[List[int]]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[cuts + 1]]
    ends = np.r_[idx[cuts], idx[-1]]
    return [[int(a), int(b)] for a, b in zip(starts, ends)]


def _merge(runs: List[List[int]], gap: int) -> List[List[int]]:
    out: List[List[int]] = []
    for a, b in runs:
        if out and a - out[-1][1] - 1 <= gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def _finite(T: np.ndarray) -> np.ndarray:
    return np.isfinite(T[:, 0, 3])


def segments(ep: EgoEpisode, handles: Optional[Dict[str, Optional[List[float]]]] = None) -> List[HoldSegment]:
    """handles: object id -> handle point in the object frame (scene.handle_point), for handle_hand"""
    out: List[HoldSegment] = []
    for oid, o in ep.objects.items():
        fin = _finite(o.T_world)
        runs = _merge(_runs(o.held_by > 0), rules.EGO_HOLD_GAP_FRAMES)
        runs = [r for r in runs if r[1] - r[0] + 1 >= rules.EGO_MIN_HOLD_FRAMES]
        for k, (a, b) in enumerate(runs):
            codes = o.held_by[a:b + 1]
            code = int(np.bincount(codes[codes > 0]).argmax()) if (codes > 0).any() else 0
            p = o.T_world[a:b + 1, :3, 3]
            wd: Dict[str, Optional[float]] = {}
            for side in ("left", "right"):
                w = ep.wrist[side][a:b + 1, :3, 3]
                d = np.linalg.norm(p - w, axis=1)
                d = d[np.isfinite(d)]
                wd[side] = round(float(np.median(d)), 4) if len(d) >= 3 else None
            # contact: nearest of the 21 hand keypoints to the object origin / to its handle (wrists alone cannot
            # tell the hands apart: 12-05 both wrists ~0.15 m from the cup, fingers 2.5 cm vs 4 cm)
            kd: Dict[str, Optional[float]] = {}
            hd: Dict[str, Optional[float]] = {}
            hp = None
            if handles and handles.get(oid) is not None:
                Ts = o.T_world[a:b + 1]
                hp = np.einsum("nij,j->ni", Ts[:, :3, :3], np.asarray(handles[oid])) + Ts[:, :3, 3]
            for side in ("left", "right"):
                kp = ep.hand_kp[side][a:b + 1]
                with np.errstate(invalid="ignore"):
                    d = np.nanmin(np.linalg.norm(kp - p[:, None, :], axis=2), axis=1) if np.isfinite(kp).any() else []
                d = np.asarray(d)[np.isfinite(d)] if len(d) else np.zeros(0)
                kd[side] = round(float(np.median(d)), 4) if len(d) >= 3 else None
                if hp is not None and np.isfinite(kp).any():
                    with np.errstate(invalid="ignore"):
                        dh = np.nanmin(np.linalg.norm(kp - hp[:, None, :], axis=2), axis=1)
                    dh = dh[np.isfinite(dh)]
                    hd[side] = round(float(np.median(dh)), 4) if len(dh) >= 3 else None
            near = sorted(s for s, v in kd.items() if v is not None and v <= rules.EGO_HOLD_KP_MAX_M)
            if not near:   # no keypoints: fall back to the wrists
                near = sorted(s for s, v in wd.items() if v is not None and v <= rules.EGO_HOLD_WRIST_MAX_M)
            hand = "both" if len(near) == 2 else (near[0] if near else "?")
            hv = {s: v for s, v in hd.items() if v is not None}
            handle_hand = min(hv, key=hv.get) if hv and min(hv.values()) <= rules.EGO_HOLD_KP_MAX_M else None
            # pose before: last known pose before the grasp; if none (track starts while already near the hand),
            # the first known pose at or after the grasp
            before = np.flatnonzero(fin[:a])
            fb = int(before[-1]) if len(before) else (int(np.flatnonzero(fin)[0]) if fin.any() else None)
            nxt = runs[k + 1][0] if k + 1 < len(runs) else len(fin)
            after = np.flatnonzero(fin[b + 1:nxt]) + b + 1
            fa = int(after[-1]) if len(after) else None        # resting pose = last known before the next grasp
            Tb = o.T_world[fb] if fb is not None else None
            Ta = o.T_world[fa] if fa is not None else None
            travel = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])) if Tb is not None and Ta is not None else None
            notes = []
            if hand == "?":
                notes.append("no hand keypoint within %.2f m while held" % rules.EGO_HOLD_KP_MAX_M)
            if fa is None:
                notes.append("no pose after release")
            out.append(HoldSegment(
                obj=oid, grasp=a, release=b, held_by_code=code, hand=hand, wrist_dist_m=wd,
                finger_dist_m=kd, handle_finger_dist_m=hd, handle_hand=handle_hand,
                pose_before=Tb.round(5).tolist() if Tb is not None else None,
                pose_after=Ta.round(5).tolist() if Ta is not None else None,
                frame_before=fb, frame_after=fa, travel_m=round(travel, 4) if travel is not None else None,
                ok=hand != "?" and fa is not None and fb is not None, note="; ".join(notes)))
    out.sort(key=lambda s: s.grasp)
    return out
