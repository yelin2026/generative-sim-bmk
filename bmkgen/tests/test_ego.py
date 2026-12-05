"""bmkgen/ego: hold segments and scene facts on a synthetic episode; the real example episode when present."""
from __future__ import annotations

import os

import numpy as np
import pytest

from bmkgen.ego import events, reader, scene

EXAMPLE = "/data/yelin/ego_data/ego_example"


def _pose(p, tilt_deg=0.0):
    T = np.eye(4)
    a = np.radians(tilt_deg)
    T[:3, :3] = [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
    T[:3, 3] = p
    return T


def _episode(tmp_path):
    """one cup: rests at (0, 0.5, -0.5) on a table, carried (frames 20-59, with a 3-frame dropout), hung tilted 80 deg
    at (0, -1.5, -0.6); the right hand's fingers stay 2 cm from it while held, the left hand is far away"""
    import trimesh
    mesh = tmp_path / "cup.obj"
    body = trimesh.creation.cylinder(radius=0.04, height=0.08)
    body.apply_translation([0, 0, 0.04])
    handle = trimesh.creation.box(extents=[0.03, 0.01, 0.04])
    handle.apply_translation([0.055, 0, 0.04])
    trimesh.util.concatenate([body, handle]).export(mesh)
    n = 100
    T = np.full((n, 4, 4), np.nan)
    held = np.zeros(n, np.uint8)
    for i in range(n):
        if i < 20:
            T[i] = _pose([0, 0.5, -0.5])
        elif i < 60:
            T[i] = _pose([0, 0.5 - 2.0 * (i - 20) / 40, -0.45])
            held[i] = 0 if 40 <= i < 43 else 3
        else:
            T[i] = _pose([0, -1.5, -0.6], tilt_deg=80)
    kp = {s: np.full((n, 21, 3), np.nan) for s in ("left", "right")}
    wrist = {s: np.full((n, 4, 4), np.nan) for s in ("left", "right")}
    for i in range(n):
        kp["right"][i] = T[i, :3, 3] + [0.02, 0, 0]
        kp["left"][i] = T[i, :3, 3] + [-0.5, 0, 0]
        for s in ("left", "right"):
            wrist[s][i] = np.eye(4)
            wrist[s][i, :3, 3] = kp[s][i, 0]
    body = np.full((n, 55, 3), np.nan)
    body[:, reader.SMPLX_FEET, 2] = -1.6 + 0.03
    obj = reader.EgoObject(id="cup", name_zh="杯", mesh=str(mesh), usd=None, mass_kg=0.2, extent_m=None, T_world=T,
                           held_by=held, evidence=np.full(n, "x"), confidence=np.ones(n, np.float32))
    Th = np.tile(np.eye(4), (n, 1, 1))
    return reader.EgoEpisode(episode_id="syn", root=str(tmp_path), t_ns=np.arange(n, dtype=np.int64) * 33_333_333,
                             T_world_head=Th, T_head_cam=np.eye(4), wrist=wrist, hand_kp=kp, body=body,
                             map_points=np.zeros((0, 3)), objects={"cup": obj})


def test_segments_merge_gap_and_hand(tmp_path):
    ep = _episode(tmp_path)
    h = scene.handle_point(scene.mesh_vertices(ep.objects["cup"].mesh))
    assert h is not None and h["point"][0] > 0.05
    segs = events.segments(ep, {"cup": h["point"]})
    assert len(segs) == 1                       # the 3-frame dropout is merged
    s = segs[0]
    assert (s.grasp, s.release) == (20, 59)
    assert s.hand == "right" and s.held_by_code == 3
    assert s.frame_before == 19 and s.frame_after == 99
    assert abs(s.travel_m - np.linalg.norm([0, 2.0, 0.1])) < 1e-4


def test_scene_floor_support_hook(tmp_path):
    ep = _episode(tmp_path)
    segs = events.segments(ep)
    f = scene.analyse(ep, segs)
    assert abs(f["floor"]["z"] - (-1.6)) < 1e-6
    assert abs(f["start_support"]["top_z"] - (-0.5)) < 0.01
    assert f["objects"]["cup"]["end"]["state"] == "hung"
    assert f["end_fixture"]["kind"] == "hooks" and len(f["end_fixture"]["hooks"]) == 1


def test_no_handle_on_plain_cylinder():
    import trimesh
    V = np.asarray(trimesh.creation.cylinder(radius=0.04, height=0.1, sections=64).vertices)
    assert scene.handle_point(V) is None


@pytest.mark.skipif(not os.path.isdir(EXAMPLE), reason="example ego episode not on this machine")
def test_example_episode():
    pytest.importorskip("mcap")
    ep = reader.load(EXAMPLE)
    assert ep.n == 1227 and np.isfinite(ep.T_world_head[:, 0, 3]).all()
    segs = events.segments(ep)
    assert [s.obj for s in segs] == ["small_white_cup_1", "small_white_cup_2", "small_white_cup_3"]
    assert all(1.9 < s.travel_m < 2.4 for s in segs)
    f = scene.analyse(ep, segs)
    assert 1.0 < f["start_support"]["height_above_floor_m"] < 1.25
    assert f["end_fixture"] and len(f["end_fixture"]["hooks"]) == 3
