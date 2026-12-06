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


# ---------------------------------------------------------------- scene synthesis (bmkgen/ego/synth.py)
def _plane(rng, cx, cy, sx, sy, z, n):
    return np.column_stack([rng.uniform(cx - sx / 2, cx + sx / 2, n), rng.uniform(cy - sy / 2, cy + sy / 2, n), np.full(n, z)])


def test_synth_support_clutter_goals():
    from bmkgen.ego import synth
    rng = np.random.default_rng(0)
    floor = -1.6
    top = _plane(rng, 0.0, 0.0, 1.6, 0.6, -0.5, 20000)                       # counter top 1.1 m above the floor
    top = top[~((np.abs(top[:, 0] - 0.3) < 0.1))]                           # a 20 cm unseen strip (scan gap)
    box = np.column_stack([rng.uniform(-0.6, -0.4, 3000), rng.uniform(0.1, 0.25, 3000), rng.uniform(-0.48, -0.2, 3000)])
    P = np.vstack([top, box])
    sup = synth.fit_support(P, (0.0, 0.0), -0.5)
    assert sup is not None
    assert abs(sup["size_xy"][0] - 1.6) < 0.08 and abs(sup["size_xy"][1] - 0.6) < 0.08   # the gap is bridged
    assert abs(sup["yaw_deg"]) < 2.0
    sup.pop("_plane_mask")
    cl = synth.clutter(P, sup, exclude_xy=[], name="t")
    assert len(cl) == 1
    c = cl[0]
    assert abs(c["center"][0] + 0.5) < 0.05 and abs(c["size"][2] - 0.27) < 0.03
    b = synth.Box("support_end", [0.0, 0.0, 0.55], [1.6, 0.6, 1.1], 0.0, [1, 1, 1], "support")
    cb = synth.Box(c["name"], c["center"], c["size"], c["yaw_deg"], [0, 0, 0], "clutter")
    g = synth.pick_goals(b, [cb], {"a": [-0.5, 0.17], "b": [-0.45, 0.1]}, radius=0.05)
    from shapely.geometry import Point, Polygon
    for k in ("a", "b"):
        assert not Polygon(cb.corners_xy()).buffer(0.05).contains(Point(*g[k]))      # not on the clutter box
        assert Polygon(b.corners_xy()).contains(Point(*g[k]))
    from bmkgen import rules
    assert np.linalg.norm(np.subtract(g["a"], g["b"])) >= 0.1 + rules.OBJECT_GAP_M          # kept apart (s5 gap rule)


def test_surface_at():
    from types import SimpleNamespace as N
    from bmkgen import cap_tasks
    sq = lambda x, y: [[x - 0.5, y - 0.3], [x + 0.5, y - 0.3], [x + 0.5, y + 0.3], [x - 0.5, y + 0.3]]  # noqa: E731
    surfs = [N(name="A", top_z=1.13, polygon=sq(0, 0.6), kind="counter"), N(name="B", top_z=0.87, polygon=sq(0, -1.5), kind="counter")]
    assert cap_tasks.surface_at([0.1, 0.5, 1.13], surfs) == "A"
    assert cap_tasks.surface_at([0.0, -1.5, 0.87], surfs) == "B"
    with pytest.raises(ValueError):
        cap_tasks.surface_at([0.0, -1.5, 1.13], surfs)                    # right place, wrong height
    src, dst = cap_tasks.pick_surfaces({"template": "place_on", "src": {"at": [0, 0.6, 1.13]}, "dst": {"at": [0, -1.5, 0.87]}},
                                       surfs, {})
    assert (src, dst) == ("A", "B")


def test_grasp_on_kept_hull():
    """a grasp across a kept provided collider (cup handle hull, no cavity box there) counts as held; s1 12-06"""
    import numpy as np
    from bmkgen.schema import Grasp
    from bmkgen.stages import s1_annotate as s1
    wall = np.diag([0.015, 0.08, 0.08, 1.0]); wall[3, :3] = [0.035, 0, 0]          # a cavity wall box
    bar = np.array([[x, y, z] for x in (0.053, 0.062) for y in (-0.0085, 0.0085) for z in (0.0, 0.03)])  # handle bar
    g = Grasp(pos=(0.0575, 0.0, 0.015), approach=(0, 0, -1), closing=(0, 1, 0), width_m=0.017, kind="top", score=0.8,
              source="code")
    assert not s1.grasp_on_colliders(g, [wall])
    assert s1.grasp_on_colliders(g, [wall], [bar])
    assert s1._inside_hulls([bar])(np.array([0.0575, 0.0, 0.015]))


def test_handle_grasp_clears_body():
    """a top grasp centred on a handle bar 4 mm from the body moves out until the 23 mm pads clear the body box, goes
    straight down with the jaw across the bar; a horizontal handle pinch is dropped (12-06 ego cup s1b)"""
    import numpy as np
    from bmkgen import rules
    from bmkgen.schema import Grasp
    from bmkgen.stages import s1_annotate as s1
    body = np.diag([0.092, 0.092, 0.07, 1.0]); body[3, :3] = [0.0, 0.0, 0.0]               # body box, x up to 0.046
    bar = np.array([[x, y, z] for x in (0.050, 0.062) for y in (-0.0085, 0.0085) for z in (-0.01, 0.025)])
    P = np.asarray(s1.boxes_mesh([body]).sample(4000, seed=0))
    ins = s1._inside_hulls([bar])
    g = Grasp(pos=(0.054, 0.0, 0.005), approach=(0.0, 0.09, -1.0), closing=(-0.07, 0.99, 0.09), width_m=0.017,
              kind="top", score=0.8, source="code")
    m = s1.clear_of_body(g, P, [bar], ins, 0.0896)
    assert m is not None
    assert m.approach == (0.0, 0.0, -1.0) and abs(m.closing[1]) > 0.99
    assert m.pos[0] - rules.G2_PAD_HALF_WIDTH_M >= 0.046 + rules.HANDLE_PAD_CLEAR_M - 0.002
    assert m.pos[0] <= 0.062
    assert s1.clear_of_body(Grasp(pos=(0.054, 0.0, 0.005), approach=(-1.0, 0.0, 0.0), closing=(0.0, 1.0, 0.0),
                                  width_m=0.017, kind="pinch", score=0.8, source="code"), P, [bar], ins, 0.0896) is None


def test_max_branch_dq_skips_far_branches(monkeypatch):
    """plan.max_branch_dq (ego layouts): grasp branches that start far from the current posture are not tried"""
    import numpy as np
    import pytest
    from bmkgen import primitives as PR

    class FakeArm:
        sl = slice(0, 7)

        def branches(self, g, Rc, pts, q0):
            far = np.zeros(14)
            far[0] = 3.5                      # the shoulder swing of the 12-06 cup plans
            return [[far]]

        def posture_cost(self, path):
            return 0.0

    monkeypatch.setattr(PR, "_grasp_candidates", lambda gstep, stance: [(np.zeros(3), None, np.zeros(3))])
    block = [{"op": "grasp", "obj": "Cup"}]
    monkeypatch.setattr(PR, "BRANCH_DQ_MAX", 2.8)
    with pytest.raises(PR.PlanError, match="max_branch_dq"):
        PR._plan_block(FakeArm(), block, (0.0, 0.0, 0.0), np.zeros(14), np.zeros(14), log=lambda m: None)
