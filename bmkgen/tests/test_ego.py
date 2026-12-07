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


def test_contract_extra_parts_and_hooks(tmp_path):
    """project contract_extra: hang_hole on the asset's instances, hook rods as extra judge instances"""
    import yaml
    from bmkgen import genie_task as G
    ex = {"parts": {"cup": {"hang_hole": {"derive": "local_box", "lo": [0, 0, 0], "hi": [1, 1, 1]}}},
          "instances": [{"category": "hook", "id": "Hook1", "prim": "/World/Scene/rod_1",
                         "parts": {"rod": {"derive": "world_box", "lo": [0, 0, 1], "hi": [0.1, 0.1, 1.1]}}}]}
    G.write_contract(tmp_path / "c.yaml", [{"name": "Cup1", "asset_id": "cup"}], {}, ex)
    d = yaml.safe_load((tmp_path / "c.yaml").read_text())
    cup = d["categories"]["object"]["instances"][0]
    assert cup["parts"]["hang_hole"]["derive"] == "local_box"
    assert d["categories"]["hook"]["instances"][0]["parts"]["rod"]["derive"] == "world_box"
    G.write_contract(tmp_path / "d.yaml", [{"name": "Cup1", "asset_id": "cup"}], {})       # old call: unchanged
    assert "parts" not in yaml.safe_load((tmp_path / "d.yaml").read_text())["categories"]["object"]["instances"][0]


def test_add_rack_rods_aisle_and_clutter_cut():
    """hang rack: rods point to the aisle, lowered, spread; end clutter in front of the plate is cut back"""
    import numpy as np
    from bmkgen import rules
    from bmkgen.ego import build, synth
    sc = synth.EgoScene(floor_z_slam=-1.0)
    sc.supports = {"start": {"polygon": [[-1, 1], [1, 1], [1, 2], [-1, 2]], "top_z": 0.9},
                   "end": {"polygon": [[-1, -2], [1, -2], [1, -1], [-1, -1]], "top_z": 0.87}}
    sc.boxes.append(synth.Box(name="end_clutter_1", center=[0.0, -1.7, 1.2], size=[2.0, 0.4, 0.7], yaw_deg=0.0,
                              color=[1, 1, 1], kind="clutter"))
    hooks = [{"obj": f"c{i}", "point": [x, -1.6, 0.13], "loop_axis": [0.0, -1.0, 0.0]} for i, x in enumerate((0.0, 0.07))]
    out = build.add_rack(sc, {"end_fixture": {"hooks": hooks}})
    assert [h["id"] for h in out] == ["Hook1", "Hook2"]
    assert out[0]["dir"][1] > 0.99                                     # towards the start support (aisle)
    assert abs(out[0]["point"][2] - rules.EGO_HOOK_Z_M) < 1e-6          # 1.13 m recorded -> lowered
    assert abs(abs(out[1]["point"][0] - out[0]["point"][0]) - rules.EGO_HOOK_MIN_GAP_M) < 1e-3
    cl = next(b for b in sc.boxes if b.name == "end_clutter_1")
    plate = next(b for b in sc.boxes if b.name == "rack_plate")
    assert cl.center[1] + cl.size[1] / 2 <= plate.center[1] - 0.01 - rules.EGO_RACK_CLUTTER_CLEAR_M + 1e-6
    assert sum(b.kind == "rod" for b in sc.boxes) == 2


def test_hang_op_aligns_loop_axis_with_rod(monkeypatch):
    """primitives hang: the hand turns so the object y axis lies along the rod; the hole point ends on the rod point"""
    import math
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    from bmkgen import primitives as PR

    class FakeArm:
        sl = slice(7, 14)

        def chain(self, q, pts, Rc, R0=None):
            self.last = (pts, Rc)
            return [np.zeros(14) for _ in pts]

    arm = FakeArm()
    gstep = {"obj": "Cup", "xyz": [1.0, 0.0, 1.0], "yaw": 0.0, "size": [0.1, 0.1, 0.06], "bottom_offset": 0.02}
    hole = [0.0425, 0.0, 0.01]
    g = np.array([1.0 + 0.062, 0.0, 1.0 + 0.015])                  # base at the origin, yaw 0: base frame = world
    s = {"op": "hang", "point": [0.5, 1.0, 1.05], "dir": [1.0, 0.0], "hole": hole, "slide": 0.06, "above": 0.04}
    monkeypatch.setattr(PR, "_approach_route", lambda *a, **k: [np.zeros(14)])
    monkeypatch.setattr(PR, "_hover_alt", lambda *a, **k: None)
    monkeypatch.setattr(PR, "nominal_center", lambda gs, st: np.zeros(3))
    out, _, _ = PR._try_block(arm, [{"op": "grasp"}, s], [0.0, 0.0, 0.0], np.zeros(14), g, R.identity(), g,
                              [np.zeros(14)], gstep, log=lambda m: None)
    pts, Rp = arm.last
    hand_f = np.asarray(pts[-1])
    a = Rp.as_euler("xyz")[2]                                     # hand turn
    assert abs(abs(math.cos(a)) - 0.0) < 1e-6                     # object y (0,1) turned onto the rod x axis: +-90 deg
    obj_f = hand_f - R.from_euler("z", a).apply(g - np.array(gstep["xyz"]))
    hole_w = obj_f + R.from_euler("z", a).apply(hole)
    assert np.allclose(hole_w, s["point"], atol=1e-9)
    assert [x["name"] for x in out if x.get("kind") == "jt"][-2:] == ["hang_above", "hang_in"]


def test_fix_render_linear_once(tmp_path):
    """fix_render: displayColor sRGB -> linear once (layer marker), lights set to the EGO_* values, nothing else"""
    import numpy as np
    from pxr import Usd
    from bmkgen import rules
    from bmkgen.ego import synth
    S = synth.EgoScene(floor_z_slam=0.0, boxes=[synth.Box("floor", [0, 0, -0.025], [2, 2, 0.05], 0.0, [0.5, 0.5, 0.5], "floor")])
    S.scan = np.array([[0, 0, 1, 0.8, 0.2, 0.0]], np.float32)
    p = tmp_path / "background.usda"
    synth.write_usd(S, str(p))
    st = Usd.Stage.Open(str(p))
    c = st.GetPrimAtPath("/World/Scene/floor").GetAttribute("primvars:displayColor").Get()[0]
    assert abs(c[0] - 0.214) < 0.002                                          # 0.5 sRGB -> 0.214 linear
    assert st.GetRootLayer().customLayerData[synth.COLOR_SPACE_KEY] == "linear"
    assert synth.fix_render(str(p))["already_linear"]                         # new files are not converted twice
    st = Usd.Stage.Open(str(p))
    assert abs(st.GetPrimAtPath("/World/Scene/floor").GetAttribute("primvars:displayColor").Get()[0][0] - 0.214) < 0.002
    assert st.GetPrimAtPath("/World/Light/sun").GetAttribute("inputs:intensity").Get() == rules.EGO_SUN_LIGHT


def test_scan_points_on_boxes_dropped(tmp_path, monkeypatch):
    """backdrop points on a scene box (counter / floor surface) are dropped when written and by fix_render (old files)"""
    import numpy as np
    from pxr import Usd, UsdGeom, Vt
    from bmkgen import rules
    from bmkgen.ego import synth
    monkeypatch.setattr(rules, "EGO_SCAN_BACKDROP", True)
    S = synth.EgoScene(floor_z_slam=0.0, boxes=[synth.Box("floor", [0, 0, -0.025], [2, 2, 0.05], 0.0, [0.5, 0.5, 0.5], "floor"),
                                               synth.Box("support_end", [0.5, 0.0, 0.45], [0.6, 0.4, 0.9], 30.0, [0.8] * 3, "support")])
    pts = [[0, 0, 1.5, 1, 1, 1], [-0.5, 0.5, 0.01, 1, 1, 1], [0.5, 0.0, 0.91, 1, 1, 1], [0.5, 0.0, 1.2, 1, 1, 1]]
    S.scan = np.array(pts, np.float32)
    p = tmp_path / "background.usda"
    synth.write_usd(S, str(p))
    st = Usd.Stage.Open(str(p))
    assert len(UsdGeom.Points(st.GetPrimAtPath("/World/Scan")).GetPointsAttr().Get()) == 2   # floor / counter top points out
    # a background written before 12-07: all points, no markers -> fix_render drops them
    sc = st.GetPrimAtPath("/World/Scan")
    UsdGeom.Points(sc).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(S.scan[:, :3].copy()))
    UsdGeom.PrimvarsAPI(sc).GetPrimvar("displayColor").Set(Vt.Vec3fArray.FromNumpy(S.scan[:, 3:].copy()))
    st.GetRootLayer().customLayerData = {}
    st.GetRootLayer().Save()
    r = synth.fix_render(str(p))
    assert r["scan_pruned"] == 2 and not r["already_linear"]
    assert synth.fix_render(str(p))["scan_pruned"] == 0
    st = Usd.Stage.Open(str(p))
    sc = st.GetPrimAtPath("/World/Scan")
    P = np.asarray(UsdGeom.Points(sc).GetPointsAttr().Get())
    assert np.allclose(sorted(P[:, 2]), [1.2, 1.5])
    assert len(UsdGeom.PrimvarsAPI(sc).GetPrimvar("displayColor").Get()) == 2


def test_scan_backdrop_off_by_default(tmp_path):
    """12-07: no backdrop points in new backgrounds; fix_render switches an old one off (prim kept, inactive)"""
    import numpy as np
    from pxr import Usd, UsdGeom, Vt
    from bmkgen import rules
    from bmkgen.ego import synth
    assert rules.EGO_SCAN_BACKDROP is False
    S = synth.EgoScene(floor_z_slam=0.0, boxes=[synth.Box("floor", [0, 0, -0.025], [2, 2, 0.05], 0.0, [0.5] * 3, "floor")])
    S.scan = np.array([[0, 0, 1.5, 1, 1, 1]], np.float32)
    p = tmp_path / "background.usda"
    synth.write_usd(S, str(p))
    st = Usd.Stage.Open(str(p))
    assert not st.GetPrimAtPath("/World/Scan")
    sc = UsdGeom.Points.Define(st, "/World/Scan")                 # an old background with the backdrop
    sc.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(S.scan[:, :3].copy()))
    st.GetRootLayer().Save()
    assert synth.fix_render(str(p))["scan_shown"] is False
    st = Usd.Stage.Open(str(p))
    assert st.GetPrimAtPath("/World/Scan") and not st.GetPrimAtPath("/World/Scan").IsActive()
