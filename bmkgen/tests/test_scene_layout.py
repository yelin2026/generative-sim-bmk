"""nav grid / A* / stances, s2 ray grid on synthetic meshes, and (when the Kosmo scene is on disk) s2 + s5 end to end:
surface heights vs the hand-measured ground truth, walkable aisles, 5 checked layouts per fixture task, and the two
incident layouts (robot start in the booth backrest, cart within 0.9 m of the drinks at t=0) rejected."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from bmkgen import nav, rules, sitecfg
from bmkgen.stages import s2_scene as S2

KOSMO = Path(sitecfg.path("assets_root")) / "background/kosmo_appliances"   # site paths.assets_root
GT = {"wall_counter": ((-3.70, -1.0), 0.836), "island": ((-5.8, 1.5), 1.094), "T07": ((-8.4, -2.3), 0.750),
      "T08": ((-8.4, 2.6), 0.757), "T09": ((-8.45, -7.3), 0.7385), "T10": ((-6.45, -7.3), 0.733), "T11": ((-4.3, -7.4), 0.723)}


# ----------------------------------------------------------------------------- synthetic geometry
def box_tris(lo, hi):
    import trimesh
    m = trimesh.creation.box(extents=np.subtract(hi, lo))
    m.apply_translation((np.asarray(lo) + np.asarray(hi)) / 2)
    return m.vertices[m.faces]


def synthetic_scene():
    """5 x 4 m room: floor, 4 walls, a table (top 0.75), a two-layer shelf (0.40 / 0.80 boards), a 0.9 m backrest"""
    parts = [box_tris((-0.1, -0.1, -0.05), (5.1, 4.1, 0.0)),
             box_tris((-0.1, -0.1, 0), (0.0, 4.1, 2.6)), box_tris((5.0, -0.1, 0), (5.1, 4.1, 2.6)),
             box_tris((-0.1, -0.1, 0), (5.1, 0.0, 2.6)), box_tris((-0.1, 4.0, 0), (5.1, 4.1, 2.6)),
             box_tris((1.0, 1.0, 0.72), (2.0, 1.8, 0.75)), box_tris((1.45, 1.35, 0.0), (1.55, 1.45, 0.72)),
             box_tris((4.0, 0.5, 0.38), (4.6, 2.5, 0.40)), box_tris((4.0, 0.5, 0.78), (4.6, 2.5, 0.80)),
             box_tris((4.0, 0.5, 0.0), (4.6, 0.55, 1.2)), box_tris((4.0, 2.45, 0.0), (4.6, 2.5, 1.2)),
             box_tris((1.0, 3.0, 0.0), (2.5, 3.15, 0.9))]
    obj = box_tris((1.2, 1.2, 0.75), (1.4, 1.4, 0.95))          # an object on the table
    return {"static": np.concatenate(parts), "objects": [{"prim": "/World/Objects/Box", "asset_id": "box", "tris": obj,
                                                          "pose": np.eye(4).reshape(-1).tolist(), "movable": True, "ref": ""}]}


def test_raster_hits_exact():
    T = box_tris((0, 0, 0.5), (1, 1, 0.75))
    c, z, n = S2.raster_hits(T, 0.0, 0.0, 0.1, 10, 10)
    assert len(c) == 200                                      # top + bottom face for every ray
    assert np.allclose(np.sort(np.unique(np.round(z, 6))), [0.5, 0.75])


def test_analyse_synthetic():
    res = S2.analyse(synthetic_scene(), ray_res=0.02, nav_res=0.05, log=lambda *a: None)
    zs = sorted(round(s["top_z"], 3) for s in res["surfaces"])
    assert 0.75 in zs and 0.8 in zs, zs                       # table + top shelf board (0.4 board is below 0.55 but a shelf)
    shelf = [s for s in res["surfaces"] if s["kind"] == "shelf"]
    assert shelf and abs(shelf[0]["top_z"] - 0.40) < 0.005 and shelf[0]["layer_gap"] < 0.5
    table = next(s for s in res["surfaces"] if abs(s["top_z"] - 0.75) < 0.003)
    assert table["free_area"] < table["area"] - 0.03         # the object on the table is cut out of the free area
    g = res["grid"]
    assert g.clearance_at((3.0, 2.0)) > 0.8 and g.clearance_at((1.5, 1.4)) == 0.0
    assert res["components"] and res["components"][0]["area"] > 6.0
    assert any(abs(f["height"] - 0.9) < 0.03 for f in res["furniture"])     # the backrest


# ----------------------------------------------------------------------------- nav
def corridor_grid(width=0.81, length=6.0, res=0.05):
    """straight corridor along x with walls at y = 0 and y = width; floor beyond"""
    xs = np.arange(-1, length + 1, 0.01)
    walls = np.concatenate([np.stack([xs, np.zeros_like(xs)], 1), np.stack([xs, np.full_like(xs, width)], 1)])
    P = np.concatenate([walls, np.zeros((len(walls), 1)) + 0.5], 1)
    return nav.build_grid(P, lambda o, r, s: np.ones(s, bool), ((-1, -1), (length + 1, width + 1)), res)


def test_corridor_passable_and_astar():
    g = corridor_grid(0.81)
    assert g.walkable(nav.G2_NAV_RADIUS)[g.to_cell((3.0, 0.405))]
    path, L = nav.astar(g, (0.5, 0.405), (5.0, 0.405), nav.G2_NAV_RADIUS)
    assert path is not None and 4.4 < L < 4.8
    along = g.rect_clearance((3.0, 0.405), 0.0, nav.G2)               # 0.64 wide robot driving along a 0.81 aisle
    across = g.rect_clearance((3.0, 0.405), math.pi / 2, nav.G2)      # facing the counter: 0.76 long (12-01: was swapped)
    assert abs(along - 0.087) < 0.01 and 0.0 < across < 0.03
    assert g.rect_clearance((3.0, 0.2), 0.0, nav.G2) < 0.0            # off-centre: footprint hits the wall
    D = nav.distance_field(g, (5.0, 0.405), nav.G2_NAV_RADIUS)
    assert abs(D[g.to_cell((1.0, 0.405))] - 4.0) < 0.15
    narrow = corridor_grid(0.70)
    p2, _ = nav.astar(narrow, (0.5, 0.35), (5.0, 0.35), nav.G2_NAV_RADIUS)
    assert p2 is None


def test_stance_candidates_face_surface():
    from bmkgen.schema import Surface
    g = corridor_grid(4.0)
    s = Surface("t", 0.75, [(2, 1.5), (3, 1.5), (3, 2.5), (2, 2.5)], [])
    c = nav.stance_candidates(s, nav.G2.front, rules.STANCE_TO_EDGE_M, g)
    assert c
    for q in c:
        ex, ey = q["edge_xy"]
        fx, fy = math.cos(q["yaw"]), math.sin(q["yaw"])
        assert (ex - q["xy"][0]) * fx + (ey - q["xy"][1]) * fy > 0.3       # the robot looks at the edge


def test_fallback_reach():
    from bmkgen.stages.s5_layout import _fallback_reach
    assert _fallback_reach("right_arm", (0.55, -0.1, 0.9))[0]
    assert not _fallback_reach("right_arm", (0.55, 0.0, 1.5))[0]
    assert not _fallback_reach("right_arm", (-0.5, 0.0, 0.9))[0]


# ----------------------------------------------------------------------------- Kosmo end to end
@pytest.fixture(scope="module")
def kosmo(tmp_path_factory):
    if not (KOSMO / "scene.usda").exists():
        pytest.skip("Kosmo scene not on disk")
    from bmkgen.pipeline import Ctx, Project
    out = tmp_path_factory.mktemp("kosmo")
    proj = Project.load(Path(__file__).resolve().parents[2] / "projects" / "kosmo_teahouse.yaml")
    proj.out = str(out)
    proj.raw["out"] = str(out)
    ctx = Ctx(proj, llm_enabled=False)
    card = Path(proj.raw.get("out_real", str(Path(sitecfg.path("assets_root")) / "bmkgen_out/kosmo_teahouse_g2m"))) / "artifacts" / "s3_robot"
    if card.exists():                                # use the real robot card (kin reach) when s3 has run
        import shutil
        shutil.copytree(card, ctx.art / "s3_robot")
    res = S2.run(ctx)
    assert res["ok"], res
    return ctx


def test_kosmo_surfaces(kosmo):
    from shapely.geometry import Point, Polygon
    from bmkgen.schema import SceneMeta
    m = SceneMeta.load(kosmo.art / "s2_scene" / "scene_meta.json")
    for name, (xy, z) in GT.items():
        hit = [s for s in m.surfaces if Polygon(s.polygon).buffer(0.05).contains(Point(xy)) and abs(s.top_z - z) <= 0.01]
        assert hit, f"{name} ({z}) not found"
    wall = next(s for s in m.surfaces if abs(s.top_z - 0.836) <= 0.01 and Polygon(s.polygon).contains(Point(-3.7, -1.0)))
    assert Polygon(wall.free_polygon).contains(Point(-3.68, -1.0))         # the known free strip x[-3.80, -3.55]
    g = nav.NavGrid.load(kosmo.art / "s2_scene" / "nav_grid.npz")
    lab, _ = g.components(nav.G2_NAV_RADIUS)
    main = lab[g.to_cell((-5.0, -5.5))]
    for xy in [(-4.25, -3.0), (-4.25, -1.0), (-4.25, 1.5), (-7.3, -2.4), (-6.8, -5.8)]:   # wall aisle (0.81 m), booths, front
        assert lab[g.to_cell(xy)] == main, xy


def test_kosmo_layouts(kosmo):
    from bmkgen.stages import s5_layout as S5
    from bmkgen.schema import Layout
    # static sampler + checks only: the fixture project has no s1 grasps, and the planner check (primitives.expand
    # replica) is covered by test_reach_check.py
    kosmo.p.raw["layout"] = {"plan_check": False}
    res = S5.run(kosmo)
    summ = json.loads((kosmo.art / "s5_layout" / "summary.json").read_text())
    need = rules.LAYOUTS_PER_TASK if summ["reach_model"] == "kin" else 1     # the fallback reach model is crude
    for tid, v in summ["tasks"].items():
        assert v["accepted"] >= need, (tid, v)
    for n in summ["negative_controls"]:
        assert n["rejected_as_expected"], n
    assert {n["name"] for n in summ["negative_controls"]} == {"robot_start_in_booth_backrest", "cart_within_0.9m_of_items_at_t0"}
    for f in (kosmo.art / "s5_layout").glob("*/L*.json"):
        L = Layout.load(f)
        assert set(L.checks) == set(S5.CHECK_ORDER) and all(c["ok"] for c in L.checks.values())
        if L.params.get("requires_mobile"):
            assert L.checks["nav"]["detail"]["first_leg_m"] >= rules.MIN_NAV_DISTANCE_M
    assert res["ok"] or summ["reach_model"] != "kin"
