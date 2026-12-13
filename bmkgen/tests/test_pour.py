"""pour template (particle fluid): fluid geometry / measurement, the bmkgen predicates, s4 enumeration + card, the
genie app flags, the oracle pour geometry. Tests on the real genie assets / bmk repo skip when those are missing."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from bmkgen import bmk_ext, fluid, genie_task, primitives, sitecfg
from bmkgen.pipeline import Ctx, Project
from bmkgen.schema import AssetMeta, Grasp, Layout, Placement, SceneMeta, Surface
from bmkgen.stages import s4_tasks

ASSETS = sitecfg.path("assets_root")
GENIE = sitecfg.path("genie_sim")
BMK = os.environ.get("BMKGEN_BMK_ROOT") or sitecfg.path("bmk_repo")
JUG = f"{ASSETS}/objects/benchmark/measuring_jug/benchmark_measuring_jug_001/Aligned.usda"
CYL = f"{ASSETS}/objects/benchmark/graduated_cylinder/benchmark_graduated_cylinder_001/Aligned.usda"
TPL = (f"{GENIE}/source/geniesim_benchmark/src/geniesim_benchmark/benchmark/config/llm_task/"
       "pour_50ml_into_graduated_cylinder_g2_omnipicker/0/scene.usda")
real = pytest.mark.skipif(not all(Path(p).exists() for p in (JUG, CYL, TPL)), reason="genie pour assets not on this host")

GEO = {"particles": "/Workspace/Fluid/liquid/entity/Particles", "count": 100, "src": "jug", "dst": "cyl",
       "src_env": {"c": [0.0, 0.0], "r": 0.06, "z0": 0.0, "z1": 0.13},
       "dst_cav": {"c": [0.0, 0.0], "r": 0.02, "z0": 0.01, "z1": 0.21}}


# ---------------------------------------------------------------- measurement / predicates
def test_measure_fractions_follow_object_frames():
    q90 = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))            # yaw 90 deg
    jug, cyl = np.array([1.0, 0.0, 0.8]), np.array([0.0, 2.0, 0.8])
    P = np.vstack([np.tile(jug + [0.01, 0.0, 0.02], (50, 1)),                  # in the jug
                   np.tile(cyl + [0.0, 0.01, 0.1], (30, 1)),                   # in the cylinder
                   np.tile(cyl + [0.05, 0.0, 0.0], (20, 1))])                  # on the table beside it
    m = fluid.measure(P, GEO, {"jug": (jug, q90), "cyl": (cyl, (1, 0, 0, 0))})
    assert {k: m[k] for k in ("fluid.in_dst", "fluid.in_src", "fluid.spilled", "fluid.total")} == \
        {"fluid.in_dst": 0.3, "fluid.in_src": 0.5, "fluid.spilled": 0.2, "fluid.total": 1.0}
    assert m["fluid.spill_at_dst"] == 0.2 and m["fluid.spill_low"] == 0.2 and m["fluid.spill_at_src"] == 0.0   # diagnostics
    # a tipped cylinder (90 deg about x): its cavity axis is horizontal, the same points are no longer inside
    qx = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0)
    m2 = fluid.measure(P, GEO, {"jug": (jug, q90), "cyl": (cyl, qx)})
    assert m2["fluid.in_dst"] == 0.0 and m2["fluid.spilled"] == 0.5


class _Ctx:
    def __init__(self, cov):
        self.now = type("S", (), {"coverage": cov})()

    def resolve(self, x):
        return x


def test_ext_predicates_missing_signal_is_false():
    c = _Ctx({"fluid.in_dst": 0.5, "fluid.spilled": 0.02})
    assert bmk_ext.fluid_ge(c, "in_dst", 0.4) and not bmk_ext.fluid_ge(c, "in_dst", 0.6)
    assert bmk_ext.fluid_le(c, "spilled", 0.1)
    e = _Ctx({})
    assert not bmk_ext.fluid_ge(e, "in_dst", 0.0) and not bmk_ext.fluid_le(e, "spilled", 1.0)   # never a silent pass
    assert math.isnan(bmk_ext.fluid_frac(e, "in_dst"))


# ---------------------------------------------------------------- s4
def _sq(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def _ctx(tmp: Path) -> Ctx:
    p = Project(name="t", out=str(tmp / "out"), scene={}, assets=[], robot={},
                tasks={"templates": ["pour", "pick_place"], "max_tasks": 4, "require_mobile_share": 0.0, "irm_prefilter": False,
                       "pour": {"template": "/x/scene.usda", "sources": ["jug"], "receivers": ["cyl"], "min_in": 0.5}},
                llm={"enabled": False})
    ctx = Ctx(p, llm_enabled=False)
    side = Grasp((-0.055, 0.0, 0.045), (0, -1, 0), (1, 0, 0), 0.015, kind="pinch")
    AssetMeta("jug", "x", "y", category="cup", size_m=(0.15, 0.1, 0.09), mass_kg=0.12, grasps=[side],
              container_inner={"lo": [-0.04, -0.04, 0.0], "hi": [0.04, 0.04, 0.09]}).save(ctx.path("s1_annotate", "jug.json"))
    AssetMeta("cyl", "x", "y", category="graduated_cylinder", size_m=(0.12, 0.12, 0.2), mass_kg=0.42).save(ctx.path("s1_annotate", "cyl.json"))
    SceneMeta("lab", "scene.usda", surfaces=[Surface("bench", 0.8, _sq(0, 0, 1.2, 0.7), _sq(0.05, 0.05, 1.1, 0.6))]).save(
        ctx.path("s2_scene", "scene_meta.json"))
    return ctx


def test_s4_pour_task_and_card(tmp_path):
    ctx = _ctx(tmp_path)
    res = s4_tasks.run(ctx)
    assert res["ok"], res
    specs = [s for s in s4_tasks.load_tasks(ctx) if s.template == "pour"]
    assert len(specs) == 1
    sp = specs[0]
    assert sp.bindings["obj"] == "jug" and sp.bindings["container"] == "cyl" and not sp.requires_mobile
    assert sp.bindings["fluid"]["min_in"] == 0.5 and sp.bindings["fluid"]["template"] == "/x/scene.usda"
    assert "fluid" in sp.bindings["geo_keys"] and "pour(obj, container)" in sp.skills
    import yaml
    card = yaml.safe_load(Path(sp.card_yaml).read_text())
    txt = json.dumps(card)
    assert '"fluid_ge": {"key": "in_dst", "min": 0.5}' in txt and '"fluid_le": {"key": "spilled", "max": 0.1}' in txt
    assert {"never_grasped", "nothing_poured", "too_little", "spilled", "not_put_back"} <= set(card["failure_tags"])
    assert [s["id"] for s in card["steps"]] == ["grasp", "lifted", "pouring", "poured", "put_back"]


def test_s4_pour_needs_config(tmp_path):
    ctx = _ctx(tmp_path)
    ctx.p.tasks.pop("pour")
    assert not [c for c in s4_tasks.enumerate_candidates(*s4_tasks._load_inputs(ctx), ["pour"], ctx.p.tasks) if c["template"] == "pour"]


@pytest.mark.skipif(not Path(BMK or "/nonexistent", "bmk").exists(), reason="maxinsights bmk repo not on this host")
def test_pour_card_validates_with_bmk(tmp_path):
    """the card's expressions only use predicates the bmk spec (+ bmkgen's) knows"""
    ctx = _ctx(tmp_path)
    s4_tasks.run(ctx)
    sp = next(s for s in s4_tasks.load_tasks(ctx) if s.template == "pour")
    sys.path.insert(0, BMK)
    bmk_ext.register()
    import yaml
    from bmk.predicates import check_expr
    spec = yaml.safe_load(Path(sp.card_yaml).read_text())
    for st in spec["steps"]:
        check_expr(st["expr"], st["id"])
    assert "metrics" not in spec                  # task cards (level task) reject a metrics section (11-30)
    check_expr(spec["goal"], "goal")
    for k, f in spec["failure_tags"].items():
        check_expr(f["when"], k)


# ---------------------------------------------------------------- genie files
def test_app_flags_in_task_yaml(tmp_path):
    gs = tmp_path / "gs"
    for d in ("benchmark/config/eval_tasks", "config"):
        (gs / d).mkdir(parents=True)
    rc = genie_task.robot_cfg(Project(name="t", out="", scene={}, assets=[], robot={"physics_step": 120}), None)
    genie_task.write_task_files(gs, "n", rc, (0, 0, 0), "s.usda", "d", [], [], "i", 300, app={"enable_gpu_dynamics": True})
    import yaml
    app = yaml.safe_load((gs / "config/n.yaml").read_text())["app"]
    assert app == {"physics_step": 120, "enable_rate_limit": True, "enable_ros": False, "enable_gpu_dynamics": True}
    genie_task.write_task_files(gs, "m", genie_task.robot_cfg(Project(name="t", out="", scene={}, assets=[], robot={}), None), (0, 0, 0), "s.usda", "d",
                                [], [], "i", 300)
    assert (gs / "config/m.yaml").read_text().startswith(
        "app:\n  physics_step: 60\n  enable_rate_limit: true\n  enable_ros: false\nbenchmark:\n")      # unchanged for other tasks


# ---------------------------------------------------------------- oracle geometry
def test_pour_step_and_geometry():
    jug = AssetMeta("jug", "x", "/nonexistent.usda", size_m=(0.15, 0.1, 0.09),
                    grasps=[Grasp((-0.055, 0.0, 0.045), (0, -1, 0), (1, 0, 0), 0.015, kind="pinch")])
    cyl = AssetMeta("cyl", "x", "/nonexistent.usda", size_m=(0.12, 0.12, 0.2))
    s = primitives.pour_step("jug", "cyl", Placement("/World/Objects/jug", "jug", (1.0, 0.0, 0.8), 90.0, "bench"),
                             Placement("/World/Objects/cyl", "cyl", (1.0, 0.2, 0.8), 0.0, "bench"), {"jug": jug, "cyl": cyl})
    assert s["spout_local"] == [1.0, 0.0] and s["lip_local"][0] == pytest.approx(0.075)
    assert s["mouth"] == pytest.approx([1.0, 0.2, 1.0])
    stance = [0.4, 0.0, 0.0]                                    # robot facing +x, jug spout to its left (+y)
    g = np.array(primitives._yaw_to_base(stance, [1.0, -0.055, 0.845]))
    lip_off, d, a, T = primitives._pour_geom(s, {"xyz": [1.0, 0.0, 0.8]}, stance, g)
    assert d == pytest.approx([0, 1, 0]) and a == pytest.approx([-1, 0, 0])
    assert g + lip_off == pytest.approx(primitives._yaw_to_base(stance, [1.0, 0.075, 0.89]))
    assert T == pytest.approx(primitives._yaw_to_base(stance, [1.0, 0.2, 1.0 + primitives.POUR_LIP_CLEAR_M]))
    from scipy.spatial.transform import Rotation as R
    assert R.from_rotvec(a * math.radians(90)).apply(d) == pytest.approx([0, 0, -1], abs=1e-9)   # the spout tips down


# ---------------------------------------------------------------- real genie assets
@real
def test_template_and_cavities_on_genie_assets():
    t = fluid.load_template(TPL)
    assert t["count"] == 22500
    L = t["local"]
    assert np.hypot(L[:, 0], L[:, 1]).max() < 0.045 and 0.0 < L[:, 2].min() and L[:, 2].max() < 0.09   # resting in the jug
    jug, cyl = fluid.cavity(JUG), fluid.cavity(CYL)
    assert jug["r_ring"] == pytest.approx(0.0475, abs=0.005) and jug["top"] == pytest.approx(0.09, abs=1e-3)
    assert cyl["r_in"] == pytest.approx(0.021, abs=0.003) and cyl["mouth"] == pytest.approx(0.2, abs=2e-3)
    g = fluid.geo_fluid({}, "jug", "cyl", jug, cyl, t["count"])
    M = fluid.pose_matrix([2.0, -1.0, 0.75], 37.0)
    W = (np.c_[L, np.ones(len(L))] @ M)[:, :3]
    h = math.radians(37.0) / 2
    m = fluid.measure(W, g, {"jug": ([2.0, -1.0, 0.75], (math.cos(h), 0, 0, math.sin(h))), "cyl": ([3, 3, 0.75], (1, 0, 0, 0))})
    assert m["fluid.in_src"] == 1.0 and m["fluid.spilled"] == 0.0


@real
def test_write_fluid_reroots_and_moves_particles():
    from pxr import Sdf, Usd, UsdGeom
    t = fluid.load_template(TPL)
    lay = Sdf.Layer.CreateAnonymous("s.usda")
    M = fluid.pose_matrix([2.0, -1.0, 0.75], 37.0)
    pp = fluid.write_fluid(lay, t, "/World/Fluid/liquid", M)
    txt = lay.ExportToString()
    assert "/World/Objects/liquid" not in txt and "simulationOwner" not in txt
    st = Usd.Stage.Open(lay)
    P = np.array(UsdGeom.PointInstancer(st.GetPrimAtPath(pp)).GetPositionsAttr().Get(), float)
    Wexp = (np.c_[t["local"], np.ones(len(P))] @ M)[:, :3]
    assert np.abs(P - Wexp).max() < 1e-5
    rel = st.GetPrimAtPath(pp).GetRelationship("physxParticle:particleSystem").GetTargets()
    assert [str(x) for x in rel] == ["/World/Fluid/liquid/entity/System"]


# --------------------------------------------------------------------------- pour feasibility (bmkgen/fluid.py)
# The thresholds are calibrated on the runs that measured them, so pin both sides here: every pair that an
# acceptance actually passed stays in, and every pair that cost an acceptance run is dropped.
def _feas(monkeypatch, grip_w, rim_r, mouth_r, grasp="body"):
    from bmkgen import fluid
    cav = {"src": {"r_in": rim_r, "lo": [-grip_w / 2, -0.2, 0.0], "hi": [grip_w / 2, 0.2, 0.1]},
           "dst": {"r_in": mouth_r, "lo": [-0.1, -0.1, 0.0], "hi": [0.1, 0.1, 0.1]}}
    monkeypatch.setattr(fluid, "cavity", lambda u: cav[u])
    return fluid.pour_feasible("src", "dst", grasp)


def test_pour_feasible_keeps_every_measured_pass(monkeypatch):
    for grip_w, rim_r, mouth_r in [(0.085, 0.0377, 0.0844),   # LIQ-3 L1
                                   (0.084, 0.0375, 0.0845),   # LIQ-3 L2
                                   (0.064, 0.0261, 0.0961),   # LIQ-3 L3
                                   (0.083, 0.0368, 0.0961)]:  # LIQ-1 anchor
        assert _feas(monkeypatch, grip_w, rim_r, mouth_r)["ok"]


def test_pour_feasible_drops_the_pairs_that_cost_an_acceptance(monkeypatch):
    # water_glass/nfoydb: 0.090 m footprint, abort_on_miss on every episode (12-11)
    r = _feas(monkeypatch, 0.090, 0.0308, 0.0961)
    assert not r["ok"] and "grasp limit" in r["why"]
    # mug/ppdqbj -> coffee_cup/ckkwmj: the rim is wider than the mouth, 0/3 on fluid_spill (12-12)
    r = _feas(monkeypatch, 0.088, 0.0354, 0.0322)
    assert not r["ok"] and r["ratio"] == 0.91


def test_pour_feasible_only_gates_the_grasp_for_a_body_grasp(monkeypatch):
    assert _feas(monkeypatch, 0.12, 0.03, 0.09, grasp="side")["ok"]
    assert not _feas(monkeypatch, 0.12, 0.03, 0.09, grasp="body")["ok"]
def test_the_receiver_floor_pad_covers_resting_particles():
    """12-12 LIQ-2: water resting in the bowl sat 3-8 mm below the measured inner floor and counted as spilled,
    failing all three layouts. The pad has to clear that; the source keeps a tighter one."""
    from bmkgen import fluid as F
    src = {"c": [0.0, 0.0], "r_in": 0.035, "r_ring": 0.044, "r_out": 0.06, "floor": -0.04, "mouth": 0.10, "top": 0.10}
    dst = {"c": [0.0, 0.0], "r_in": 0.0845, "r_ring": 0.09, "r_out": 0.136, "floor": -0.0259, "mouth": 0.0661,
           "top": 0.0661}
    g = F.geo_fluid({}, "Cup", "Target", src, dst, 1000)
    assert g["dst_cav"]["z0"] == -0.0459            # floor - 0.02: 8 mm of resting particles fit
    assert dst["floor"] - g["dst_cav"]["z0"] >= 0.008
    assert g["src_env"]["z0"] == -0.05              # floor - 0.01, tighter: a puddle at the cup's base is a spill
    assert 0 < src["floor"] - g["src_env"]["z0"] < dst["floor"] - g["dst_cav"]["z0"]


def test_the_pre_pour_standoff_clears_a_wide_bowl():
    """12-12 LIQ-2 L0: a 21.6 cm bowl read 9.6 cm of outer radius (fluid.cavity's r_out measures the CAVITY), and the
    mug's handle reached 7.0 cm from its centre while its lip reached 5.0, so the pre-pour pose parked the mug on the
    bowl's rim: states.jsonl shows contacts ['Cup', 'Target'] from t=27.8 s at up to 98 N and 6 cm of shove, all with
    the water still in the cup. The standoff has to clear both bodies, measured from the source's widest point."""
    mug = AssetMeta("mug", "x", "/nonexistent.usda", size_m=(0.14, 0.10, 0.10),
                    grasps=[Grasp((0.0, -0.05, 0.05), (0, 1, 0), (1, 0, 0), 0.015, kind="pinch")])
    bowl = AssetMeta("bowl", "x", "/nonexistent.usda", size_m=(0.216, 0.216, 0.114))
    s = primitives.pour_step("mug", "bowl", Placement("/World/Objects/mug", "mug", (1.0, 0.0, 0.76), 0.0, "t"),
                             Placement("/World/Objects/bowl", "bowl", (1.0, 0.3, 0.76), 0.0, "t"),
                             {"mug": mug, "bowl": bowl}, mode="body")
    r_src, r_dst = max(mug.size_m[:2]) / 2, max(bowl.size_m[:2]) / 2
    r_lip = math.hypot(s["lip_local"][0], s["lip_local"][1])
    # the source centre sits pre_back + r_lip from the mouth centre: that has to clear both radii
    assert s["pre_back"] + r_lip - r_src - r_dst == pytest.approx(primitives.POUR_RIM_CLEAR_M, abs=1e-3)
    assert primitives._r_out(bowl, "bowl", {}) == pytest.approx(0.108)      # the shell, never the cavity


def test_the_pre_pour_pose_is_reached_from_above_the_rim():
    """the pose hangs the source beside the receiver with most of its body BELOW the rim, so the lateral standoff is
    all that keeps them apart and a path that travels at that height clips the rim: 12-12 LIQ-2 L0 hit the bowl at
    t=27.8 s, 7 s before the pour, with its own standoff intact. The plan carries the source's height so the
    executor can rise over the rim and come down onto the pose."""
    mug = AssetMeta("mug", "x", "/nonexistent.usda", size_m=(0.14, 0.10, 0.10),
                    grasps=[Grasp((0.0, -0.05, 0.05), (0, 1, 0), (1, 0, 0), 0.015, kind="pinch")])
    bowl = AssetMeta("bowl", "x", "/nonexistent.usda", size_m=(0.216, 0.216, 0.114))
    s = primitives.pour_step("mug", "bowl", Placement("/World/Objects/mug", "mug", (1.0, 0.0, 0.76), 0.0, "t"),
                             Placement("/World/Objects/bowl", "bowl", (1.0, 0.3, 0.76), 0.0, "t"),
                             {"mug": mug, "bowl": bowl}, mode="body")
    assert s["src_h"] == pytest.approx(0.10, abs=1e-3)
    lift = max(0.0, s["src_h"] + primitives.POUR_RIM_V_CLEAR_M - s["clear"] - s["pre_up"])
    over = s["clear"] + s["pre_up"] + lift - s["src_h"]
    assert over >= primitives.POUR_RIM_V_CLEAR_M - 1e-9     # the source's bottom clears the rim on the way in


def test_a_wide_source_pours_from_above_the_receivers_rim():
    """12-12 LIQ-2 L0: a 14 cm mug over an 18 cm bowl, lip 4.5 cm out, so when the lip reaches the mouth centre its
    body reaches 11.0 cm against the bowl's 8.45 cm opening: at a 2 cm lip clearance it rode the rim from t=21.5 s
    (874 contact rows, up to 172 N) and shoved the bowl 4.4 cm. LIQ-3's narrower glass just fits that same opening
    and touches nothing until it is put back down, so it must keep its low pour."""
    desc = primitives.POUR_BODY_DESCEND_DEG
    wide = primitives.pour_clearance(0.1015, 0.07, r_out=0.0961, r_src=0.0646, r_lip=0.0451, r_in=0.0845)
    assert wide[0] >= 0.1015 * math.cos(math.radians(desc)) + primitives.POUR_RIM_V_CLEAR_M - 1e-9
    assert wide[0] > 0.05
    slim = primitives.pour_clearance(0.1011, 0.07, r_out=0.0939, r_src=0.0399, r_lip=0.0451, r_in=0.0845)
    assert slim[0] == primitives.POUR_LIP_CLEAR_M     # unchanged: 8.5 cm of body in an 8.45 cm opening is a graze
    assert slim[1] < 0.05                             # and no towering pre_up either
