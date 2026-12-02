"""physics as ranges (bmkgen/phys_ranges.py) and its use in s1 / s1b / s7 / s8 / s10; host only, no Isaac.
The Isaac regression of the microwave warm-up (32.7 deg incident) is test_warmup_regression_isaac at the end: it runs
only when BMKGEN_ISAAC_CMD names an Isaac launcher (tools/run_in_isaac.sh / tools/devbox_isaac.sh)."""
import json
import os
import random
import subprocess
from pathlib import Path

import pytest

from bmkgen import phys_ranges as PR
from bmkgen import physics_tests as PT
from bmkgen import rules, sitecfg
from bmkgen.pipeline import Ctx, Project
from bmkgen.schema import AssetMeta, Layout, Placement

ORANGE_V, ORANGE_A = 1.8e-4, 0.0155          # 7 cm sphere-ish
BOTTLE_V, BOTTLE_A = 4.2e-4, 0.033           # ~0.4 L drink bottle hull


def _ctx(tmp: Path) -> Ctx:
    p = Project(name="t", out=str(tmp / "out"), scene={}, assets=[], robot={}, llm={"enabled": False})
    return Ctx(p, llm_enabled=False)


def v(mat, st, fill=0.0):
    return {"material": mat, "structure": st, "fill_fraction": fill, "rationale": ""}


# ----------------------------------------------------------------------------- estimate
def test_estimate_solid_fruit():
    e = PR.estimate([v("fruit", "solid")] * 3, ORANGE_V, ORANGE_A)
    m = e["mass_kg"]
    assert e["material"] == "fruit" and e["material_agreement"] == 1.0 and not e["uncertain"]
    assert m["nominal"] == pytest.approx(900 * ORANGE_V, rel=1e-3)
    assert m["lo"] == pytest.approx(800 * ORANGE_V, rel=1e-3) and m["hi"] == pytest.approx(1000 * ORANGE_V, rel=1e-3)
    assert e["static_friction"] == {"lo": 0.35, "nominal": 0.5, "hi": 0.65}


def test_estimate_filled_bottle_and_disagreement():
    e = PR.estimate([v("plastic", "filled_liquid", 0.9), v("plastic", "filled_liquid", 0.95),
                     v("glass", "filled_liquid", 0.9)], BOTTLE_V, BOTTLE_A)
    m = e["mass_kg"]
    # 0.5 mm PET shell + ~0.9 of the inner volume juice: ~0.4 kg, glass vote widens the upper end (3 mm glass shell)
    assert 0.35 < m["nominal"] < 0.45 and m["hi"] > 0.55 and m["lo"] < 0.35
    assert e["material"] == "plastic" and e["material_agreement"] == pytest.approx(0.667, abs=1e-3)
    assert e["static_friction"]["lo"] == 0.25 and e["static_friction"]["hi"] == 0.6      # union plastic + glass
    assert e["fill_fraction"] == pytest.approx(0.917, abs=1e-3)
    e2 = PR.estimate([v("plastic", "filled_liquid", 0.9), v("metal", "hollow_empty"), v("glass", "solid")],
                     BOTTLE_V, BOTTLE_A)
    assert e2["uncertain"] and e2["material_agreement"] < rules.PHYS_MIN_MATERIAL_AGREEMENT


def test_estimate_fallback_and_assembly():
    e = PR.estimate([], 0.2, 2.2, fallback_material="steel", fallback_structure="frame")
    assert e["source"] == "default" and e["structure"] == "frame"
    assert e["mass_kg"]["nominal"] == pytest.approx(0.2 * 7850 * 0.008)
    assert e["mass_kg"]["lo"] == pytest.approx(0.2 * 7750 * 0.003)
    mw = PR.estimate([v("steel", "appliance")] * 3, 0.0441, 0.8)       # Kosmo microwave hull; asset: 12.9 kg
    assert mw["mass_kg"]["lo"] < 12.9 < mw["mass_kg"]["hi"]


# ----------------------------------------------------------------------------- ranges / corners / sampling
def test_range_for():
    est = PR.estimate([v("fruit", "solid")] * 3, ORANGE_V, ORANGE_A)
    lo, hi = PR.range_for("mass_kg", 0.174, "provided", est)                  # relative spread around the asset value
    assert lo == pytest.approx(0.174 * 800 / 900, rel=1e-3) and hi == pytest.approx(0.174 * 1000 / 900, rel=1e-3)
    assert PR.range_for("mass_kg", 0.2, "code", est) == [pytest.approx(800 * ORANGE_V, rel=1e-3), 0.2]  # contains value
    assert PR.range_for("static_friction", 0.08, "code", est, wheeled=True) == list(rules.PHYS_CART_FLOOR_MU_BOUNDS)
    assert PR.range_for("mass_kg", 13.4, "code", None, wheeled=True) == [6.0, 30.0]
    assert PR.range_for("restitution", 0.0, "provided", None) == [0.0, 0.15]
    assert PR.range_for("angular_damping", 0.05, "default", est) == [0.05, 0.05]
    assert PR.range_for("hinge.d.static_friction", 1.5, "code") == [1.5, 3.0]


def test_provided_value_is_range_centre():
    """acceptance 2026-11-28: grape_juice provided 0.255 kg, material estimate 0.319-0.427 kg (nominal ~0.37). The
    range s1b / s8 / s10 use must stay around the provided value (relative spread), never the estimate's own range."""
    import trimesh
    from bmkgen.stages import s1_annotate as S1
    est = PR.estimate([v("plastic", "filled_liquid", 0.9)] * 3, BOTTLE_V, BOTTLE_A)
    e_lo, e_nom, e_hi = (est["mass_kg"][k] for k in ("lo", "nominal", "hi"))
    assert e_lo > 0.255                                              # the provided value is outside the estimate
    lo, hi = PR.range_for("mass_kg", 0.255, "provided", est)
    assert lo <= 0.255 <= hi
    assert lo == pytest.approx(0.255 * e_lo / e_nom, rel=1e-3) and hi == pytest.approx(0.255 * e_hi / e_nom, rel=1e-3)
    for mu in (0.5, 0.2, 0.9):                                      # friction: same rule, inside the mu limits
        flo, fhi = PR.range_for("static_friction", mu, "provided", est)
        assert flo <= mu <= fhi
        m_ = est["static_friction"]
        if rules.PHYS_MU_RANGE[0] < mu * m_["lo"] / m_["nominal"] and mu * m_["hi"] / m_["nominal"] < rules.PHYS_MU_RANGE[1]:
            assert flo == pytest.approx(mu * m_["lo"] / m_["nominal"], rel=1e-3)
            assert fhi == pytest.approx(mu * m_["hi"] / m_["nominal"], rel=1e-3)
    # the s1 summary logs the range s1b will use (centred), the estimate separately
    ctx = _ctx_tmp()
    mesh = trimesh.creation.cylinder(radius=0.035, height=0.11)
    p = AssetMeta("grape_juice", "x", "y", category="bottle", size_m=(0.07, 0.07, 0.11), mass_kg=0.255,
                  static_friction=0.5, dynamic_friction=0.3, source={"mass_kg": "provided", "static_friction": "provided"})
    S1._physics(ctx, p, mesh, [v("plastic", "filled_liquid", 0.9)] * 3)
    r = S1.used_ranges(p)
    assert p.mass_kg == 0.255 and r["mass_range"][0] <= 0.255 <= r["mass_range"][1]
    assert p.phys["mass_kg"]["lo"] > 0.255                          # estimate stays as it is (logged as mass_estimate)
    assert r["mu_range"][0] <= 0.5 <= r["mu_range"][1]


def _ctx_tmp():
    import tempfile
    return _ctx(Path(tempfile.mkdtemp()))


def _params():
    return {"mass_kg": {"value": 0.25, "range": [0.2, 0.32]},
            "static_friction": {"value": 0.5, "range": [0.35, 0.6]},
            "dynamic_friction": {"value": 0.3, "range": [0.28, 0.65]},
            "restitution": {"value": 0.0, "range": [0.0, 0.15]},
            "angular_damping": {"value": 0.05, "range": [0.05, 0.05]}}


def test_corner_and_sample():
    P = _params()
    lo, hi = PR.corner(P, "lo"), PR.corner(P, "hi")
    assert lo["mass_kg"] == 0.2 and lo["static_friction"] == 0.35 and lo["dynamic_friction"] == 0.28
    assert hi["mass_kg"] == 0.32 and hi["dynamic_friction"] == 0.6                 # dynamic clamped to static
    assert PR.corner(P, "hi", ("mass_kg",))["static_friction"] == 0.5
    a = [PR.sample(P, random.Random(7)) for _ in range(2)]
    assert a[0] == a[1]                                                             # deterministic per seed
    for s in range(200):
        d = PR.sample(P, random.Random(s))
        assert 0.2 <= d["mass_kg"] <= 0.32 and 0.35 <= d["static_friction"] <= 0.6
        assert d["dynamic_friction"] == pytest.approx(d["static_friction"] * 0.6, rel=1e-3)
        assert "angular_damping" not in d


# ----------------------------------------------------------------------------- solver
def test_solver_class_and_settings():
    assert PR.solver_class(True, False, 0) == "articulated"
    assert PR.solver_class(False, True, 12) == "wheeled_container"
    assert PR.solver_class(False, False, 0.25) == "small_rigid"
    assert PR.solver_class(False, False, 5.0) == "large_rigid"
    s = PR.solver_settings("articulated")
    assert s["vel_iters"] >= 4                    # PhysX default 1 let the microwave door swing to 32.7 deg
    assert PR.solver_settings("small_rigid") == {"pos_iters": 16, "vel_iters": 2, "ccd": True, "max_depenetration": 1.0,
                                                 "contact_offset": 0.004, "rest_offset": 0.0}   # = physics_overrides drinks


def _rigid_stage(tmp):
    from pxr import Usd, UsdGeom, UsdPhysics
    f = tmp / "a.usda"
    st = Usd.Stage.CreateNew(str(f))
    root = UsdGeom.Xform.Define(st, "/a").GetPrim()
    st.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    c = UsdGeom.Cube.Define(st, "/a/c")
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    st.GetRootLayer().Save()
    return f


def test_author_solver_rigid_and_articulation(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics
    f = _rigid_stage(tmp_path)
    st = Usd.Stage.Open(str(f))
    done = PR.author_solver(st, "/a", PR.solver_settings("small_rigid"))
    r = st.GetPrimAtPath("/a")
    assert r.GetAttribute("physxRigidBody:solverPositionIterationCount").Get() == 16
    assert r.GetAttribute("physxRigidBody:enableCCD").Get() is True
    assert st.GetPrimAtPath("/a/c").GetAttribute("physxCollision:contactOffset").Get() == pytest.approx(0.004)
    assert "PhysxRigidBodyAPI" in r.GetMetadata("apiSchemas").GetAddedOrExplicitItems() and done
    st2 = Usd.Stage.CreateInMemory()
    art = UsdGeom.Xform.Define(st2, "/m/cab").GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(art)
    UsdPhysics.RigidBodyAPI.Apply(art)
    door = UsdGeom.Xform.Define(st2, "/m/door").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(door)
    PR.author_solver(st2, "/m", PR.solver_settings("articulated"))
    assert art.GetAttribute("physxArticulation:solverVelocityIterationCount").Get() == 4
    assert art.GetAttribute("physxArticulation:solverPositionIterationCount").Get() == 32
    assert door.GetAttribute("physxRigidBody:maxDepenetrationVelocity").Get() == pytest.approx(0.5)


def test_author_solver_angular_damping_only_when_set(tmp_path):
    from pxr import Usd
    st = Usd.Stage.Open(str(_rigid_stage(tmp_path)))
    PR.author_solver(st, "/a", dict(PR.solver_settings("wheeled_container"), angular_damping=3.0))
    assert st.GetPrimAtPath("/a").GetAttribute("physxRigidBody:angularDamping").Get() == pytest.approx(3.0)
    (tmp_path / "b").mkdir()
    st2 = Usd.Stage.Open(str(_rigid_stage(tmp_path / "b")))
    PR.author_solver(st2, "/a", PR.solver_settings("wheeled_container"))
    assert not st2.GetPrimAtPath("/a").GetAttribute("physxRigidBody:angularDamping").HasAuthoredValue()


def test_sdf_override_composes(tmp_path):
    from pxr import Sdf, Usd, UsdShade
    asset = _rigid_stage(tmp_path)
    scene = Sdf.Layer.CreateNew(str(tmp_path / "scene.usda"))
    spec = Sdf.CreatePrimInLayer(scene, "/World/Objects/Bottle")
    spec.specifier, spec.typeName = Sdf.SpecifierDef, "Xform"
    spec.referenceList.Prepend(Sdf.Reference(str(asset)))
    done = PR.sdf_override(scene, "/World/Objects/Bottle", {"mass_kg": 0.31, "static_friction": 0.4,
                                                            "dynamic_friction": 0.5, "restitution": 0.02})
    scene.Save()
    st = Usd.Stage.Open(str(tmp_path / "scene.usda"))
    p = st.GetPrimAtPath("/World/Objects/Bottle")
    assert done == ["mass", "material"] and p.GetAttribute("physics:mass").Get() == pytest.approx(0.31)
    mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")
    assert mat.GetPrim().GetAttribute("physics:staticFriction").Get() == pytest.approx(0.4)
    assert mat.GetPrim().GetAttribute("physics:dynamicFriction").Get() == pytest.approx(0.4)   # <= static
    rel = p.GetRelationship("material:binding:physics")
    assert rel.GetMetadata("bindMaterialAs") == "strongerThanDescendants"


# ----------------------------------------------------------------------------- votes plumbing
class FakeLLM:
    enabled = True

    def __init__(self, answers):
        self.answers, self.tags = list(answers), []

    def ask(self, system, prompt, schema=None, images=None, tag=""):
        self.tags.append(tag)
        i = int(tag.rsplit("_v", 1)[1]) - 1
        return self.answers[i]


def test_material_votes_distinct_samples():
    llm = FakeLLM([v("plastic", "filled_liquid", 0.9), None, {"material": "iron", "structure": "solid"},
                   v("glass", "filled_liquid", 0.9)])
    got = PR.material_votes(llm, "q", [], "s1_material_x", 4)
    assert sorted(llm.tags) == [f"s1_material_x_v{i}" for i in (1, 2, 3, 4)]      # own cache entry per sample
    assert [g["material"] for g in got] == ["plastic", "glass"]                    # invalid / missing dropped


def test_s1_physics_uses_votes_when_not_provided(tmp_path):
    import trimesh
    from bmkgen.stages import s1_annotate as S1
    ctx = _ctx(tmp_path)
    mesh = trimesh.creation.icosphere(radius=0.035)
    m = AssetMeta("orange", "x", "y", category="fruit", size_m=(0.07, 0.07, 0.07))
    S1._physics(ctx, m, mesh, [v("fruit", "solid")] * 3)
    assert m.source["mass_kg"] == "code" and m.mass_kg == pytest.approx(900 * mesh.volume, rel=1e-3)
    assert m.phys["mass_kg"]["lo"] < m.mass_kg < m.phys["mass_kg"]["hi"] and m.static_friction == 0.5
    p = AssetMeta("cola", "x", "y", category="bottle", size_m=(0.06, 0.06, 0.2), mass_kg=0.252, static_friction=0.5,
                  dynamic_friction=0.3, source={"mass_kg": "provided", "static_friction": "provided"})
    S1._physics(ctx, p, mesh, [v("plastic", "filled_liquid", 0.9)] * 3)
    assert p.mass_kg == 0.252 and p.static_friction == 0.5 and p.phys["structure"] == "filled_liquid"   # skipped


# ----------------------------------------------------------------------------- s1b range corners (Isaac side, pure)
def test_range_corners_narrow(monkeypatch):
    calls = []

    def fake(a, values, todo, rig):
        calls.append(dict(values))
        ok = values["mass_kg"] <= 0.29                  # too heavy fails the grasp
        return {t: {"pass": ok} for t in todo}
    monkeypatch.setattr(PT, "run_tests", fake)
    P = _params()
    a = {"asset_id": "x", "range_tests": ["grasp_hold"], "params": P}
    vals = {k: p["value"] for k, p in P.items()}
    r = PT.range_corners(a, vals, {})
    assert r["sides"]["lo"]["pass"] and r["sides"]["lo"]["narrowed"] == 0
    assert r["sides"]["hi"]["pass"] and r["sides"]["hi"]["narrowed"] == 1         # 0.32 fails, halfway 0.285 passes
    assert r["final"]["mass_kg"] == [0.2, 0.285] and r["final"]["static_friction"] == [0.35, 0.55]

    def never(a, values, todo, rig):
        return {t: {"pass": values["mass_kg"] == 0.25} for t in todo}
    monkeypatch.setattr(PT, "run_tests", never)
    r = PT.range_corners(a, vals, {})
    assert not r["sides"]["hi"]["pass"] and r["final"]["mass_kg"] == [0.25, 0.25]  # fixed to nominal both sides


def test_s1b_split_jobs():
    from bmkgen.stages.s1b_physics import split_jobs, test_cost
    g = [{"width_m": 0.05}] * 2
    A = [{"asset_id": "orange", "tests": ["settle", "grasp_hold", "carry"], "grasps": g, "range_tests": ["settle"]},
         {"asset_id": "apple", "tests": ["settle"], "grasps": []},
         {"asset_id": "cola", "tests": ["settle", "grasp_hold", "carry"], "grasps": g, "range_tests": ["settle"]},
         {"asset_id": "cart", "tests": ["settle", "push"], "grasps": []}]
    ch = split_jobs(A, 3)
    assert len(ch) == 3 and sorted(a["asset_id"] for c in ch for a in c) == ["apple", "cart", "cola", "orange"]
    assert {a["asset_id"] for a in ch[0]} in ({"orange"}, {"cola"}) and test_cost(A[0]) > test_cost(A[1])
    assert len(split_jobs(A, 1)) == 1 and [a["asset_id"] for a in split_jobs(A, 1)[0]] == ["orange", "apple", "cola", "cart"]


# ----------------------------------------------------------------------------- s7 / s8 / s10 plumbing
def test_s7_rate_check(tmp_path):
    from bmkgen.stages import s7_physics as S7
    assert S7.rate_check((60.0, "free_base"), {"physics_hz": 60.0, "base_mode": "free_base"}) == []
    bad = S7.rate_check((60.0, "free_base"), {"physics_hz": 120.0, "base_mode": "fixed_base"})
    assert len(bad) == 2
    ctx = _ctx(tmp_path)
    d = tmp_path / "gs"
    (d / "config").mkdir(parents=True)
    (d / "eval_tasks").mkdir()
    (d / "config" / "T.yaml").write_text("app:\n  physics_step: 60\n")
    (d / "eval_tasks" / "T.json").write_text(json.dumps({"robot": {"free_base": True}}))
    g = S7.genie_rate(ctx, {"task": "T", "files": [str(d / "config" / "T.yaml"), str(d / "eval_tasks" / "T.json")]})
    assert g == {"physics_hz": 60.0, "base_mode": "free_base"}


def test_s1b_sim_rate(tmp_path):
    from bmkgen.stages.s1b_physics import sim_rate
    ctx = _ctx(tmp_path)
    assert sim_rate(ctx) == (60.0, "free_base")              # G2 genie default physics_step (was 120 in s1b)
    ctx.p.raw["physics"] = {"hz": 200}
    assert sim_rate(ctx)[0] == 200.0
    from bmkgen import genie_task
    assert rules.GENIE_PHYSICS_STEP_DEFAULT == genie_task.G2_DEFAULTS["physics_step"]     # one rate for tests and genie


def _card(ctx, aid, params):
    ctx.path("s1b_physics", f"{aid}.json").write_text(json.dumps({"asset_id": aid, "params": params}))


def test_s8_probe_and_extremes(tmp_path):
    from bmkgen.stages import s8_oracle as S8
    man = [{"task_id": "A", "layout": "L2"}, {"task_id": "A", "layout": "L0"}, {"task_id": "B", "layout": "L1"},
           {"task_id": "B", "layout": "L10"}]
    assert S8.probe_layouts(man) == {("A", "L0"), ("B", "L1")}
    ctx = _ctx(tmp_path)
    _card(ctx, "cola", _params())
    _card(ctx, "microwave", {"static_friction": {"value": 0.4, "range": [0.3, 0.5]}})       # articulated: no mass
    ext = S8.extreme_values(ctx, {"objects": [{"name": "Cola", "asset_id": "cola"},
                                              {"name": "Microwave", "asset_id": "microwave"}]})
    assert list(ext["lo"]) == ["Cola"]
    assert ext["lo"]["Cola"] == {"mass_kg": 0.2, "static_friction": 0.35, "dynamic_friction": 0.28, "restitution": 0.0}
    assert ext["hi"]["Cola"]["mass_kg"] == 0.32 and ext["hi"]["Cola"]["dynamic_friction"] == 0.6


def test_s10_draw_physics(tmp_path):
    from bmkgen.stages import s10_variants as S10
    ctx = _ctx(tmp_path)
    _card(ctx, "cola", _params())
    d = ctx.path("s8_oracle", "T1", "L0_summary.json")
    d.write_text(json.dumps({"physics_extremes": {"hi": {"success": False, "values": {"Cola": {}}},
                                                  "lo": {"success": True, "values": {"Cola": {}}}}}))
    pp = S10.phys_params(ctx, "T1")
    assert pp["failed"] == {"Cola": {"hi"}}
    L = Layout("T1", "L1_s0003", (0, 0), 0.0, [Placement("/World/Objects/Cola", "cola", (0, 0, 0), 0, "t")])
    a, b = S10.draw_physics(L, pp, 3), S10.draw_physics(L, pp, 3)
    assert a == b and set(a) == {"Cola"}
    for s in range(50):
        x = S10.draw_physics(L, pp, s)["Cola"]
        assert 0.2 <= x["mass_kg"] <= 0.25 and 0.35 <= x["static_friction"] <= 0.5   # hi side cut at nominal
        assert x["dynamic_friction"] <= x["static_friction"]


def test_genie_scene_carries_variant_physics(tmp_path):
    from pxr import Usd
    from bmkgen import genie_task
    asset = _rigid_stage(tmp_path)
    genie_task.write_scene(tmp_path / "t", [{"name": "Cola", "asset_id": "cola", "usd": str(asset), "xyz": [0, 0, 1],
                                             "yaw": 0.0, "physics": {"mass_kg": 0.3, "static_friction": 0.45,
                                                                     "dynamic_friction": 0.3, "restitution": 0.0}}],
                           None, "n", "s")
    st = Usd.Stage.Open(str(tmp_path / "t" / "scene.usda"))
    p = st.GetPrimAtPath("/World/Objects/Cola")
    assert p.GetAttribute("physics:mass").Get() == pytest.approx(0.3)
    assert st.GetPrimAtPath("/World/Objects/Cola/bmkgen_s1b_material").GetAttribute("physics:staticFriction").Get() \
        == pytest.approx(0.45)


# ----------------------------------------------------------------------------- Isaac regression (opt-in)
KOSMO_SCENE = os.environ.get("BMKGEN_KOSMO_SCENE",
                             str(Path(sitecfg.path("assets_root")) / "background/kosmo_appliances/tasks/open_microwave/L0.usda"))


@pytest.mark.skipif(not os.environ.get("BMKGEN_ISAAC_CMD"), reason="needs Isaac (BMKGEN_ISAAC_CMD)")
def test_warmup_regression_isaac(tmp_path):
    """the incident's conditions: the Kosmo microwave free-standing on the counter of the K01 L0 task scene, 200 Hz,
    0.5 s warm-up + 1.5 s hold, robot deactivated. With the articulated solver class the door stays put. PhysX's
    default 1 velocity iteration moves the door measurably here (0.43 deg, 2026-11-28 on the 4-GPU devbox) but this isolated
    scene does not reach the 32.7 deg of the genie episode, so the test asserts the ordering, not a failure."""
    cmd = os.environ["BMKGEN_ISAAC_CMD"]
    root = Path(__file__).resolve().parents[2]

    def run(extra):
        out = subprocess.run(f"{cmd} -m bmkgen.physics_tests --warmup {KOSMO_SCENE} --obj /World/Objects/Microwave "
                             f"--hz {rules.PHYS_INCIDENT_HZ:g} --joint door_hinge {extra}", shell=True, cwd=root,
                             capture_output=True, text=True, timeout=1800)
        line = [ln for ln in out.stdout.splitlines() if ln.startswith("WARMUP_RESULT ")]
        assert line, out.stdout[-2000:] + out.stderr[-2000:]
        return json.loads(line[-1][len("WARMUP_RESULT "):])["result"]
    card = run("")
    assert card["pass"] and card["joints_max_deg"]["door_hinge"] <= rules.PHYS_WARMUP_JOINT_DEG, card
    default = run("--vel-iters 1")
    assert default["joints_max_deg"]["door_hinge"] > card["joints_max_deg"]["door_hinge"], (default, card)


def test_live_override_and_restore(tmp_path):
    """s8 extreme episodes: values set on a live stage (attributes only) and restored for the next episode"""
    from pxr import Usd, UsdPhysics, UsdShade
    st = Usd.Stage.Open(str(_rigid_stage(tmp_path)))
    root = st.GetPrimAtPath("/a")
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.25)
    mat = UsdShade.Material.Define(st, "/a/m")
    UsdPhysics.MaterialAPI.Apply(mat.GetPrim()).CreateStaticFrictionAttr(0.5)
    UsdShade.MaterialBindingAPI.Apply(st.GetPrimAtPath("/a/c")).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    schemas = {str(p.GetPath()): list(p.GetAppliedSchemas()) for p in st.Traverse()}
    prev = PR.live_override(st, "/a", {"mass_kg": 0.32, "static_friction": 0.35, "dynamic_friction": 0.4})
    assert root.GetAttribute("physics:mass").Get() == pytest.approx(0.32)
    assert mat.GetPrim().GetAttribute("physics:staticFriction").Get() == pytest.approx(0.35)
    assert mat.GetPrim().GetAttribute("physics:dynamicFriction").Get() == pytest.approx(0.35)
    assert {str(p.GetPath()): list(p.GetAppliedSchemas()) for p in st.Traverse()} == schemas   # no schema change
    PR.restore_override(st, prev)
    assert root.GetAttribute("physics:mass").Get() == pytest.approx(0.25)
    assert mat.GetPrim().GetAttribute("physics:staticFriction").Get() == pytest.approx(0.5)
    assert not mat.GetPrim().GetAttribute("physics:dynamicFriction").HasAuthoredValue()


def test_s1_physics_replaces_implausible_usd_mass(tmp_path):
    # 12-01: USD-authored masses 20-40x the estimate (scraper 1.0 kg, paper cup 0.165 kg) slipped out of the jaw
    import trimesh
    from bmkgen.stages import s1_annotate as S1
    ctx = _ctx(tmp_path)
    mesh = trimesh.creation.icosphere(radius=0.035)
    src = {"mass_kg": "provided"}
    usd = [rules.USD_MASS_NOTE]
    heavy = AssetMeta("fruit_a", "x", "y", category="fruit", size_m=(0.07,) * 3, mass_kg=4.0, source=dict(src),
                      notes=list(usd))
    S1._physics(ctx, heavy, mesh, [v("fruit", "solid")] * 3)
    assert heavy.source["mass_kg"] == "code" and heavy.mass_kg == pytest.approx(900 * mesh.volume, rel=1e-3)
    it = ctx.review.items["s1.fruit_a.mass"]
    assert it["evidence"]["authored"] == 4.0 and "USD authored" in it["question"]
    ok = AssetMeta("fruit_b", "x", "y", category="fruit", size_m=(0.07,) * 3, mass_kg=0.2, source=dict(src),
                   notes=list(usd))
    S1._physics(ctx, ok, mesh, [v("fruit", "solid")] * 3)
    assert ok.mass_kg == 0.2 and ok.source["mass_kg"] == "provided"          # within x1.5 of the estimate: kept
    hi = float(heavy.phys["mass_kg"]["hi"])                                # 12-01 bowl: 1.8x the estimate's hi
    mid = AssetMeta("fruit_d", "x", "y", category="fruit", size_m=(0.07,) * 3, mass_kg=1.8 * hi, source=dict(src),
                    notes=list(usd))
    S1._physics(ctx, mid, mesh, [v("fruit", "solid")] * 3)
    assert mid.source["mass_kg"] == "code" and "s1.fruit_d.mass" in ctx.review.items
    given = AssetMeta("fruit_c", "x", "y", category="fruit", size_m=(0.07,) * 3, mass_kg=4.0,
                      source={"mass_kg": "provided"})                          # project / sidecar value: trusted
    S1._physics(ctx, given, mesh, [v("fruit", "solid")] * 3)
    assert given.mass_kg == 4.0


def test_s1_mass_floor(tmp_path):
    import trimesh
    from bmkgen.stages import s1_annotate as S1
    ctx = _ctx(tmp_path)
    mesh = trimesh.creation.box(extents=(0.03, 0.03, 0.03))
    m = AssetMeta("cup", "x", "y", category="cup", size_m=(0.03,) * 3)
    S1._physics(ctx, m, mesh, [v("paper", "hollow_empty")] * 3)
    assert m.mass_kg >= rules.MIN_DYNAMIC_MASS_KG


def test_s1_physics_replaces_implausible_usd_friction(tmp_path):
    import trimesh
    from bmkgen.stages import s1_annotate as S1
    ctx = _ctx(tmp_path)
    mesh = trimesh.creation.icosphere(radius=0.035)
    src = {"static_friction": "provided", "dynamic_friction": "provided", "restitution": "provided"}
    slip = AssetMeta("fruit_d", "x", "y", category="fruit", size_m=(0.07,) * 3, static_friction=0.1, dynamic_friction=0.1,
                     source=dict(src), notes=[rules.USD_MU_NOTE])
    S1._physics(ctx, slip, mesh, [v("fruit", "solid")] * 3)
    assert slip.static_friction == 0.5 and slip.source["static_friction"] == "code" and "s1.fruit_d.usd_friction" in ctx.review.items
    ok = AssetMeta("fruit_e", "x", "y", category="fruit", size_m=(0.07,) * 3, static_friction=0.6, dynamic_friction=0.5,
                   source=dict(src), notes=[rules.USD_MU_NOTE])
    S1._physics(ctx, ok, mesh, [v("fruit", "solid")] * 3)
    assert ok.static_friction == 0.6 and ok.source["static_friction"] == "provided"


def test_grasp_hold_passes_when_one_kind_holds(monkeypatch):
    # 12-01: the lemon's top squeeze flung it, its pinch held (the oracle succeeded): one holding grasp is enough
    res = iter([({"pass": False, "slip_mm": 190.0}, {"pass": False}), ({"pass": True, "slip_mm": 0.3}, {"pass": True})])
    monkeypatch.setattr(PT, "grasp_trial", lambda a, v, rig, g: next(res))
    monkeypatch.setattr(PT, "log", lambda *a, **k: None)
    h, c = PT.test_grasp({"grasps": [{"kind": "top", "width_m": 0.065}, {"kind": "pinch", "width_m": 0.065}]}, {}, {})
    assert h["pass"] and c["pass"] and h["holding"] == [1]
    from bmkgen.stages import s1b_physics as S
    assert "held ['pinch']" in S.grasp_kinds_note([{"kind": "top"}, {"kind": "pinch"}], h["grasps"])
