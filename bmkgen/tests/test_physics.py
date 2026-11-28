"""s1b_physics host side (no Isaac): estimate / combine / bounds, test selection, calibration rule, override layer,
loader hook. The Isaac tests themselves run in `bmkgen.cli run ... --only s1b_physics` (see the stage docstring)."""
import json
from pathlib import Path

import pytest

from bmkgen import physics_tests as PT
from bmkgen import rules
from bmkgen.pipeline import Ctx, Project
from bmkgen.schema import AssetMeta, Grasp, Joint
from bmkgen.stages import s1b_physics as S


def _ctx(tmp: Path) -> Ctx:
    p = Project(name="t", out=str(tmp / "out"), scene={}, assets=[], robot={}, llm={"enabled": False})
    return Ctx(p, llm_enabled=False)


def _orange():
    return AssetMeta("orange", "x", "y", category="fruit", size_m=(0.074, 0.074, 0.064), mass_kg=0.17,
                     static_friction=0.5, dynamic_friction=0.4, restitution=0.08,
                     grasps=[Grasp((0, 0, 0), (0, 0, -1), (1, 0, 0), 0.072, "top", 0.8),
                             Grasp((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.072, "pinch", 0.7),
                             Grasp((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.095, "pinch", 0.9)],
                     source={"mass_kg": "provided", "static_friction": "provided", "restitution": "provided"})


def test_plausible_and_combine():
    assert S.plausible("mass_kg", 0.17, volume=0.0002) is None
    assert "density" in S.plausible("mass_kg", 5.0, volume=0.0002)
    assert S.plausible("mass_kg", 12.0, volume=0.214, hollow=True) is None
    assert S.plausible("static_friction", 1.5) and S.plausible("restitution", 0.9)
    assert S.combine("mass_kg", 0.2, 0.3, 0.4) == (0.2, "provided", None)
    v, s, why = S.combine("mass_kg", None, 0.4, 0.5)
    assert s == "code+llm" and abs(v - (0.2) ** 0.5) < 1e-9 and why is None
    v, s, why = S.combine("mass_kg", None, 12.0, 25.0)
    assert (v, s) == (12.0, "code") and "disagree" in why
    v, s, _ = S.combine("hinge.door_hinge.static_friction", None, 1.5, 1.0)      # mean below the rule -> rule
    assert s == "code+llm" and v == rules.MIN_HINGE_STATIC_FRICTION_NM
    assert S.combine("restitution", None, 0.05, 0.3)[1] == "code"
    assert S.combine("static_friction", None, None, 0.6)[1] == "llm"


def test_bounds():
    assert S.bounds_for("mass_kg", 0.17, "provided") == [0.17, 0.17]
    lo, hi = S.bounds_for("mass_kg", 0.4, "code", volume=0.0004)
    assert lo == pytest.approx(0.2) and hi == pytest.approx(0.8)
    assert S.bounds_for("static_friction", 0.08, "code", wheeled=True) == list(rules.PHYS_CART_FLOOR_MU_BOUNDS)
    assert S.bounds_for("static_friction", 0.9, "code")[1] == rules.PHYS_MU_RANGE[1]
    assert S.bounds_for("hinge.d.static_friction", 1.5, "code")[0] == rules.MIN_HINGE_STATIC_FRICTION_NM


def test_select_tests():
    t, g = S.select_tests(_orange(), 0.0896)
    assert t == ["settle", "incline", "grasp_hold", "carry", "place_roll"]
    assert [x.kind for x in g] == ["top", "pinch"] and all(x.width_m < 0.08 for x in g)   # 95 mm grasp skipped
    cart = AssetMeta("shopping_cart", "x", "y", category="cart", size_m=(0.83, 0.45, 0.82), mass_kg=12,
                     container_inner={"lo": [0, 0, 0], "hi": [1, 1, 1]})
    assert S.select_tests(cart, 0.0896)[0] == ["settle", "incline", "push"]
    mw = AssetMeta("microwave", "x", "y", category="appliance", size_m=(0.45, 0.4, 0.26), articulated=True,
                   joints=[Joint("door_hinge", "revolute", (0, 0, -1), 0, 1.85, friction=1.5, handle_prim="/m/h"),
                           Joint("tray", "revolute", (0, 0, 1), -3.1, 3.1)])
    assert S.select_tests(mw, 0.0896)[0] == ["settle", "warmup_hold", "door_force"]


def test_estimate_llm_off(tmp_path):
    ctx = _ctx(tmp_path)
    rig = {"max_width_m": 0.0896}
    e = S.estimate(ctx, _orange(), rig)            # all provided: fixed bounds, no LLM needed
    assert e["params"]["mass_kg"] == {**e["params"]["mass_kg"], "source": "provided", "bounds": [0.17, 0.17]}
    assert e["params"]["angular_damping"]["bounds"] == [0.05, 2.0]
    mw = AssetMeta("microwave", "x", "y", category="appliance", size_m=(0.45, 0.4, 0.26), articulated=True,
                   joints=[Joint("door_hinge", "revolute", (0, 0, -1), 0, 1.85, friction=0.654, handle_prim="/m/h",
                                 source="provided")],
                   source={"static_friction": "provided", "restitution": "provided",
                           "joints.door_hinge.friction": "default"})
    e = S.estimate(ctx, mw, rig)
    h = e["params"]["hinge.door_hinge.static_friction"]
    assert h["value"] == rules.MIN_HINGE_STATIC_FRICTION_NM and h["source"] == "code" and "mass_kg" not in e["params"]
    assert e["author"]["articulated"] and not e["author"]["material"]


def test_calibrate():
    b = {"static_friction": [0.25, 1.0], "dynamic_friction": [0.2, 0.8], "mass_kg": [0.1, 0.4]}
    v = {"static_friction": 0.5, "dynamic_friction": 0.4, "mass_kg": 0.3}
    c = PT.calibrate("grasp_hold", {"pass": False}, v, b)
    assert c["static_friction"] == pytest.approx(0.65) and c["dynamic_friction"] <= c["static_friction"]
    c = PT.calibrate("grasp_hold", {}, {**v, "static_friction": 1.0}, b)          # friction at bound -> lighter
    assert c == {"mass_kg": pytest.approx(0.225)}
    assert PT.calibrate("grasp_hold", {}, {"static_friction": 0.5}, {"static_friction": [0.5, 0.5]}) == {}
    hb = {"hinge.d.static_friction": [1.5, 6.0]}
    c = PT.calibrate("door_force", {"drift_fail": True, "open_force_n": 5}, {"hinge.d.static_friction": 1.5}, hb)
    assert c["hinge.d.static_friction"] == pytest.approx(2.4)
    c = PT.calibrate("door_force", {"too_stiff": True, "open_force_n": None}, {"hinge.d.static_friction": 4.0}, hb)
    assert c["hinge.d.static_friction"] == pytest.approx(2.0)
    cb = {"static_friction": [0.03, 0.2], "dynamic_friction": [0.03, 0.2], "mass_kg": [6, 30]}
    c = PT.calibrate("push", {"too_stiff": True}, {"static_friction": 0.08, "dynamic_friction": 0.05, "mass_kg": 12}, cb)
    assert c["static_friction"] == pytest.approx(0.048) and c["mass_kg"] == pytest.approx(9.6)
    assert PT.calibrate("place_roll", {"bounced": False}, {"angular_damping": 0.05}, {"angular_damping": [0.05, 2]}) == \
        {"angular_damping": pytest.approx(0.15)}
    assert PT.calibrate("settle", {}, v, b) == {}
    assert PT.depends("grasp_hold", {"static_friction": 1}) and PT.depends("door_force", {"hinge.d.static_friction": 2})
    assert not PT.depends("door_force", {"mass_kg": 1})


def test_layer_and_loader(tmp_path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    ctx = _ctx(tmp_path)
    # a tiny asset: rigid cube root + an articulated-style joint prim to check the hinge override
    src = tmp_path / "asset.usda"
    st = Usd.Stage.CreateNew(str(src))
    UsdGeom.SetStageUpAxis(st, "Z")
    root = UsdGeom.Xform.Define(st, "/box").GetPrim()
    st.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(1.0)
    c = UsdGeom.Cube.Define(st, "/box/c")
    c.CreateSizeAttr(0.05)
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    UsdPhysics.RevoluteJoint.Define(st, "/box/Joints/door_hinge")
    st.GetRootLayer().Save()
    m = AssetMeta("box", str(src), str(src), category="box", size_m=(0.05, 0.05, 0.05), mass_kg=1.0,
                  static_friction=0.6, dynamic_friction=0.5)
    m.save(ctx.path("s1_annotate", "box.json"))
    e = {"author": {"articulated": False, "material": True, "combine": "min"}}
    vals = {"mass_kg": 0.3, "static_friction": 0.7, "dynamic_friction": 0.9, "restitution": 0.1,
            "angular_damping": 0.15, "hinge.door_hinge.static_friction": 2.0}
    out = S.write_layer(ctx, m, vals, e)
    st2 = Usd.Stage.Open(str(out))
    r = st2.GetDefaultPrim()
    assert r.GetAttribute("physics:mass").Get() == pytest.approx(0.3)
    assert r.GetAttribute("physxRigidBody:angularDamping").Get() == pytest.approx(0.15)
    mat, _ = UsdShade.MaterialBindingAPI(r).ComputeBoundMaterial("physics")
    pm = mat.GetPrim()
    assert pm.GetAttribute("physics:staticFriction").Get() == pytest.approx(0.7)
    assert pm.GetAttribute("physics:dynamicFriction").Get() == pytest.approx(0.7)      # clamped to <= static
    assert pm.GetAttribute("physxMaterial:frictionCombineMode").Get() == "min"
    j = st2.GetPrimAtPath(f"{r.GetPath()}/Joints/door_hinge")
    assert j.GetAttribute("physxJointAxis:angular:staticFrictionEffort").Get() == pytest.approx(2.0)
    assert "PhysxJointAxisAPI:angular" in j.GetMetadata("apiSchemas").GetAddedOrExplicitItems()   # no PhysxSchema on the host
    # loader hook: s1 file until the s1b copy exists
    f = ctx.art / "s1_annotate" / "box.json"
    assert S.meta_path(ctx.art, f) == f
    m.save(ctx.path("s1b_physics", "box.meta.json"))
    assert S.meta_path(ctx.art, f) == ctx.art / "s1b_physics" / "box.meta.json"
    assert S.meta_path(ctx.art, "box") == ctx.art / "s1b_physics" / "box.meta.json"
