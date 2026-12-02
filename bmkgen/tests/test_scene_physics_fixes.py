"""genie scene fixes of the 2026-11-29 feasibility run: enable_collisions wrapper, s7 start-drop check"""
import json
from types import SimpleNamespace

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from bmkgen import genie_task
from bmkgen.stages.s7_physics import analyze


def test_enable_collisions(tmp_path):
    root = tmp_path / "assets"
    (root / "bg").mkdir(parents=True)
    st = Usd.Stage.CreateNew(str(root / "bg" / "background.usda"))
    UsdGeom.Xform.Define(st, "/World")
    m = UsdGeom.Mesh.Define(st, "/World/background/table/visual").GetPrim()
    UsdPhysics.CollisionAPI.Apply(m).CreateCollisionEnabledAttr(False)
    ok = UsdGeom.Mesh.Define(st, "/World/background/floor").GetPrim()
    UsdPhysics.CollisionAPI.Apply(ok)
    st.SetDefaultPrim(st.GetPrimAtPath("/World"))
    st.Save()
    out = tmp_path / "out"
    ctx = SimpleNamespace(p=SimpleNamespace(path_map=[(str(root), "/geniesim_assets"), (str(out), "/out")]), out=out)
    genie_task._OFF.clear()
    off = genie_task.disabled_colliders(ctx, "bg/background.usda")
    assert off == ["/World/background/table/visual"]
    genie_task.write_wrapper(ctx, "t", "bg/background.usda", [], [], off)
    lay = Sdf.Layer.FindOrOpen(str(out / "scenes" / "t.usda"))
    assert lay.GetAttributeAtPath("/World/background/table/visual.physics:collisionEnabled").default is True
    comp = Usd.Stage.Open(str(out / "scenes" / "t.usda").replace("/geniesim_assets", str(root)))
    assert comp is not None


def test_s7_start_drop(tmp_path):
    up = [1, 0, 0, 0]
    fr = [{"t": t, "objects": {"Cola": {"pos": [0, 0, 0.058], "quat": up}}, "joints": {}, "robot_contacts": []}
          for t in (0.0, 0.5, 3.0)]
    p = tmp_path / "states.jsonl"
    p.write_text("\n".join(json.dumps(f) for f in fr))
    assert analyze(p, {"Cola"})["ok"]                                     # drift only: the old blind spot
    r = analyze(p, {"Cola"}, {"Cola": [0, 0, 0.817]})
    assert not r["ok"] and r["bad_objects"]["Cola"]["start_dz_m"] < -0.7
    assert analyze(p, {"Cola"}, {"Cola": [0, 0, 0.06]})["ok"]


def test_s7_floor_object_spawn_clearance(tmp_path, monkeypatch):
    # 12-01: floor objects spawn rules.FLOOR_SPAWN_CLEAR_M up (scanned floor); the intended drop is not a start drop
    from bmkgen import rules
    from bmkgen.stages import s7_physics as S7
    up = [1, 0, 0, 0]
    fr = [{"t": t, "objects": {"ShoppingCart": {"pos": [0, 0, 0.400], "quat": up}}, "joints": {}, "robot_contacts": []}
          for t in (0.0, 0.5, 3.0)]
    p = tmp_path / "states.jsonl"
    p.write_text("\n".join(json.dumps(f) for f in fr))
    spawn = 0.4 + 0.015 + rules.FLOOR_SPAWN_CLEAR_M                     # floor 1.5 cm below nominal + clearance
    assert not analyze(p, {"ShoppingCart"}, {"ShoppingCart": [0, 0, spawn]})["ok"]
    seen = {}
    monkeypatch.setattr(S7, "analyze", lambda st, names, placed: seen.setdefault("placed", placed) and {"ok": True})
    e = {"objects": [{"name": "ShoppingCart", "xyz": [0, 0, spawn], "spawn_clear_m": rules.FLOOR_SPAWN_CLEAR_M}]}
    try:
        S7.report(SimpleNamespace(), e, {}, str(p), (60.0, "free_base"))
    except Exception:
        pass                                                             # the rest of report needs a real ctx
    exp = seen["placed"]["ShoppingCart"][2]
    assert abs(exp - (spawn - rules.FLOOR_SPAWN_CLEAR_M)) < 1e-9
    assert analyze(p, {"ShoppingCart"}, {"ShoppingCart": [0, 0, exp]})["ok"]


def test_robot_spawn_z_above_raised_floor(tmp_path):
    # 12-01: the robot spawned at z 0 on scanned floor up to 3 cm higher was kicked at t=0
    from pxr import Gf
    st = Usd.Stage.CreateNew(str(tmp_path / "s.usda"))
    UsdGeom.Xform.Define(st, "/World")
    for name, z, x0 in (("hi", 0.02, 0.0), ("lo", -0.01, 10.0)):
        m = UsdGeom.Mesh.Define(st, f"/World/{name}")
        m.CreatePointsAttr([Gf.Vec3f(x0 - 2, -2, z), Gf.Vec3f(x0 + 2, -2, z), Gf.Vec3f(x0 + 2, 2, z), Gf.Vec3f(x0 - 2, 2, z)])
        m.CreateFaceVertexCountsAttr([4]); m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    st.Save()
    genie_task._FLOOR_MESH.clear()
    u = str(tmp_path / "s.usda")
    assert abs(genie_task.robot_spawn_z(u, (0.0, 0.0, 30.0)) - (0.02 + genie_task.ROBOT_SPAWN_CLEAR_M)) < 1e-6
    assert genie_task.robot_spawn_z(u, (10.0, 0.0, 0.0)) == 0.0            # lower floor: genie's default
    assert genie_task.robot_spawn_z(None, (0.0, 0.0, 0.0)) == 0.0
