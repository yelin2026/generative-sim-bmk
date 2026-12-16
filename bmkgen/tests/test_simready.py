"""bmkgen/simready.py: SimReady asset library entries -> bmkgen inputs (sidecars, floor-aligned scene, genie wrapper)"""
import json
import types
import zipfile

import numpy as np
import pytest

from bmkgen import provided, simready


def _desc(**kw):
    return {"description": kw}


@pytest.mark.parametrize("desc,cat", [
    ({"name_en": "Coca-Cola Classic 300 mL Bottle", "category": "beverage", "name_zh": "可口可乐经典 300 mL 瓶"}, "bottle"),
    ({"name_en": "Microwave Oven", "category": "appliance", "aliases": ["微波炉", "microwave"]}, "microwave"),
    ({"name_en": "Pantry Three-Door Refrigerator", "category": "appliances"}, "fridge"),
    ({"name_en": "Mini Fridge with Opening Door", "category": "other", "name_zh": "迷你冰箱（可开门）"}, "fridge"),
    ({"name_en": "Tray", "category": "kitchenware"}, "plate"),
    ({"name_en": "Electric Kettle with Base and Power Cord", "category": "other"}, "kettle"),
    ({"name_en": "Pepsi Nama Zero Sugar Bottle", "category": "beverage"}, "bottle"),
    ({"name_en": "Beige Office Chair", "category": "furniture"}, "other"),
    ({"name_zh": "苹果", "category": "food"}, "fruit"),
])
def test_category_of(desc, cat):
    assert simready.category_of(desc) == cat


def test_provided_of_and_sidecar(tmp_path):
    aj = {"asset_id": "real2sim_x", "description": {"name_zh": "可口可乐经典 300 mL 瓶", "name_en": "Coca-Cola Classic 300 mL Bottle",
                                                   "category": "beverage", "aliases": ["Coke", "可乐"]},
          "physics": {"mass_kg": 0.33, "static_friction": 0.5, "dynamic_friction": 0.35, "restitution": 0.03,
                      "center_of_mass_local_m": None}, "checks": {"status": "pass"}}
    (tmp_path / "asset.json").write_text(json.dumps(aj, ensure_ascii=False))
    (tmp_path / "asset.usda").write_text("#usda 1.0\n")
    side = simready.write_object_sidecar(tmp_path)
    d = json.loads(side.read_text())
    ann = d["annotation"]
    assert ann["category"] == "bottle" and ann["name_zh"] == "可口可乐经典 300 mL 瓶"
    assert ann["aliases"] == ["coca-cola classic 300 ml bottle", "coke"]          # English only, name_en first
    assert ann["mass_kg"] == 0.33 and d["physics"]["params"]["restitution"] == 0.03 and "com" not in ann
    # bmkgen/provided.py finds it next to the entry, the project's inline section wins key by key
    got = provided.load(str(tmp_path / "asset.usda"), {"annotation": {"aliases": ["coke bottle"]}})
    assert got["annotation"]["aliases"] == ["coke bottle"] and got["annotation"]["category"] == "bottle"
    # a sidecar the user wrote by hand (no "simready" section) is not overwritten
    side.write_text(json.dumps({"annotation": {"category": "can"}}))
    simready.write_object_sidecar(tmp_path)
    assert json.loads(side.read_text())["annotation"]["category"] == "can"


def _box_tris(lo, hi):
    """12 triangles of an axis-aligned box"""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return v[np.array(f)]


def test_floor_z_slab_and_noise():
    # floor slab 6 cm thick (office hallway): the top face, not the bottom
    slab = _box_tris((-5, -5, -0.06), (5, 5, 0.0))
    table = _box_tris((0, 0, 0.7), (1, 1, 0.75))
    assert simready.floor_z(np.concatenate([slab, table])) == pytest.approx(0.0, abs=1e-6)
    # a scanned floor: noisy around -1.32 (hotel), small junk below it, a bed above
    rng = np.random.default_rng(0)
    tris = []
    for _ in range(4000):
        x, y = rng.uniform(-4, 4, 2)
        z = -1.32 + rng.normal(0, 0.004)
        tris.append([[x, y, z], [x + 0.1, y, z], [x, y + 0.1, z]])
    tris += [[[0, 0, -1.6], [0.05, 0, -1.6], [0, 0.05, -1.6]]]
    tris = np.concatenate([np.array(tris), _box_tris((0, 0, -1.32), (2, 2, -0.75))])
    assert simready.floor_z(tris) == pytest.approx(-1.32, abs=0.006)


def test_support_proxies():
    def patch(name, x0, y0, x1, y1, z):
        return {"prim": name, "xy": np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), "z_lo": z - 0.01, "z_hi": z}
    pats = [patch("/World/A", 0.0, 0.0, 0.3, 0.5, 0.82), patch("/World/B", 0.6, 0.05, 0.9, 0.55, 0.83),
            patch("/World/C", 1.2, 0.0, 1.5, 0.4, 0.81), patch("/World/Far", 5.0, 5.0, 5.3, 5.3, 0.82),
            patch("/World/Low", 0.4, 0.1, 0.5, 0.2, 0.40)]
    px = simready.support_proxies(pats, 0.0)
    assert len(px) == 1 and px[0]["patches"] == ["/World/A", "/World/B", "/World/C"]
    p = px[0]
    assert p["z_lo"] == 0.0 and p["z_hi"] == pytest.approx(0.80 - simready.PATCH_PROXY_GAP_M)
    assert sorted(2 * np.array(p["half"])) == pytest.approx([0.55, 1.5], abs=0.01)
    assert p["center"] == pytest.approx([0.75, 0.275], abs=0.01)


SCENE = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{
    def Mesh "Floor" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"])
    {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-3, -3, -1), (3, -3, -1), (3, 3, -1), (-3, 3, -1)]
    }
    def Mesh "PatchA" (prepend apiSchemas = ["PhysicsCollisionAPI"])
    {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0, 0, -0.2), (0.3, 0, -0.2), (0.3, 0.4, -0.2), (0, 0.4, -0.2)]
    }
    def Mesh "PatchB" (prepend apiSchemas = ["PhysicsCollisionAPI"])
    {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0.6, 0, -0.2), (0.9, 0, -0.2), (0.9, 0.4, -0.2), (0.6, 0.4, -0.2)]
    }
    def Xform "Objects"
    {
        def Xform "Bottle"
        {
            def Xform "Model"
            {
                def Xform "Links"
                {
                    def Xform "body" (prepend apiSchemas = ["PhysicsRigidBodyAPI"])
                    {
                    }
                    def Xform "door" (prepend apiSchemas = ["PhysicsRigidBodyAPI"])
                    {
                    }
                }
            }
        }
    }
}
"""


def test_import_scene(tmp_path):
    pxr = pytest.importorskip("pxr")
    e = tmp_path / "scenes" / "x" / "room"
    (e / "objects" / "bottle").mkdir(parents=True)
    (e / "scene.usda").write_text(SCENE)
    (e / "scene.json").write_text(json.dumps({"scene_id": "room_001", "entrypoint": "scene.usda",
                                              "description": {"name_zh": "房间", "name_en": "Room"}}))
    (e / "objects.json").write_text(json.dumps({"objects": [{"asset_id": "bottle", "name_zh": "瓶子", "entrypoint": "objects/bottle/asset.usda",
                                                             "instance_paths": ["/World/Objects/Bottle/Model"], "asset_json": "objects/bottle/asset.json"}]}))
    (e / "objects" / "bottle" / "asset.json").write_text(json.dumps({"description": {"name_en": "Water Bottle", "category": "food"},
                                                                     "physics": {"mass_kg": 0.5}}))
    info = simready.import_entry(e)
    assert info["kind"] == "scene" and info["floor_z_source"] == pytest.approx(-1.0) and info["dz"] == pytest.approx(1.0)
    assert info["objects"][0]["prim"] == "/World/Objects/Bottle" and info["objects"][0]["category"] == "bottle"
    assert (e / "objects" / "bottle" / simready.SIDECAR).exists()
    assert info["rigid_bodies"] == ["/World/Objects/Bottle/Model/Links/body", "/World/Objects/Bottle/Model/Links/door"]
    # one prim spec per path (several bodies: a repeated `over "World"` block is a parse error in Isaac's strict parser)
    from pxr import Sdf
    txt = (e / "bmk" / "genie_g2" / "background.usda").read_text()
    assert txt.count('over "World"') == 1 and Sdf.Layer.OpenAsAnonymous(str(e / "bmk" / "genie_g2" / "background.usda"))
    assert len(info["support_proxies"]) == 1
    from pxr import Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.Open(str(e / "bmk" / "genie_g2" / "background.usda"))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "guide"])
    fl = cache.ComputeWorldBound(st.GetPrimAtPath("/World/Floor")).ComputeAlignedRange()
    assert fl.GetMax()[2] == pytest.approx(0.0, abs=1e-6)                       # floor moved to z = 0
    body = st.GetPrimAtPath("/World/Objects/Bottle/Model/Links/body")
    assert body.GetAttribute("physxContactReport:threshold").Get() == 0          # contact report pre-applied
    assert "PhysxContactReportAPI" in str(body.GetMetadata("apiSchemas"))
    box = st.GetPrimAtPath("/World/BmkSupportProxy/Furniture_00")
    assert box and box.HasAPI(UsdPhysics.CollisionAPI) and box.GetTypeName() == "Mesh"
    r = cache.ComputeWorldBound(box).ComputeAlignedRange()
    assert r.GetMin()[2] == pytest.approx(0.0, abs=1e-4) and r.GetMax()[2] == pytest.approx(0.8 - simready.PATCH_PROXY_GAP_M, abs=1e-4)


def test_unpack_layout_and_unsafe(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("asset.usda", "#usda 1.0\n")
        f.writestr("asset.json", "{}")
    out = simready.unpack(z, tmp_path / "lib", "objects/real2sim/abc/asset.usda")
    assert out == tmp_path / "lib" / "objects" / "real2sim" / "abc" and (out / "asset.usda").exists()
    bad = tmp_path / "b.zip"
    with zipfile.ZipFile(bad, "w") as f:
        f.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        simready.unpack(bad, tmp_path / "lib", "objects/x/asset.usda")


ART_SCENE = """#usda 1.0
(
    defaultPrim = "World"
)
def Xform "World"
{
    def Xform "Objects"
    {
        def Xform "Chair"
        {
            def Xform "Model"
            {
                def Scope "Links"
                {
                    def Xform "base" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsArticulationRootAPI"])
                    {
                    }
                    def Xform "seat" (prepend apiSchemas = ["PhysicsRigidBodyAPI"])
                    {
                    }
                }
                def Scope "Joints"
                {
                    def PhysicsRevoluteJoint "swivel"
                    {
                        rel physics:body0 = </World/Objects/Chair/Model/Links/base>
                        rel physics:body1 = </World/Objects/Chair/Model/Links/seat>
                    }
                }
            }
        }
        def Xform "Stool" (prepend apiSchemas = ["PhysicsRigidBodyAPI"])
        {
        }
    }
}
"""


def test_freeze_props_articulated(tmp_path):
    """scene.freeze_props: a prop articulation (root API on a link) becomes static furniture: root API removed, joints
    off, links kinematic (SimReady hotel office chair 12-08)"""
    pytest.importorskip("pxr")
    from pxr import Sdf
    from bmkgen import genie_task
    (tmp_path / "bg.usda").write_text(ART_SCENE)

    class P:
        path_map = [(str(tmp_path), "/geniesim_assets")]
        name = "t"

    class C:
        p = P()
        out = tmp_path / "out"
    assert genie_task.scene_props(C(), "bg.usda") == ["/World/Objects/Stool"]
    art = genie_task.scene_prop_arts(C(), "bg.usda")
    assert art == {"roots": ["/World/Objects/Chair/Model/Links/base"], "joints": ["/World/Objects/Chair/Model/Joints/swivel"],
                   "links": ["/World/Objects/Chair/Model/Links/base", "/World/Objects/Chair/Model/Links/seat"]}
    rel = genie_task.write_wrapper(C(), "w", "bg.usda", [], ["/World/Objects/Stool"], [], art)
    lay = Sdf.Layer.FindOrOpen(str(tmp_path / rel))
    assert lay.GetPrimAtPath("/World/Objects/Chair/Model/Joints/swivel").attributes["physics:jointEnabled"].default is False
    assert lay.GetPrimAtPath("/World/Objects/Chair/Model/Links/seat").attributes["physics:kinematicEnabled"].default is True
    from pxr import Usd, UsdPhysics
    st = Usd.Stage.Open(str(tmp_path / rel))
    assert not st.GetPrimAtPath("/World/Objects/Chair/Model/Links/base").HasAPI(UsdPhysics.ArticulationRootAPI)
    assert lay.GetPrimAtPath("/World/Objects/Stool").attributes["physics:kinematicEnabled"].default is True


def test_flat_plates(tmp_path):
    """scene.flat_supports: one plate per table / counter at plane + offset, minus the footprints of the scene objects on
    it; objects on the surface would start on the plate (hotel round table 12-09: the bottle rocked on 3 tilted facets)"""
    pytest.importorskip("pxr")
    pytest.importorskip("shapely")
    from bmkgen import genie_task, rules
    from bmkgen.schema import SceneMeta, Surface
    art = tmp_path / "artifacts"
    (art / "s2_scene").mkdir(parents=True)
    sq = [[0, 0], [1, 0], [1, 0.6], [0, 0.6]]
    (art / "s2_scene" / "scene_extra.json").write_text(json.dumps({
        "surfaces": {"desk": {"plane": [0.0, 0.01, 0.75]}, "shelf_a": {"plane": [0, 0, 1.2]}},
        "objects": {"/World/Objects/Kettle": {"support": "desk", "bbox_lo": [0.1, 0.1, 0.75], "bbox_hi": [0.3, 0.3, 1.0]}}}))
    meta = SceneMeta(scene_id="s", scene_usd="", collision_usd="", floor_z=0.0)
    meta.surfaces = [Surface("desk", 0.75, sq, sq, "table", "code"), Surface("shelf_a", 1.2, sq, sq, "shelf", "code")]

    class C:
        art = tmp_path / "artifacts"
        p = types.SimpleNamespace(scene={"flat_supports": True})
    pl = genie_task.flat_plates(C(), meta, [])
    assert [p["name"] for p in pl] == ["desk"]                       # shelves get no plate
    poly = pl[0]["poly"]
    assert not poly.contains(__import__("shapely.geometry", fromlist=["Point"]).Point(0.2, 0.2))   # kettle footprint cut out
    assert poly.area == pytest.approx((1 - 2 * rules.FLAT_SUPPORT_INSET_M) * (0.6 - 2 * rules.FLAT_SUPPORT_INSET_M) - 0.22 * 0.22, abs=0.01)
    P, Cn, I = genie_task.plate_mesh(poly, pl[0]["plane"], pl[0]["offset"], rules.FLAT_SUPPORT_THICK_M)
    z = np.array(P)[:, 2]
    top = 0.75 + 0.01 * np.array(P)[:, 1] + rules.FLAT_SUPPORT_OFFSET_M
    assert np.all(np.isclose(z, top) | np.isclose(z, top - rules.FLAT_SUPPORT_THICK_M))
    assert sum(Cn) == len(I) and max(I) < len(P)
    pl2 = genie_task.flat_plates(C(), meta, ["/World/Objects/Kettle"])  # a moved scene object leaves no hole
    assert pl2[0]["poly"].area > poly.area
    C.p = types.SimpleNamespace(scene={"flat_supports": ["counter"]})   # named surfaces only: the desk is flat already
    assert genie_task.flat_plates(C(), meta, []) == []


def test_screen_cleanup():
    """splat_prune: a flat dark opaque rectangle (TV) gets a black cover panel on its room side; a framed picture
    (mostly colourful in its plane) does not (hotel guest room TV 12-09)"""
    rng = np.random.default_rng(1)

    def plane(n, cx, cy, cz, w, h, dy=0.0):
        return np.c_[cx + rng.uniform(-w / 2, w / 2, n), np.full(n, cy + dy) + rng.normal(0, 0.003, n), cz + rng.uniform(-h / 2, h / 2, n)]
    tv = plane(4000, 0, -1.7, 1.3, 1.6, 0.9)
    refl = plane(800, 0, -1.7, 1.3, 1.2, 0.6, dy=-0.15)          # reflection behind the screen
    room = np.c_[rng.uniform(-1, 1, 3000), rng.uniform(-1.6, 1.0, 3000), rng.uniform(0, 2, 3000)]   # in front (room side)
    pic_dark = plane(800, 3, 1.8, 1.8, 0.6, 0.45)
    pic_col = plane(3200, 3, 1.8, 1.8, 0.6, 0.45)
    P = np.concatenate([tv, refl, room, pic_dark, pic_col])
    lum = np.concatenate([np.full(4000, 0.03), np.full(800, 0.8), np.full(3000, 0.6), np.full(800, 0.03), np.full(3200, 0.5)])
    op = np.full(len(P), 0.9)
    scr = simready._screens(P, lum, op, log=lambda *a: None)
    assert len(scr) == 1 and abs(scr[0]["centre"][1] + 1.7) < 0.02     # the TV, not the picture
    sh = ((lum - 0.5) / 0.2820948)[:, None].repeat(3, 1)

    class Attr:
        def __init__(self, v):
            self.v = v

        def Get(self):
            return self.v

    class G:                                       # a minimal ParticleField prim
        def __init__(self):
            self.a = {"positions": P, "opacities": op, "radiance:sphericalHarmonicsCoefficients": sh,
                      "radiance:sphericalHarmonicsDegree": 0}

        def GetTypeName(self):
            return "ParticleField3DGaussianSplat"

        def GetAttribute(self, n):
            return Attr(self.a[n])

        def GetPath(self):
            return "/World/G"

    class St:
        def Traverse(self):
            return [G()]
    import unittest.mock as um
    with um.patch("pxr.UsdGeom.Xformable") as X:
        X.return_value.ComputeLocalToWorldTransform.return_value = np.eye(4)
        res = simready.splat_prune(St(), 0.0, log=lambda *a: None)
    assert len(res["screens"]) == 1
    sc = res["screens"][0]
    assert sc["normal"][1] > 0.9                                # facing the room (+y), not the reflection behind
    assert sc["size_m"][0] == pytest.approx(1.6, abs=0.08) and sc["size_m"][1] == pytest.approx(0.9, abs=0.06)
    pytest.importorskip("pxr")
    f = __import__("pathlib").Path(__import__("tempfile").mkdtemp()) / "covers.usda"
    simready._write_prune_layer(f, res, np.eye(4).tolist())
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(str(f))
    m = st.GetPrimAtPath("/World/BmkScreenCovers/Screen_00")
    pts = np.array(UsdGeom.Mesh(m).GetPointsAttr().Get())
    assert pts[:, 1].mean() == pytest.approx(-1.7 + simready.SCREEN_COVER_OFFSET_M, abs=0.01)   # just in front of the screen
    assert not m.HasAPI(__import__("pxr").UsdPhysics.CollisionAPI)                               # visual only


def test_keep_sig_follows_scene(tmp_path):
    """accept keep: a layout that passed in another scene (12-09: table plates added) is not kept"""
    from bmkgen import accept
    root = tmp_path / "assets"
    out = root / "bmkgen_out" / "p"
    (out / "artifacts" / "s5_layout" / "t").mkdir(parents=True)
    (out / "artifacts" / "s5_layout" / "t" / "L0.json").write_text(json.dumps({"task_id": "t", "robot_xy": [0, 0]}))
    (out / "scenes").mkdir()
    sc = out / "scenes" / "x_l0.usda"
    sc.write_text("#usda 1.0\n")
    e = {"task_id": "t", "layout": "L0", "template": "place_on", "scene_usd": "bmkgen_out/p/scenes/x_l0.usda",
         "objects": [{"name": "Coke", "xyz": [0, 0, 0.75]}]}
    s0 = accept.layout_sig(out, e)
    sc.write_text("#usda 1.0\ndef Mesh \"Plate\" {}\n")
    s1 = accept.layout_sig(out, e)
    e2 = dict(e, objects=[{"name": "Coke", "xyz": [0, 0, 0.757]}])
    assert s0 != s1 != accept.layout_sig(out, e2) and s1 == accept.layout_sig(out, dict(e))


def test_plates_under_shifted_world(tmp_path):
    """plates are world coordinates; a scene whose /World is translated (real2sim floor shift) must not move them
    (12-09: the hotel plates floated 1.32 m above the tables)"""
    pytest.importorskip("pxr")
    from shapely.geometry import box
    from pxr import Usd, UsdGeom
    from bmkgen import genie_task
    (tmp_path / "bg.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World"\n{\n'
                                      '    double3 xformOp:translate = (0, 0, 1.5)\n    uniform token[] xformOpOrder = ["xformOp:translate"]\n}\n')

    class P:
        path_map = [(str(tmp_path), "/geniesim_assets")]
        name = "t"

    class C:
        p = P()
        out = tmp_path / "out"
    pl = [{"name": "desk", "poly": box(0, 0, 1, 0.5), "plane": [0.0, 0.0, 0.75], "offset": 0.007}]
    rel = genie_task.write_wrapper(C(), "w", "bg.usda", [], [], [], {}, pl)
    f = tmp_path / rel
    f.write_text(f.read_text().replace("/geniesim_assets", str(tmp_path)))
    st = Usd.Stage.Open(str(f))
    r = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"]).ComputeWorldBound(
        st.GetPrimAtPath("/World/BmkFlatSupports/desk")).ComputeAlignedRange()
    assert r.GetMax()[2] == pytest.approx(0.757, abs=1e-4)


def test_eval_one_command(tmp_path, monkeypatch):
    """bmkgen.cli eval: package -> install (once) -> bmk.sh run with the package's MANIFEST, run id recorded; --report
    takes the last run without an id"""
    import argparse
    import subprocess
    from bmkgen import eval_bmk
    out, repo = tmp_path / "out", tmp_path / "evaluate_sim_bmk"
    (out / "eval_package").mkdir(parents=True)
    (repo / "tools").mkdir(parents=True)
    (repo / "tools" / "bmk.sh").write_text("")
    man = "configs/bmkgen/proj_g2m/manifest.json"
    (out / "eval_package" / "BMK_PACKAGE.json").write_text(json.dumps({"project": "proj_g2m", "manifest": man, "tasks": 1, "layouts": 5}))

    class P:
        name = "proj_g2m"
    monkeypatch.setattr(eval_bmk, "_project", lambda path: (P(), out, repo))
    inst = []

    def fake_install(project, info, log=print):
        inst.append(info["dir"])
        (repo / man).parent.mkdir(parents=True, exist_ok=True)
        (repo / man).write_text("[]")
        return 0
    monkeypatch.setattr("bmkgen.export_eval.install_local", fake_install)
    calls = []

    def fake_run(cmd, cwd=None, env=None, **kw):
        calls.append((cmd, env.get("MANIFEST"), env.get("POLICY")))
        return subprocess.CompletedProcess(cmd, 0, stdout="starting...\n20261209_150000_x\n", stderr="")
    monkeypatch.setattr(eval_bmk.subprocess, "run", fake_run)
    ap = argparse.ArgumentParser()
    eval_bmk.add_parser(ap.add_subparsers(dest="cmd"))
    assert eval_bmk.run(ap.parse_args(["eval", "p.yaml", "--policy", "idle"])) == 0
    assert calls[-1][0][2] == "run" and calls[-1][1] == man and calls[-1][2] == "idle"
    runs = json.loads((out / "eval_runs.json").read_text())
    assert runs[-1]["run_id"] == "20261209_150000_x" and runs[-1]["manifest"] == man
    assert eval_bmk.run(ap.parse_args(["eval", "p.yaml"])) == 0
    assert len(inst) == 1                                   # same package: not installed twice
    assert eval_bmk.run(ap.parse_args(["eval", "p.yaml", "--report"])) == 0
    assert calls[-1][0][2:] == ["report", "proj_g2m", "20261209_150000_x"] and calls[-1][1] == man


def test_flat_supports_by_name():
    """scene.flat_supports: a list names the surfaces that need a plate (hotel room of 12-16: two tops are flat already)"""
    from bmkgen import rules
    assert rules.flat_support(True, "desk") and not rules.flat_support(None, "desk") and not rules.flat_support(False, "desk")
    assert rules.flat_support(["desk"], "desk") and not rules.flat_support(["desk"], "counter")
