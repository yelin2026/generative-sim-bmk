"""s0_ingest: 资产接入与规范化

Input : project.assets[i] = {id, path, meta?}  (path: .usd/.usda/.usdc/.obj/.glb/.gltf/.stl/.ply/.fbx, or a directory)
Output: artifacts/s0_ingest/<id>/asset.usda (normalized), artifacts/s0_ingest/<id>/meta.json (AssetMeta, partial)
Per field: provided -> code -> llm -> review
  format      : non-USD mesh -> USD via trimesh+pxr (code). fbx needs the Isaac asset converter (isaac stage) or review
  up axis/unit: read stage metadata (provided); else infer from bbox + LLM look at 3 renders (llm) -> review if unsure
  origin      : keep provided; else bbox centre, record bottom_offset_m (code)
  collider    : provided physics collider kept; else convex hull, or boxes fitted to walls for cavity objects (rules.COLLIDER_*)
  mass/COM    : provided kept; else left empty here and filled by s1 once the category is known
  friction    : provided physics material kept; else filled by s1 (material from category)
  articulation: joints read from USD physics (provided); a mesh with separate door/lid parts -> review (no auto-rigging)
Checks: mass <= MAX_DYNAMIC_MASS_KG, collider not filling a cavity, watertight-ish volume

Normalized USD layout: a provided USD is *referenced* (relative path, so host and container both resolve it), never
rewritten. The root prim /<id> has an identity transform (= the object frame; placements override it) and is the
rigid body (RigidBodyAPI + MassAPI, provided mass copied up). Its child /<id>/src references the source rigid-body prim
(or the default prim for articulated assets) with one xformOp:transform = source world transform @ (Y-up -> Z-up,
units -> metres); the source body's own RigidBodyAPI/MassAPI are removed by override (no nested bodies). Only overrides
are added: collider approximation, box colliders for cavity objects (/<id>/bmkgen_colliders), hinge friction.
"""
from __future__ import annotations

import math
import os
import re
import traceback
from pathlib import Path

import numpy as np

from .. import geom, rules
from .. import provided as _provided_mod
from ..schema import AssetMeta, Joint

needs_isaac = False
PROJECT_KEYS: list = ["assets"]
PROVIDED = (("asset", "normalized"),)   # bmkgen/provided.py
CODE_DEPS: list = ["geom.py"]
ARTICULATED_SUPPORTED = ("microwave", "cabinet", "fridge", "refrigerator", "washer", "door") + rules.TWIST_ART_KEYS   # 12-09: fridge / washer / door = vertical-hinge doors (open_articulated)
HANDLE_RE = re.compile(r"handle|pull|knob|grip", re.I)
APPROX_MAP = {"convexHull": "convex_hull", "convexDecomposition": "convex_decomposition", "none": "mesh",
              "boundingCube": "boxes", "boundingSphere": "sphere", "meshSimplification": "mesh", "sdf": "sdf"}


def provided(ctx) -> bool:
    return False


def run(ctx) -> dict:
    res = {"ok": True, "assets": {}, "failed": []}
    for a in ctx.p.assets:
        aid = a["id"]
        try:
            if a.get("cloth"):         # FEM towel (bmkgen/cloth.py): the asset is made by code, rebuilt when outdated
                from .. import cloth
                if cloth.ensure_asset(ctx.local(a["cloth"]["usd"]), ctx.local(a["path"]), a["cloth"].get("spec")):
                    ctx.log(f"[s0_ingest] {aid}: towel asset (re)built (bmkgen/cloth.py ensure_asset v{cloth.ASSET_VERSION})")
            if a.get("pose"):          # posed person (bmkgen/human_pose.py): made by code from the stood-up mannequin
                from .. import human_pose
                spec = dict(a["pose"])
                spec["from"] = ctx.local(spec["from"])
                if human_pose.ensure(ctx.local(a["path"]), spec):
                    ctx.log(f"[s0_ingest] {aid}: posed person (re)built (bmkgen/human_pose.py v{human_pose.POSE_VERSION})")
            m = ingest_one(ctx, a)
            res["assets"][aid] = {"size_m": [round(x, 4) for x in m.size_m], "mass_kg": round(m.mass_kg, 3),
                                  "collider": m.collider, "articulated": m.articulated}
            ctx.log(f"[s0_ingest] {aid}: size {res['assets'][aid]['size_m']} mass {m.mass_kg:.3f} collider {m.collider}"
                    f"{' joints ' + ','.join(j.name for j in m.joints) if m.joints else ''}")
        except Exception as e:
            ctx.log(f"[s0_ingest] {aid} FAILED: {type(e).__name__}: {e}")
            ctx.review.add(f"s0.{aid}.ingest_failed", "s0_ingest", f"asset {aid} could not be ingested: {type(e).__name__}: {e}",
                           evidence={"path": a.get("path"), "trace": traceback.format_exc()[-1500:]}, source="code",
                           blocking=True)
            res["failed"].append(aid)
    return res


# ----------------------------------------------------------------------------- one asset
def ingest_one(ctx, a: dict) -> AssetMeta:
    aid = a["id"]
    norm = _provided_mod.asset(ctx, a).get("normalized") or {}
    given_usd = norm.get("usd")
    src = Path(ctx.local(given_usd)) if given_usd else geom.main_file(ctx.local(a["path"]))
    d = ctx.path("s0_ingest", aid, "asset.usda").parent
    ext = src.suffix.lower()
    if ext in geom.USD_EXTS:
        meta = _ingest_usd(ctx, aid, src, d)
    elif ext in geom.MESH_EXTS:
        meta = _ingest_mesh(ctx, aid, src, d)
    else:
        raise ValueError(f"unsupported format {ext} (fbx needs the Isaac asset converter)")
    if given_usd:                                       # already normalized: used as is (no wrapper, no colliders)
        meta.usd = str(src)
        meta.source["usd"] = "provided"
        meta.notes.append("normalized USD provided: used as is; fields not provided were read from it")
    fields = {k: v for k, v in norm.items() if k != "usd" and k in AssetMeta.__dataclass_fields__}
    if fields:                                          # provided fields win (sidecar / project `provided` / `meta`)
        src_map = dict(meta.source)
        meta = AssetMeta.from_dict({**meta.to_dict(), **fields})
        meta.source = {**src_map, **{k: "provided" for k in fields}}
        if "mass_kg" in fields:
            meta.notes = [n for n in meta.notes if n != rules.USD_MASS_NOTE]   # given in the project / sidecar: trusted
        if "static_friction" in fields:
            meta.notes = [n for n in meta.notes if n != rules.USD_MU_NOTE]
    if meta.mass_kg > rules.MAX_DYNAMIC_MASS_KG and not meta.articulated:
        meta.notes.append(f"authored mass {meta.mass_kg:.1f} kg > {rules.MAX_DYNAMIC_MASS_KG} kg (s1 replaces it)")
        ctx.review.add(f"s0.{aid}.mass_too_high", "s0_ingest",
                       f"{aid}: authored mass {meta.mass_kg:.1f} kg exceeds MAX_DYNAMIC_MASS_KG; s1 proposes volume x density",
                       proposed=None, source="provided", evidence={"mass_kg": meta.mass_kg})
        meta.source["mass_kg"] = "provided_flagged"
    meta.save(d / "meta.json")
    return meta


def _relref(target: Path, layer_dir: Path) -> str:
    r = os.path.relpath(str(Path(target).resolve()), str(Path(layer_dir).resolve()))
    return r if r.startswith(".") else "./" + r


def _new_stage(path: Path, name: str):
    from pxr import Usd, UsdGeom
    if path.exists():
        path.unlink()
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, f"/{name}").GetPrim()
    st.SetDefaultPrim(root)
    return st, root


def _set_xform(prim, M):
    from pxr import UsdGeom
    x = UsdGeom.Xformable(prim)
    op = x.AddTransformOp(opSuffix="bmkgen") if not prim.HasAttribute("xformOp:transform:bmkgen") else \
        UsdGeom.XformOp(prim.GetAttribute("xformOp:transform:bmkgen"))
    op.Set(geom.np2gf(M))
    x.SetXformOpOrder([op])


def _bake_scale(st, child, sst, rsrc, sc: float) -> int:
    """Scale the referenced subtree by writing the factor into the geometry, not into a transform.

    A `xformOp:scale` (or a transform op that carries one) on the object root is honoured by USD but NOT by the
    sim: Isaac loaded a 3.2x bar at its original 6 cm and the oracle kept laying it down between the piers
    (12-12 ST-3; three runs, each with the raw size in the hook's AABB and in the resting centre height).
    `pxr`-side checks all passed, which is why this went unnoticed - geom.prim_mesh reads the composed stage.
    So bake: multiply every gprim's points / sizes and every descendant translation by `sc`, as `over` prims on
    top of the reference. The root's own transform is left alone: it lives in the matrix the caller sets on
    `child`, and scaling the subtree's local coordinates is exactly `M @ diag(sc)` without the scale op.
    """
    from pxr import Gf, Usd, UsdGeom
    base, cp, n = rsrc.GetPath(), child.GetPath(), 0

    def _v3(v):
        return type(v)(v[0] * sc, v[1] * sc, v[2] * sc)

    for prim in Usd.PrimRange(rsrc):
        rel = prim.GetPath().MakeRelativePath(base)
        over = child if prim == rsrc else st.OverridePrim(cp.AppendPath(rel))
        hit = False
        for attr in ("points", "extent"):                        # Mesh / Points / BasisCurves / any boundable
            a = prim.GetAttribute(attr)
            v = a.Get() if a and a.HasAuthoredValue() else None
            if v is not None:
                over.CreateAttribute(attr, a.GetTypeName()).Set(type(v)([_v3(p) for p in v]))
                hit = True
        for attr in ("size", "radius", "height", "widths"):      # Cube / Sphere / Cylinder / Cone / Capsule
            a = prim.GetAttribute(attr)
            v = a.Get() if a and a.HasAuthoredValue() else None
            if v is None:
                continue
            over.CreateAttribute(attr, a.GetTypeName()).Set(
                type(v)([x * sc for x in v]) if hasattr(v, "__len__") else v * sc)
            hit = True
        if prim != rsrc:                                         # the root's ops are replaced by the caller's M
            x = UsdGeom.Xformable(prim)
            for op in (x.GetOrderedXformOps() if x else []):
                v, nm = op.Get(), op.GetOpName()
                if v is None:
                    continue
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    over.CreateAttribute(nm, op.GetAttr().GetTypeName()).Set(_v3(v))
                    hit = True
                elif op.GetOpType() == UsdGeom.XformOp.TypeTransform:
                    m = Gf.Matrix4d(v)
                    m.SetTranslateOnly(Gf.Vec3d(*[c * sc for c in m.ExtractTranslation()]))
                    over.CreateAttribute(nm, op.GetAttr().GetTypeName()).Set(m)
                    hit = True
        n += bool(hit)
    return n


def _ingest_usd(ctx, aid, src: Path, d: Path) -> AssetMeta:
    from pxr import Gf, UsdPhysics, UsdGeom
    sst = geom.open_stage(src)
    up, mpu = geom.stage_axes(sst)
    N = geom.norm_matrix(up, mpu)
    dp = sst.GetDefaultPrim() or next(iter(sst.GetPseudoRoot().GetChildren()), None)
    if dp is None:
        raise ValueError("USD has no root prim")
    joints = [p for p in sst.Traverse() if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)]
    art_roots = [p for p in sst.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    bodies = [p for p in sst.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    notes = []
    omnigibson = _is_omnigibson(sst)
    if omnigibson:      # BEHAVIOR-1K: meta__* links (fillable volume, toggle button ...) are virtual bodies on fixed joints
        meta_b = [b for b in bodies if b.GetName().startswith(rules.OMNIGIBSON_META_LINK_PREFIX)]
        if meta_b:
            notes.append(f"OmniGibson asset: {len(meta_b)} meta link(s) ignored ({', '.join(b.GetName() for b in meta_b)})")
        bodies = [b for b in bodies if b not in meta_b]
        if not joints and len(bodies) == 1:
            art_roots = []      # an articulation root only because of the meta links' fixed joints
    articulated = bool(joints or art_roots)
    # project asset `rigid: true` (12-09 sr33): a small rigged part (iron dial / steam button, basket handles) is not the
    # task's subject -> one rigid body: the source's links lose RigidBodyAPI / MassAPI / ArticulationRootAPI, its joints
    # are deactivated, the colliders of every link become the wrapper root's compound collider (visuals unchanged)
    entry = next((a for a in (getattr(ctx.p, "assets", None) or []) if a.get("id") == aid), {})
    rigidify = bool(entry.get("rigid")) and (articulated or len(bodies) > 1)
    if rigidify:
        notes.append(f"rigid: true: {len(bodies)} bodies / {len(joints)} joints merged into one rigid body")
        articulated, bodies = False, bodies[:1]
        rsrc = dp
    elif articulated or len(bodies) != 1:
        rsrc = dp
        if not articulated and len(bodies) > 1:
            notes.append(f"{len(bodies)} rigid bodies but no joints")
            ctx.review.add(f"s0.{aid}.multi_body", "s0_ingest", f"{aid}: {len(bodies)} rigid bodies and no joints "
                           "(unrigged multi-part asset?) - confirm or rig it", source="code",
                           evidence={"bodies": [str(b.GetPath()) for b in bodies]})
    else:
        rsrc = bodies[0]
    xc = UsdGeom.XformCache()
    M = geom.gf2np(xc.GetLocalToWorldTransform(rsrc)) @ N
    sc = float(entry.get("scale") or 1.0)
    name = geom.safe_name(aid)
    out = d / "asset.usda"
    st, root = _new_stage(out, name)
    child = st.DefinePrim(root.GetPath().AppendChild("src"))
    child.GetReferences().AddReference(_relref(src, d), rsrc.GetPath())
    _set_xform(child, M)
    if abs(sc - 1.0) > 1e-9:     # project asset `scale` (12-10 fine nest: BEHAVIOR mixing bowls 29 cm -> 22 cm, a desk fit)
        lo0, hi0 = geom.prim_mesh(st, root.GetPath()).bounds
        n = _bake_scale(st, child, sst, rsrc, sc)
        lo1, hi1 = geom.prim_mesh(st, root.GetPath()).bounds
        got = (np.asarray(hi1) - np.asarray(lo1)) / np.maximum(np.asarray(hi0) - np.asarray(lo0), 1e-9)
        if np.abs(got - sc).max() > 0.01 * sc:   # instanced or procedural geometry the overrides cannot reach
            raise ValueError(f"scale {sc:g}: baking reached only {np.round(got, 3).tolist()} of the geometry "
                             "(instanceable prims?) - scale the asset on disk instead")
        notes.append(f"scale {sc:g} (project asset scale) baked into {n} prim(s)")
    nmat = carry_materials(st, child, sst, rsrc, _relref(src, d))
    if nmat:
        notes.append(f"{nmat} visual material binding(s) outside {rsrc.GetName()} re-pointed to the referenced materials")
    from .. import omnigibson_mdl
    if omnigibson_mdl.ensure(str(src)):          # BEHAVIOR-1K materials: OmniGibson's MDL module next to the asset
        notes.append("OmniGibson MDL modules copied next to the source asset (bmkgen/omnigibson_mdl.py)")
    meta = AssetMeta(asset_id=aid, src=str(src), usd=str(out), articulated=articulated, notes=notes)
    meta.source.update(up_axis="provided", units="provided", format="provided")
    if up != "Z" or abs(mpu - 1) > 1e-9:
        notes.append(f"source up {up}, {mpu} m/unit -> normalized to Z-up metres")
    vis = geom.prim_mesh(st, root.GetPath())
    if len(vis.faces) == 0:
        raise ValueError("no visible geometry under the root prim")
    _shape_fields(meta, vis)

    if articulated:
        _articulation(ctx, st, root, meta, vis)
    else:
        # the root is the rigid body; the referenced source body loses its own RigidBodyAPI/MassAPI (no nesting)
        UsdPhysics.RigidBodyAPI.Apply(root)
        UsdPhysics.MassAPI.Apply(root)
        meta.source["rigid_body"] = "provided" if child.HasAPI(UsdPhysics.RigidBodyAPI) else "code"
        if child.HasAPI(UsdPhysics.MassAPI):
            ma = UsdPhysics.MassAPI(child)
            mass, com = ma.GetMassAttr().Get(), ma.GetCenterOfMassAttr().Get()
            if mass and mass > 0:
                meta.mass_kg, meta.source["mass_kg"] = float(mass), "provided"
                meta.notes.append(rules.USD_MASS_NOTE)   # authored in the asset file: s1 checks it against the estimate
                UsdPhysics.MassAPI(root).CreateMassAttr(float(mass))
            if com is not None and all(math.isfinite(c) for c in com):
                c = geom.xf([tuple(com)], M)[0]
                meta.com, meta.source["com"] = tuple(float(x) for x in c), "provided"
                UsdPhysics.MassAPI(root).CreateCenterOfMassAttr(Gf.Vec3f(*[float(x) for x in c]))
        for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI, UsdPhysics.ArticulationRootAPI):
            if child.HasAPI(api):
                child.RemoveAPI(api)
        if rigidify:
            from pxr import Usd as _Usd
            for q in _Usd.PrimRange(child):
                if q.IsA(UsdPhysics.Joint):
                    q.SetActive(False)
                    continue
                for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI, UsdPhysics.ArticulationRootAPI):
                    if q.HasAPI(api):
                        q.RemoveAPI(api)
        if omnigibson and meta.source.get("mass_kg") == "provided":
            # OmniGibson computes mass from the category density at load time; the USD keeps a placeholder (1 kg)
            meta.source["mass_kg"] = "provided_flagged"
            notes.append(f"OmniGibson placeholder mass {meta.mass_kg:.3f} kg (s1 replaces it)")
        _collider(ctx, st, root, meta, vis)
    _material(st, root, meta)
    st.GetRootLayer().Save()
    return meta


VISUAL_BINDING_PURPOSES = ("", "preview", "full")     # material:binding[:<purpose>]; physics bindings are left alone


def carry_materials(st, child, sst, rsrc, src_ref: str) -> int:
    """The wrapper references only the source's body prim (BEHAVIOR-1K: <model>/base_link), so visual material bindings
    that target materials outside it (<model>/Looks/...) are dropped by composition and the meshes render untextured
    grey (12-05 nine_liq: glass carafe / glass rendered as opaque grey solids, the liquid inside invisible). Each such
    material is referenced under <root>/SrcLooks and the bindings are re-authored on the wrapper's overs. Its shader
    asset paths (MDL modules, textures) stay authored in the source layer and resolve against it. Returns the number
    of bindings re-pointed."""
    from pxr import Usd, UsdShade
    base, looks = rsrc.GetPath(), child.GetParent().GetPath().AppendChild("SrcLooks")
    mapped, n = {}, 0
    for p in Usd.PrimRange(rsrc):
        api = UsdShade.MaterialBindingAPI(p)
        for purpose in VISUAL_BINDING_PURPOSES:
            rel = api.GetDirectBindingRel(purpose)
            tg = rel.GetTargets() if rel else []
            if not tg or tg[0].HasPrefix(base):
                continue
            m = tg[0]
            if m not in mapped:
                mp = sst.GetPrimAtPath(m)
                if not mp or not mp.IsA(UsdShade.Material):
                    continue
                name, k = m.name, 1
                while looks.AppendChild(name) in mapped.values():
                    name, k = f"{m.name}_{k}", k + 1
                dst = looks.AppendChild(name)
                st.DefinePrim(dst).GetReferences().AddReference(src_ref, m)
                mapped[m] = dst
            over = st.OverridePrim(child.GetPath().AppendPath(p.GetPath().MakeRelativePath(base)))
            UsdShade.MaterialBindingAPI.Apply(over)
            r = over.CreateRelationship(rel.GetName(), custom=False)
            r.SetTargets([mapped[m]])
            strength = rel.GetMetadata("bindMaterialAs")
            if strength:
                r.SetMetadata("bindMaterialAs", strength)
            n += 1
    return n


def _is_omnigibson(sst) -> bool:
    """BEHAVIOR-1K / OmniGibson object USD: <model>/base_link + a top-level PhysicsScene, or meta__ links"""
    dp = sst.GetDefaultPrim()
    if not dp:
        return False
    if any(c.GetName().startswith(rules.OMNIGIBSON_META_LINK_PREFIX) for c in dp.GetChildren()):
        return True
    return bool(dp.GetChild("base_link")) and any(c.GetTypeName() == "PhysicsScene" for c in sst.GetPseudoRoot().GetChildren())


def _shape_fields(meta: AssetMeta, vis):
    lo, hi = geom.bbox(vis)
    meta.size_m = tuple(float(x) for x in hi - lo)
    c = (lo + hi) / 2
    tol = 0.02 * max(meta.size_m)
    meta.origin = "center" if np.all(np.abs(c) < tol) else ("bottom" if abs(lo[2]) < tol else "provided")
    meta.bottom_offset_m = float(-lo[2])
    meta.source.update(size_m="code", origin="provided", bottom_offset_m="code")


def _collision_prims(root):
    from pxr import Usd, UsdPhysics
    return [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]


def _collider(ctx, st, root, meta: AssetMeta, vis):
    from pxr import UsdGeom, UsdPhysics
    cols = _collision_prims(root)
    cav = geom.cavity_box(vis)
    if cav is not None:
        meta.container_inner = {"lo": cav["lo"], "hi": cav["hi"]}
        meta.source["container_inner"] = "code"
    # project assets[].keep_colliders: the asset's own colliders stay as they are (fluid containers: genie's measuring
    # jug / graduated cylinder ship Wall_* boxes that hold the PBD particles; fitted boxes can leave gaps)
    keep = bool(cols) and any(x.get("keep_colliders") for x in (getattr(ctx.p, "assets", None) or []) if x.get("id") == meta.asset_id)
    if keep:
        meta.notes.append("keep_colliders: provided colliders kept (no cavity boxes)")
    # project assets[].solid_collider: one convex hull per mesh, provided colliders off, no cavity boxes (riser cartons
    # under an item, 12-08 G1 PLC-3: the open carton's thin rim boxes + the other carton's convex decomposition shoved
    # the stack 4-14 cm during the runner's 0.5 s settle and threw the cola out of the cart in 9 of 12 layouts)
    if any(x.get("solid_collider") for x in (getattr(ctx.p, "assets", None) or []) if x.get("id") == meta.asset_id):
        from pxr import Usd
        for p in cols:
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if p.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        meta.container_inner = None
        meta.source.pop("container_inner", None)
        meta.collider, meta.source["collider"] = "convex_hull", "code"
        meta.notes.append(f"solid_collider: convex hull per mesh, {len(cols)} provided colliders disabled, no cavity boxes")
        return
    if cav is not None and rules.COLLIDER_FOR_CAVITY == "boxes" and not keep:
        boxes = geom.cavity_boxes(vis, cav)
        cov = geom.box_coverage(vis, boxes)
        for p in cols:                                    # switch the provided colliders off (override only)
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
        grp = UsdGeom.Scope.Define(st, root.GetPath().AppendChild("bmkgen_colliders")).GetPrim()
        for b in boxes:
            if b.get("shape") == "sphere":                # caster under a cart (geom.cavity_boxes)
                cube = UsdGeom.Sphere.Define(st, grp.GetPath().AppendChild(geom.safe_name(b["name"])))
                cube.CreateRadiusAttr(float(b["radius"]))
                S = np.eye(4)
            else:
                cube = UsdGeom.Cube.Define(st, grp.GetPath().AppendChild(geom.safe_name(b["name"])))
                cube.CreateSizeAttr(1.0)
                S = np.diag([*b["size"], 1.0])
            cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
            S[3, :3] = b["center"]
            _set_xform(cube.GetPrim(), S)
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        meta.collider, meta.source["collider"] = "boxes", "code"
        meta.notes.append(f"cavity {cav['depth_m']:.2f} m deep -> {len(boxes)} box colliders"
                          f"{' incl. ' + str(sum(b.get('shape') == 'sphere' for b in boxes)) + ' sphere casters' if any(b.get('shape') == 'sphere' for b in boxes) else ''}"
                          f" (coverage {cov:.2f}); "
                          f"{len(cols)} provided colliders disabled")
        if cov < 0.6:
            ctx.review.add(f"s0.{meta.asset_id}.box_colliders", "s0_ingest",
                           f"{meta.asset_id}: box colliders cover only {cov:.0%} of the surface - check them",
                           proposed=boxes, source="code")
        return
    if cols:
        approx = set()
        for p in cols:
            a = p.GetAttribute("physics:approximation")
            approx.add(str(a.Get()) if a and a.Get() else ("primitive" if not p.IsA(UsdGeom.Mesh) else "none"))
        meta.collider = "convex_hull" if approx <= {"convexHull", "primitive"} else \
            APPROX_MAP.get(sorted(approx - {"primitive"})[0], sorted(approx)[0]) if approx - {"primitive"} else "primitives"
        meta.source["collider"] = "provided"
        return
    from pxr import Usd
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(p)
            UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    meta.collider, meta.source["collider"] = rules.COLLIDER_DEFAULT, "code"


def _material(st, root, meta: AssetMeta):
    from pxr import Usd, UsdPhysics
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.MaterialAPI):
            m = UsdPhysics.MaterialAPI(p)
            sf, df, r = m.GetStaticFrictionAttr().Get(), m.GetDynamicFrictionAttr().Get(), m.GetRestitutionAttr().Get()
            if sf is not None and df is not None and (sf > 0 or df > 0):
                meta.static_friction, meta.dynamic_friction = float(sf), float(df)
                meta.restitution = float(r or 0.0)
                meta.source.update(static_friction="provided", dynamic_friction="provided", restitution="provided")
                meta.notes.append(f"physics material {p.GetPath()}")
                meta.notes.append(rules.USD_MU_NOTE)
                return


# ----------------------------------------------------------------------------- articulation
def _articulation(ctx, st, root, meta: AssetMeta, vis):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    aid = meta.asset_id
    key = f"{aid} {meta.src}".lower()
    if not any(k in key for k in ARTICULATED_SUPPORTED):
        ctx.review.add(f"s0.{aid}.articulated_unsupported", "s0_ingest",
                       f"{aid}: articulated asset of a type v1 does not support (only {ARTICULATED_SUPPORTED})",
                       source="code", blocking=True)
    xc = UsdGeom.XformCache()
    Wroot_inv = np.eye(4)                                 # root has an identity transform: world == object frame
    total = 0.0
    for p in Usd.PrimRange(root):
        if p.HasAPI(UsdPhysics.MassAPI):
            total += float(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0.0)
    if total > 0:
        meta.mass_kg, meta.source["mass_kg"] = total, "provided"
    meta.collider, meta.source["collider"] = "provided", "provided"
    for p in Usd.PrimRange(root):
        is_rev = p.IsA(UsdPhysics.RevoluteJoint)
        if not (is_rev or p.IsA(UsdPhysics.PrismaticJoint)):
            continue
        J = UsdPhysics.RevoluteJoint(p) if is_rev else UsdPhysics.PrismaticJoint(p)
        b0 = J.GetBody0Rel().GetTargets()
        b1 = J.GetBody1Rel().GetTargets()
        B0 = geom.gf2np(xc.GetLocalToWorldTransform(st.GetPrimAtPath(b0[0]))) if b0 else np.eye(4)
        ax = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[str(J.GetAxisAttr().Get() or "X")]
        r0 = J.GetLocalRot0Attr().Get() or Gf.Quatf(1)
        a_local = np.array(Gf.Rotation(Gf.Quatd(r0)).TransformDir(Gf.Vec3d(*ax)))
        T = B0 @ Wroot_inv
        axis = a_local @ T[:3, :3]
        axis /= np.linalg.norm(axis) or 1.0
        pivot = geom.xf([np.array(J.GetLocalPos0Attr().Get() or (0, 0, 0))], T)[0]
        lo, hi = J.GetLowerLimitAttr().Get(), J.GetUpperLimitAttr().Get()
        lo = -math.inf if lo is None else float(lo)
        hi = math.inf if hi is None else float(hi)
        continuous = not (math.isfinite(lo) and math.isfinite(hi))
        if is_rev:
            lo, hi = (-math.pi, math.pi) if continuous else (math.radians(lo), math.radians(hi))
        kind = "angular" if is_rev else "linear"
        damp = p.GetAttribute(f"drive:{kind}:physics:damping").Get() if p.HasAttribute(f"drive:{kind}:physics:damping") else None
        fr = p.GetAttribute(f"physxJointAxis:{kind}:staticFrictionEffort")
        fr = fr.Get() if fr else None
        if fr is None and p.HasAttribute("physxJoint:jointFriction"):
            fr = p.GetAttribute("physxJoint:jointFriction").Get()
        j = Joint(name=p.GetName(), kind="revolute" if is_rev else "prismatic", axis=tuple(float(x) for x in axis),
                  lo=lo, hi=hi, damping=None if damp is None else float(damp), friction=None if fr is None else float(fr))
        meta.notes.append(f"joint {j.name}: pivot {np.round(pivot, 4).tolist()} axis {np.round(axis, 3).tolist()}"
                          f"{' continuous' if continuous else ''} prim {p.GetPath()} body1 {b1[0] if b1 else '-'}")
        twist = any(k in key for k in rules.TWIST_ART_KEYS)   # FRC cap / lid / screw: turned by its own body, no handle
        size = _link_size(st, b1[0]) if b1 else None
        knob = is_rev and not continuous and not twist and size is not None and size < rules.ART_DOOR_MIN_SIZE_M
        if knob:
            meta.notes.append(f"joint {j.name}: moving link {size:.3f} m < ART_DOOR_MIN_SIZE_M: knob / dial, not a door")
        if b1 and not continuous and is_rev and not twist and not knob:   # a door / lid: handle near the free edge, hinge friction rule
            j.handle_prim = _find_handle(st, st.GetPrimAtPath(b1[0]), pivot, axis, Wroot_inv)
            if j.handle_prim is None:
                ctx.review.add(f"s0.{aid}.{j.name}.handle", "s0_ingest", f"{aid}: no handle found on {b1[0]}",
                               source="code", blocking=True)
            if j.friction is None or j.friction < rules.MIN_HINGE_STATIC_FRICTION_NM:
                rid = f"s0.{aid}.{j.name}.static_friction"
                ctx.review.add(rid, "s0_ingest", f"{aid}: hinge {j.name} static friction {j.friction} N*m < "
                               f"MIN_HINGE_STATIC_FRICTION_NM (door drifts open); raise it?",
                               proposed=rules.MIN_HINGE_STATIC_FRICTION_NM, source="default",
                               evidence={"provided": j.friction})
                v = ctx.review.resolve(rid, rules.MIN_HINGE_STATIC_FRICTION_NM)
                if v is not None and float(v) != (j.friction or 0):
                    from pxr import Sdf
                    p.CreateAttribute(f"physxJointAxis:{kind}:staticFrictionEffort", Sdf.ValueTypeNames.Float).Set(float(v))
                    meta.notes.append(f"{j.name} static friction {j.friction} -> {v} (rule MIN_HINGE_STATIC_FRICTION_NM)")
                    j.friction = float(v)
                    meta.source[f"joints.{j.name}.friction"] = "default"
        meta.joints.append(j)
    meta.source["joints"] = "provided"


def _link_size(st, path):
    """largest side of a link's bounding box (all purposes: SimReady colliders are often purpose guide), None if empty"""
    from pxr import Usd, UsdGeom
    prim = st.GetPrimAtPath(path)
    if not prim:
        return None
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy,
                                                   UsdGeom.Tokens.guide]).ComputeWorldBound(prim).ComputeAlignedRange()
    if r.IsEmpty():
        return None
    return float(max(r.GetMax() - r.GetMin()))


def _find_handle(st, body, pivot, axis, Wroot_inv):
    """handle prim of a moving link: by name first, else the small part farthest from the hinge axis"""
    from pxr import Usd
    best_name, best = None, None
    for p in Usd.PrimRange(body):
        if p == body:
            continue
        if HANDLE_RE.search(p.GetName()):
            return str(p.GetPath())
    body_m = geom.prim_mesh(st, body.GetPath(), purposes=("default", "render", "guide", "proxy"), include_invisible=True,
                            extra=Wroot_inv)
    diag = float(np.linalg.norm(body_m.extents)) if len(body_m.faces) else 1.0
    for p in body.GetChildren():
        for q in p.GetChildren():                         # Visuals/<part>, Collisions/<part>
            m = geom.prim_mesh(st, q.GetPath(), purposes=("default", "render", "guide", "proxy"), include_invisible=True,
                               extra=Wroot_inv)
            if len(m.faces) == 0 or np.linalg.norm(m.extents) > 0.3 * diag:
                continue
            c = m.bounds.mean(0) - pivot
            dist = np.linalg.norm(c - np.dot(c, axis) * axis)
            if best is None or dist > best:
                best, best_name = dist, str(q.GetPath())
    return best_name


# ----------------------------------------------------------------------------- bare mesh files
def _ingest_mesh(ctx, aid, src: Path, d: Path) -> AssetMeta:
    from pxr import UsdGeom, UsdPhysics, Vt
    raw = geom.load_mesh_file(src)
    up, mpu, doubts = geom.guess_file_axes(src, raw)
    m = raw.copy()
    m.vertices = geom.xf(m.vertices, geom.norm_matrix(up, mpu))
    lo, hi = geom.bbox(m)
    m.vertices = m.vertices - (lo + hi) / 2                 # origin = bbox centre
    name = geom.safe_name(aid)
    out = d / "asset.usda"
    st, root = _new_stage(out, name)
    mesh = UsdGeom.Mesh.Define(st, root.GetPath().AppendChild("Visual"))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(m.vertices, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(m.faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(m.faces, int).ravel().tolist()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root)
    meta = AssetMeta(asset_id=aid, src=str(src), usd=str(out), origin="center")
    meta.source.update(format="code", up_axis="code", units="code", rigid_body="code")
    _shape_fields(meta, m)
    meta.source["origin"] = "code"
    _collider(ctx, st, root, meta, m)
    st.GetRootLayer().Save()
    if doubts:
        meta.notes += doubts
        ctx.review.add(f"s0.{aid}.axes", "s0_ingest", f"{aid}: " + "; ".join(doubts) + " - check the renders",
                       proposed={"up": up, "meters_per_unit": mpu}, source="code")
    return meta
