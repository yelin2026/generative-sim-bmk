import pathlib

p = pathlib.Path("tools/push_assets.py")
s = p.read_text()

old_doc = '''The library pieces are the right shape but the wrong size for a G2 fingertip push (the RoboDojo T block is 8 cm
long, the BEHAVIOR set square 2 mm thin), and bmkgen has no per-asset scale on main, so each entry gets a wrapper
USD of its own: /World (default prim) -> /World/entity with xformOp:scale, referencing the source asset. Colliders
and the rigid body come from the source and scale with it; mass goes in the sidecar (bmk_provided.json), because
scaling a 60 g block by 2.5 does not make a 60 g block.'''
new_doc = '''The library pieces are the right shape but the wrong size for a G2 fingertip push (the RoboDojo T block is 8 cm
long, the BEHAVIOR set square 2 mm thin), and bmkgen has no per-asset scale on main, so each entry gets a copy of
its own with the size BAKED INTO THE GEOMETRY: mesh points, gprim sizes and every translation multiplied by the
scale, no xformOp:scale left anywhere. A wrapper with a scale op above the colliders composes correctly in USD
(s0 even reports the scaled size) but Isaac moves the body by its unscaled PhysX shapes: 12-11 PSH-1 ran with an
8 cm T block, the fingertips hit its top edge and tipped it over. Mass goes in the sidecar (bmk_provided.json),
because scaling a 60 g block by 2.5 does not make a 60 g block.'''
assert old_doc in s
s = s.replace(old_doc, new_doc)

old = '''def scaled_wrapper(dest: Path, aid: str, src: Path, scale, mass, category, zh, aliases):
    d = dest / aid
    d.mkdir(parents=True, exist_ok=True)
    st = Usd.Stage.CreateNew(str(d / "asset.usda"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    w = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(w.GetPrim())
    # the scale goes on a parent of the reference: the referenced body already has an xformOp:scale of its own
    e = UsdGeom.Xform.Define(st, "/World/entity")
    e.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in scale]))
    src_prim = UsdGeom.Xform.Define(st, "/World/entity/src")
    import os
    rel = os.path.relpath(str(src), str(d))          # the container mounts the assets elsewhere: never an absolute path
    src_prim.GetPrim().GetReferences().AddReference("./" + rel if not rel.startswith(".") else rel)
    st.Save()
    sidecar(d, mass, category, zh, aliases)
    return d'''
new = '''def _scale_xform(prim, s):
    """multiply the translations of a prim's transform ops by s (component-wise); scale ops are left alone"""
    x = UsdGeom.Xformable(prim)
    if not x:
        return
    for op in x.GetOrderedXformOps():
        n = op.GetOpName()
        v = op.Get()
        if v is None:
            continue
        if "translate" in n:
            op.Set(type(v)(v[0] * s[0], v[1] * s[1], v[2] * s[2]))
        elif "transform" in n:
            m = Gf.Matrix4d(v)
            t = m.ExtractTranslation()
            m.SetTranslateOnly(Gf.Vec3d(t[0] * s[0], t[1] * s[1], t[2] * s[2]))
            op.Set(m)


def _scale_geom(prim, s):
    """bake the scale into the geometry itself: mesh points, and the size / radius / height of the gprims"""
    t = prim.GetTypeName()
    if t == "Mesh":
        m = UsdGeom.Mesh(prim)
        pts = m.GetPointsAttr().Get()
        if pts:
            m.GetPointsAttr().Set([Gf.Vec3f(p[0] * s[0], p[1] * s[1], p[2] * s[2]) for p in pts])
        ext = m.GetExtentAttr().Get()
        if ext:
            m.GetExtentAttr().Set([Gf.Vec3f(e[0] * s[0], e[1] * s[1], e[2] * s[2]) for e in ext])
    elif t in ("Cube", "Sphere", "Cylinder", "Capsule", "Cone"):
        if max(s) - min(s) > 1e-9:
            raise ValueError(f"{prim.GetPath()}: {t} needs a uniform scale, got {s}")
        for attr in ("size", "radius", "height"):
            a = prim.GetAttribute(attr)
            if a and a.Get() is not None:
                a.Set(a.Get() * float(s[0]))
        ext = prim.GetAttribute("extent")
        if ext and ext.Get():
            ext.Set([Gf.Vec3f(e[0] * s[0], e[1] * s[1], e[2] * s[2]) for e in ext.Get()])


def scaled_wrapper(dest: Path, aid: str, src: Path, scale, mass, category, zh, aliases):
    """a flattened copy of the source with the scale baked into every point / size / translation"""
    d = dest / aid
    d.mkdir(parents=True, exist_ok=True)
    s = [float(v) for v in scale]
    out = d / "asset.usda"
    if out.exists():
        out.unlink()
    flat = Usd.Stage.Open(str(src)).Flatten()         # one layer: no references to the library entry left
    st = Usd.Stage.Open(flat)
    rot = False
    for prim in st.Traverse():
        x = UsdGeom.Xformable(prim)
        if x and max(s) - min(s) > 1e-9:
            rot = rot or any("orient" in o.GetOpName() or "rotate" in o.GetOpName() for o in x.GetOrderedXformOps()
                             if o.Get() is not None and str(o.Get()) not in ("(1, 0, 0, 0)", "(0, 0, 0)"))
        _scale_xform(prim, s)
        _scale_geom(prim, s)
    if rot:
        raise ValueError(f"{aid}: a non-uniform scale under a rotated prim would shear the asset")
    st.GetRootLayer().Export(str(out))
    sidecar(d, mass, category, zh, aliases)
    return d'''
assert old in s
s = s.replace(old, new)
p.write_text(s)
print("ok")
