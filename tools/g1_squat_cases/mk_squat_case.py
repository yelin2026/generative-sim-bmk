"""mk_squat_case.py <task_usd> <plan_in> <obj_prim> <x,y,z> <qw,qx,qy,qz> <stance x,y,yaw> <pelvis_z> <out_dir>
override layer that puts the item back where the 12-07 squat sub-tests had it + a plan copy for that stance"""
import json, sys
from pxr import Gf, Sdf, Usd, UsdGeom
task, plan_in, prim, xyz, quat, stance, pz, out = sys.argv[1:9]
xyz = [float(v) for v in xyz.split(",")]; quat = [float(v) for v in quat.split(",")]
stance = [float(v) for v in stance.split(",")]
lay = Sdf.Layer.CreateNew(f"{out}/scene.usda")
lay.subLayerPaths.append(task)
st = Usd.Stage.Open(lay)
st.SetEditTarget(Usd.EditTarget(lay))
p = st.GetPrimAtPath(prim)
xf = UsdGeom.Xformable(p)
ops = xf.GetOrderedXformOps()
print("ops", [o.GetOpName() for o in ops])
done = set()
for o in ops:
    n = o.GetOpType()
    if n == UsdGeom.XformOp.TypeTranslate:
        o.Set(Gf.Vec3d(*xyz)); done.add("t")
    elif n == UsdGeom.XformOp.TypeOrient:
        o.Set(type(o.Get())(quat[0], *quat[1:])); done.add("r")
    elif n == UsdGeom.XformOp.TypeTransform:
        m = Gf.Matrix4d().SetRotate(Gf.Quatd(quat[0], *quat[1:])) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*xyz))
        o.Set(m); done.update("tr")
assert done >= {"t"}, done
lay.Save()
pl = json.load(open(plan_in))
pl["sites"][0]["stance"] = stance
pl["sites"][0]["pelvis_z"] = float(pz)
pl["start"] = stance
json.dump(pl, open(f"{out}/plan.json", "w"), indent=1)
print("ok", done, out)
