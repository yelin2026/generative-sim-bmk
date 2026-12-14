"""one still of a scene USD, for looking at its colours"""
import sys, json, math
import numpy as np
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": 960, "height": 600})
from isaacsim.core.utils.extensions import enable_extension
enable_extension("omni.replicator.core")
import omni.replicator.core as rep
from pxr import Usd, UsdGeom, Gf
import omni.usd

USD = sys.argv[1]; OUT = sys.argv[2]
eye = [float(v) for v in sys.argv[3].split(",")]
tgt = [float(v) for v in sys.argv[4].split(",")]
omni.usd.get_context().open_stage(USD)
app.update()
stage = omni.usd.get_context().get_stage()
cam = UsdGeom.Camera.Define(stage, "/bmkgen_still_cam")
cam.CreateFocalLengthAttr(20.0)
x = UsdGeom.Xformable(cam.GetPrim())
f = Gf.Vec3d(*tgt) - Gf.Vec3d(*eye)
yaw = math.degrees(math.atan2(f[1], f[0])) - 90.0
pitch = math.degrees(math.atan2(f[2], math.hypot(f[0], f[1])))
x.ClearXformOpOrder()
x.AddTranslateOp().Set(Gf.Vec3d(*eye))
x.AddRotateZOp().Set(yaw)
x.AddRotateXOp().Set(90.0 + pitch)
prod = rep.create.render_product("/bmkgen_still_cam", (960, 600))
ann = rep.AnnotatorRegistry.get_annotator("rgb")
ann.attach([prod])
for _ in range(40):
    rep.orchestrator.step(rt_subframes=4, pause_timeline=False)
    app.update()
img = ann.get_data()[:, :, :3]
from PIL import Image
Image.fromarray(img.astype(np.uint8)).save(OUT)
print("saved", OUT, img.shape, "mean", [round(float(img[:, :, i].mean()), 1) for i in range(3)])
app.close()
