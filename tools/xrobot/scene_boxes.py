"""world AABBs of the scene parts of a layout background (children of /World/Scene) as the collision proxy boxes of
plan_xrobot.py: json [[name, lo, hi], ...]. Floor and the given parts (coarse clutter unions) are left out.
usage (any python with pxr): scene_boxes.py <background.usda> <out.json> [--skip floor end_clutter_1 ...]"""
import argparse, json
from pxr import Usd, UsdGeom
ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("out")
ap.add_argument("--skip", nargs="*", default=["floor"])
a = ap.parse_args()
st = Usd.Stage.Open(a.scene); c = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
out = []
for p in st.GetPrimAtPath("/World/Scene").GetChildren():
    r = c.ComputeWorldBound(p).ComputeAlignedRange()
    if r.IsEmpty() or p.GetName() in a.skip:
        continue
    out.append([p.GetName(), [round(v, 3) for v in r.GetMin()], [round(v, 3) for v in r.GetMax()]])
    print(*out[-1])
json.dump(out, open(a.out, "w"))
