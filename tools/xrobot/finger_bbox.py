import sys
from pxr import Usd, UsdGeom
st = Usd.Stage.Open(sys.argv[1]); base = sys.argv[2]; fingers = sys.argv[3:]
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
X = UsdGeom.XformCache()
links = {p.GetName(): p for p in st.Traverse() if p.GetName() in [base] + fingers}
print("found", {k: str(v.GetPath()) for k, v in links.items()})
Tb = X.GetLocalToWorldTransform(links[base]).GetInverse()
for f in fingers:
    for kind in ("visuals", "collisions"):
        sub = [c for c in links[f].GetChildren() if kind in c.GetName()]
        for c in sub:
            bb = cache.ComputeWorldBound(c); bb.Transform(Tb); r = bb.ComputeAlignedRange()
            print(f, kind, [round(v, 4) for v in r.GetMin()], [round(v, 4) for v in r.GetMax()])
    print(f, "children", [c.GetName() for c in links[f].GetChildren()][:6])
