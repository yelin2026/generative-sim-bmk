"""sr33: scene variant with some /World/Objects instances deactivated (the task re-places the library copy).
python tools/sr33_hide.py <scene entry dir> <tag> <prim name> [...]
-> <entry>/bmk_<tag>/scene.usda (sub-layers ../bmk/scene.usda) and bmk_<tag>/genie_g2/background.usda
   (sub-layers ../../bmk/genie_g2/background.usda), both with the prims set inactive (one Sdf over tree)."""
import sys
from pathlib import Path
from pxr import Sdf

def write(path: Path, sub: str, prims, doc: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    lay = Sdf.Layer.CreateNew(str(path)) if not path.exists() else Sdf.Layer.FindOrOpen(str(path))
    lay.Clear()
    lay.subLayerPaths.append(sub)
    lay.defaultPrim = "World"
    lay.documentation = doc
    lay.pseudoRoot.SetInfo("metersPerUnit", 1.0)
    lay.pseudoRoot.SetInfo("upAxis", "Z")
    lay.pseudoRoot.SetInfo("kilogramsPerUnit", 1.0)
    root = lay.pseudoRoot
    for name in prims:
        spec = Sdf.CreatePrimInLayer(lay, Sdf.Path("/World/Objects/" + name))
        spec.active = False
    w = lay.GetPrimAtPath("/World")
    for p in [Sdf.Path("/World"), Sdf.Path("/World/Objects")]:
        lay.GetPrimAtPath(p).specifier = Sdf.SpecifierOver
    for name in prims:
        lay.GetPrimAtPath("/World/Objects/" + name).specifier = Sdf.SpecifierOver
    lay.Save()

entry, tag, prims = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
d = entry / f"bmk_{tag}"
doc = f"sr33: {entry.name} with {prims} deactivated (the BMK re-places the library copies)"
write(d / "scene.usda", "../bmk/scene.usda", prims, doc)
write(d / "genie_g2" / "background.usda", "../../bmk/genie_g2/background.usda", prims, doc)
print(d)
