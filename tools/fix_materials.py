"""Repair tool for s0 outputs made before create_bmk ebea69d (new runs do this in s0 itself: carry_materials +
bmkgen/omnigibson_mdl.py). Re-points the visual materials of existing s0 wrappers (bmkgen_out/<proj>/artifacts/s0_ingest/<asset>/asset.usda)
that lost them (s0 before ebea69d referenced only the body prim, materials sit outside it), and put OmniGibson's MDL
modules next to the source asset when its materials use them. Only material prims / binding overs are added; nothing
else in the wrapper changes (no physics, geometry or transform edits), so earlier s7 / s8 / s9 results stay valid.

    python tools/fix_materials.py [--apply] <out dir> ...
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def lost_bindings(st, child):
    """meshes under the wrapper's src whose source binding target is outside the referenced prim (bound now: none)"""
    from pxr import Usd, UsdGeom, UsdShade
    n = 0
    for p in Usd.PrimRange(child):
        if p.IsA(UsdGeom.Mesh) and UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPrim().IsValid() is False:
            n += 1
    return n


def fix_asset(asset: Path, apply: bool) -> dict:
    from pxr import Sdf, Usd
    from bmkgen.stages.s0_ingest import carry_materials
    from bmkgen import omnigibson_mdl
    st = Usd.Stage.Open(str(asset))
    root = st.GetDefaultPrim()
    child = root.GetChild("src") if root else None
    if not child:
        return {"skip": "no src"}
    refs = [it for spec in child.GetPrimStack() for it in spec.referenceList.GetAddedOrExplicitItems()]
    if not refs:
        return {"skip": "no reference"}
    ref = refs[0]
    src = (asset.parent / ref.assetPath).resolve() if not os.path.isabs(ref.assetPath) else Path(ref.assetPath)
    if root.GetChild("SrcLooks"):
        return {"done": True, "src": str(src), "mdl_copied": omnigibson_mdl.ensure(str(src)) if apply else 0}
    sst = Usd.Stage.Open(str(src))
    rsrc = sst.GetPrimAtPath(ref.primPath) if ref.primPath else sst.GetDefaultPrim()
    if not rsrc:
        return {"skip": f"source prim {ref.primPath} missing"}
    before = lost_bindings(st, child)
    out = {"src": str(src), "lost_meshes": before}
    if not apply:
        from pxr import UsdShade
        cnt = 0
        for p in Usd.PrimRange(rsrc):
            for purpose in ("", "preview", "full"):
                rel = UsdShade.MaterialBindingAPI(p).GetDirectBindingRel(purpose)
                tg = rel.GetTargets() if rel else []
                if tg and not tg[0].HasPrefix(rsrc.GetPath()):
                    cnt += 1
        out["would_repoint"] = cnt
        return out
    n = carry_materials(st, child, sst, rsrc, ref.assetPath)
    if n:
        st.GetRootLayer().Save()
    out["repointed"] = n
    out["mdl_copied"] = omnigibson_mdl.ensure(str(src))
    st2 = Usd.Stage.Open(str(asset))
    out["lost_after"] = lost_bindings(st2, st2.GetDefaultPrim().GetChild("src"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outs", nargs="+")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    for o in a.outs:
        for asset in sorted(Path(o).glob("artifacts/s0_ingest/*/asset.usda")):
            r = fix_asset(asset, a.apply)
            print(f"{Path(o).name}/{asset.parent.name}: {r}", flush=True)


if __name__ == "__main__":
    main()
