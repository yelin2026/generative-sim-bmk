"""OmniGibson's MDL modules next to BEHAVIOR-1K assets (12-05: objects rendered untextured grey without them).

BEHAVIOR-1K materials use `omnigibson_vray_mtl.mdl` (+ the vray_* modules it imports), which Isaac Sim does not ship.
The module path is relative to the asset layer, so the files go into the asset's directory. The copies come from
bmkgen/data/omnigibson_mdl (MIT, BEHAVIOR-1K OmniGibson). Called by s0 ingest for every source asset and by
tools/fluid_prep.py; tools/sim_host_run.sh pushes them to the sim host's asset mirror, export ships them.
"""
from __future__ import annotations

import shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "omnigibson_mdl"
MDL = ("omnigibson_vray_mtl.mdl", "vray_maps.mdl", "vray_materials.mdl")
LICENSE_NAME = "OMNIGIBSON_MDL_LICENSE.txt"


def uses_omnigibson_mdl(usd: str) -> bool:
    """any shader of the asset (instance proxies included) sources omnigibson_vray_mtl.mdl"""
    p = Path(usd)
    if p.suffix == ".usda":
        try:
            if b"omnigibson_vray_mtl.mdl" in p.read_bytes():
                return True
        except OSError:
            return False
    try:
        from pxr import Usd, UsdShade
        st = Usd.Stage.Open(str(p))
        return any(UsdShade.Shader(q).GetSourceAsset("mdl").path == MDL[0]
                   for q in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()) if q.IsA(UsdShade.Shader))
    except Exception:  # noqa: BLE001 - unreadable asset: leave it alone
        return False


def ensure(usd: str) -> int:
    """copy the modules next to `usd` when its materials use them and they are missing there; returns files copied
    (a read-only asset tree is reported, not fatal)"""
    if not uses_omnigibson_mdl(usd):
        return 0
    d = Path(usd).parent
    n = 0
    try:
        for f in MDL:
            if not (d / f).exists():
                shutil.copy2(DATA / f, d / f)
                n += 1
        if n and not (d / LICENSE_NAME).exists():
            (d / LICENSE_NAME).write_text("omnigibson_vray_mtl.mdl, vray_maps.mdl, vray_materials.mdl: BEHAVIOR-1K OmniGibson "
                                          "(omnigibson/materials), MIT License, Copyright (c) 2023 Stanford Vision and "
                                          "Learning Group. Copied by bmkgen/omnigibson_mdl.py.\n")
    except OSError as e:
        print(f"[omnigibson_mdl] could not copy the MDL modules next to {usd}: {e}", flush=True)
    return n
