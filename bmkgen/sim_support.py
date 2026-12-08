"""What the simulator's colliders actually support on each s2 surface (stage s2 add-on, layout check).

s2 finds surfaces on the scene's triangle meshes; the simulator collides with the cooked approximations
(convexHull, convexDecomposition ...). On genie_sim scenes they differ (2026-11-29 feasibility run): the
home_b kitchen cabinet (convexDecomposition) is 3 cm higher than its mesh top (objects released there count as
not placed), the laboratory "stool seat" is a chair whose convex hull joins seat and backrest into a slope (pens and
bottles slide off), and objects released onto other cabinets were thrown. So s2 probes the real colliders: in Isaac,
the genie scene the tasks load (+ the s6 wrapper overrides of scene.enable_collisions / freeze_props) gets a
vertical PhysX ray per SUPPORT_GRID_M cell of every surface; s4 / s5 (World.free_region) drop the cells whose hit
is more than SUPPORT_DZ_M off the surface height, steeper than SUPPORT_MAX_SLOPE_DEG, or missing. The scene and the
assets are not changed; layouts just avoid places the simulator cannot hold.

    tools/run_in_isaac.sh -m bmkgen.sim_support <job.json>      # what s2 runs (container paths in the job)

Result (artifacts/s2_scene/sim_support.json): {"usd", "res", "surfaces": {name: [[x, y, dz | null, nz | null,
dyn], ...]}} with dz = hit z - surface top_z, nz = hit normal z, dyn = the hit is a dynamic rigid body.
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List

from . import rules


# ---------------------------------------------------------------------------- host side
def grid_points(polygon, res: float) -> List[List[float]]:
    """cell centres of a res grid inside the surface polygon (list of [x, y])"""
    import numpy as np
    from shapely.geometry import Polygon
    from shapely.prepared import prep
    P = Polygon(polygon).buffer(0)
    if P.is_empty:
        return []
    x0, y0, x1, y1 = P.bounds
    pp = prep(P)
    from shapely.geometry import Point
    out = []
    for x in np.arange(x0 + res / 2, x1, res):
        for y in np.arange(y0 + res / 2, y1, res):
            if pp.contains(Point(x, y)):
                out.append([round(float(x), 4), round(float(y), 4)])
    return out


def bad_cell(c, shift: float = 0.0) -> bool:
    """[x, y, dz, nz, dyn] cell that cannot hold an object at top_z + shift (dynamic hits: a scene object there, s2
    handles those)"""
    dz, nz = c[2], c[3]
    if dz is None:
        return True
    if len(c) > 4 and c[4]:
        return False
    return abs(dz - shift) > rules.SUPPORT_DZ_M or nz < math.cos(math.radians(rules.SUPPORT_MAX_SLOPE_DEG))


def surface_shift(cells) -> float:
    """uniform height offset of a surface's collider (the home_b kitchen cabinet is 3.1 cm above its mesh everywhere):
    the median dz of the flat, static hits when they are the majority, tightly spread and below the ray start (a ray
    starting inside a collider reports dz = SUPPORT_RAY_ABOVE_M: the surface is buried, not shifted); else 0"""
    import numpy as np
    cmin = math.cos(math.radians(rules.SUPPORT_MAX_SLOPE_DEG))
    flat = np.array([c[2] for c in cells if c[2] is not None and not (len(c) > 4 and c[4]) and c[3] >= cmin
                     and c[2] < rules.SUPPORT_RAY_ABOVE_M - 0.005])
    if len(flat) < max(10, 0.5 * len(cells)):
        return 0.0
    q1, med, q3 = np.percentile(flat, [25, 50, 75])
    if q3 - q1 > rules.SUPPORT_DZ_M or abs(med) > rules.SUPPORT_MAX_SHIFT_M or abs(med) <= rules.SUPPORT_DZ_M / 2:
        return 0.0
    return round(float(med), 4)


def unsupported(cells, res: float, shift: float = 0.0):
    """shapely geometry of the bad cells (each a res square), or None"""
    from shapely.geometry import box
    from shapely.ops import unary_union
    sq = [box(c[0] - res / 2, c[1] - res / 2, c[0] + res / 2, c[1] + res / 2) for c in cells if bad_cell(c, shift)]
    return unary_union(sq) if sq else None


def summary(result: dict) -> Dict[str, dict]:
    """per surface: cells, bad cells after the height shift, the shift and the median dz (cm)"""
    import numpy as np
    out = {}
    for name, cells in (result.get("surfaces") or {}).items():
        sh = (result.get("shift") or {}).get(name, 0.0)
        hits = [c[2] for c in cells if c[2] is not None]
        out[name] = {"cells": len(cells), "bad": sum(bad_cell(c, sh) for c in cells), "shift_cm": round(100 * sh, 1),
                     "median_dz_cm": round(100 * float(np.median(hits)), 1) if hits else None}
    return out


def apply_shifts(result: dict, meta, extra: dict) -> Dict[str, float]:
    """move each uniformly offset surface to the simulator's height: scene_meta top_z (judge goal heights, s5
    placement heights) and the scene_extra plane; result["shift"] records it for World.free_region"""
    shifts = {}
    for s in meta.surfaces:
        sh = surface_shift((result.get("surfaces") or {}).get(s.name) or [])
        shifts[s.name] = sh
        if sh:
            s.top_z = round(float(s.top_z) + sh, 4)
            e = (extra.get("surfaces") or {}).get(s.name)
            if e is not None:
                e["top_z_mesh"] = e.get("top_z")
                e["top_z"] = s.top_z
                if e.get("plane"):
                    e["plane"] = [e["plane"][0], e["plane"][1], e["plane"][2] + sh]
                e["sim_shift"] = sh
    result["shift"] = shifts
    return shifts


def no_materials(ctx, scene_rel: str, source_rel: str) -> str:
    """container path of a layer over scene_rel with every Material prim of the genie scene source_rel inactive: the
    probe needs colliders only, and opening a full genie scene with materials kept Kit retrying a missing texture for
    minutes (2026-11-29). source_rel is opened on the host (scene_rel may be a wrapper with container sublayer paths)"""
    from pxr import Sdf, Usd, UsdShade
    host_root = next((h for h, c in ctx.p.path_map if c == "/geniesim_assets"), None)
    host = source_rel if source_rel.startswith("/") else str(Path(host_root) / source_rel)
    st = Usd.Stage.Open(host)
    mats = []
    it = iter(Usd.PrimRange(st.GetPseudoRoot()))
    for p in it:
        if p.IsA(UsdShade.Material):
            mats.append(p.GetPath())
            it.PruneChildren()
    f = ctx.art / "s2_scene" / "_support_scene.usda"
    if f.exists():
        f.unlink()
    lay = Sdf.Layer.CreateNew(str(f))
    lay.subLayerPaths.append(scene_rel if scene_rel.startswith("/") else "/geniesim_assets/" + scene_rel)
    lay.defaultPrim = "World"
    for m in mats:
        for q in m.GetPrefixes():
            if not lay.GetPrimAtPath(q):
                Sdf.CreatePrimInLayer(lay, q).specifier = Sdf.SpecifierOver
        lay.GetPrimAtPath(m).active = False
    lay.Save()
    return ctx.ctr(str(f))


def run(ctx, meta) -> dict:
    """called by s2 at its end: write the job, run the probe in Isaac, store artifacts/s2_scene/sim_support.json.
    Returns the per-surface summary; raises on failure (s2 logs it and carries on without the check)."""
    import subprocess
    from . import genie_task, pipeline
    p = ctx.p
    scene_dir = p.scene.get("genie_scene_dir", "")
    scene_rel = p.scene.get("genie_scene_usd") or (scene_dir.rstrip("/") + "/background.usda")
    source_rel = scene_rel
    freeze = genie_task.scene_props(ctx, scene_rel) if p.scene.get("freeze_props") else []
    lock = genie_task.scene_prop_arts(ctx, scene_rel) if p.scene.get("freeze_props") else {}
    enable = genie_task.disabled_colliders(ctx, scene_rel) if p.scene.get("enable_collisions") else []
    if freeze or enable or lock:    # the same overrides the s6 per-task wrapper applies
        scene_rel = genie_task.write_wrapper(ctx, "_sim_support", scene_rel, [], freeze, enable, lock)
    usd = no_materials(ctx, scene_rel, source_rel)
    res = rules.SUPPORT_GRID_M
    surfs = [{"name": s.name, "top_z": float(s.top_z), "points": grid_points(s.polygon, res)} for s in meta.surfaces]
    d = ctx.art / "s2_scene"
    job, out = d / "_support_job.json", d / "_support_result.json"
    if out.exists():
        out.unlink()
    job.write_text(json.dumps({"usd": usd, "res": res, "above": rules.SUPPORT_RAY_ABOVE_M,
                               "below": rules.SUPPORT_RAY_BELOW_M, "surfaces": surfs, "result": ctx.ctr(str(out))}))
    isaac = None if pipeline._in_isaac() else (__import__("os").environ.get("BMKGEN_ISAAC_CMD") or p.isaac.get("cmd"))
    cmd = f"python3 -m bmkgen.sim_support {job}" if isaac is None else f"{isaac} -m bmkgen.sim_support {ctx.ctr(str(job))}"
    t0 = time.time()
    ctx.log(f"[s2] sim support probe: {sum(len(s['points']) for s in surfs)} rays on {len(surfs)} surfaces -> {cmd}")
    with open(d / "_support_isaac.log", "w") as fh:
        rc = subprocess.run(cmd, shell=True, cwd=str(Path(__file__).resolve().parents[1]), stdout=fh,
                            stderr=subprocess.STDOUT, timeout=1800).returncode
    if not out.exists():
        raise RuntimeError(f"sim support probe gave no result (rc {rc}, see {d / '_support_isaac.log'})")
    r = json.loads(out.read_text())
    if r.get("error"):
        raise RuntimeError(f"sim support probe failed: {r['error']}")
    extra_f = d / "scene_extra.json"
    extra = json.loads(extra_f.read_text()) if extra_f.exists() else {}
    shifts = apply_shifts(r, meta, extra)
    if any(shifts.values()):           # surfaces moved to the simulator's height
        meta.save(d / "scene_meta.json")
        extra_f.write_text(json.dumps(extra, indent=1))
    (d / "sim_support.json").write_text(json.dumps(r))
    sm = summary(r)
    ctx.log(f"[s2] sim support probe done in {time.time() - t0:.0f} s: "
            + ", ".join(f"{k} {v['bad']}/{v['cells']} bad (dz {v['median_dz_cm']} cm, shift {v['shift_cm']} cm)"
                        for k, v in sm.items()))
    return sm


# ---------------------------------------------------------------------------- Isaac side
def probe(job: dict) -> dict:
    from . import physics_tests as PT
    PT.start_app()
    import omni.physx
    import omni.usd
    from pxr import Gf, UsdPhysics
    import carb
    cs = carb.settings.get_settings()
    # physics only: no texture streaming / rendering (a full genie scene otherwise spends minutes retrying textures)
    for k, v in (("/rtx/materialDb/syncLoads", False), ("/rtx-transient/resourcemanager/texturestreaming/enabled", True),
                 ("/app/renderer/skipWhileMinimized", True), ("/app/asyncRendering", False)):
        try:
            cs.set(k, v)
        except Exception:  # noqa: BLE001
            pass
    uc = omni.usd.get_context()
    if uc.open_stage(job["usd"]) is False:      # synchronous open
        raise RuntimeError(f"could not open {job['usd']}")
    st = uc.get_stage()
    if st is None or not st.GetPseudoRoot().GetChildren():
        raise RuntimeError(f"empty stage after opening {job['usd']}")
    if not any(p.IsA(UsdPhysics.Scene) for p in st.Traverse()):
        sc = UsdPhysics.Scene.Define(st, "/bmkgen_support_physics")
        sc.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        sc.CreateGravityMagnitudeAttr(9.81)
    from isaacsim.core.api import SimulationContext
    SimulationContext.clear_instance()
    sim = SimulationContext(physics_dt=1 / 60, rendering_dt=1 / 60, stage_units_in_meters=1.0)
    sim.initialize_physics()
    sim.play()
    for _ in range(3):
        sim.step(render=False)
    sq = omni.physx.get_physx_scene_query_interface()
    dyn_cache: Dict[str, bool] = {}

    def dynamic(path: str) -> bool:
        if not path:
            return False
        if path not in dyn_cache:
            p, d = st.GetPrimAtPath(path), False
            while p and p.IsValid() and p.GetPath().pathString != "/":
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    en = p.GetAttribute("physics:rigidBodyEnabled").Get()
                    kin = p.GetAttribute("physics:kinematicEnabled").Get()
                    d = en is not False and not kin
                    break
                p = p.GetParent()
            dyn_cache[path] = d
        return dyn_cache[path]

    out = {}
    above, dist = float(job["above"]), float(job["above"]) + float(job["below"])
    for s in job["surfaces"]:
        cells = []
        z0 = s["top_z"] + above
        for x, y in s["points"]:
            h = sq.raycast_closest((float(x), float(y), z0), (0.0, 0.0, -1.0), dist)
            if h.get("hit"):
                body = h.get("rigidBody") or h.get("collision") or ""
                cells.append([x, y, round(float(h["position"][2]) - s["top_z"], 4), round(float(h["normal"][2]), 3),
                              1 if dynamic(str(body)) else 0])
            else:
                cells.append([x, y, None, None, 0])
        out[s["name"]] = cells
        print(f"[sim_support] {s['name']}: {len(cells)} rays", flush=True)
    sim.stop()
    return {"usd": job["usd"], "res": job["res"], "surfaces": out}


def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text())
    try:
        r = probe(job)
    except Exception as e:  # noqa: BLE001 - the host reads the error from the result file
        r = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
    Path(job["result"]).write_text(json.dumps(r))
    from . import physics_tests as PT
    if PT._APP is not None:
        PT._APP.close()
    return 0 if "error" not in r else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
