"""Physics settle check of G1 task scenes (12-08 g1-waist-ik, PLC-3: the riser cartons slid 4-13 cm and the cola fell
to the floor during the runner's 0.5 s settle in 9 of 12 layouts). Opens each task USD of a manifest_g1.json in Isaac
Sim (robot deactivated: only the scene objects), runs SETTLE_S of physics with the runner's canonical settings
(floating base, 200 Hz) and reports every scene object's displacement; a layout is stable when no object moved more
than --tol (default 1 cm) sideways from its start, or more than --tol after landing (0.25 s -> end), or tilted more than
--max-tilt; the first drop through the placement gaps (s5 places objects 2-3 mm above their supports, ~1.2 cm for the
cola on two cartons) is reported as drop_m but not judged. Run on a sim host inside the geniesim host env:

  geniesim-host-env.sh python3 tools/g1_settle_check.py <manifest_g1.json> --code <evaluate_sim_bmk> --out report.json
      [--gpu 0] [--layouts L0,L1] [--settle-s 1.0] [--map-from /home/yelin/codes/genie_sim_assets --map-to /geniesim_assets]
"""
import argparse
import json
import math
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("manifest")
ap.add_argument("--code", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--gpu", default="0")
ap.add_argument("--layouts", default="")
ap.add_argument("--settle-s", type=float, default=1.0)
ap.add_argument("--tol", type=float, default=0.01)
ap.add_argument("--max-tilt", type=float, default=10.0)
ap.add_argument("--physics-hz", type=float, default=200.0)
ap.add_argument("--keep-robot", action="store_true")
ap.add_argument("--overlaps", action="store_true", help="debug: colliders each object's bbox (shrunk 3 mm) overlaps "
                "at the start (PhysX overlap_box)")
ap.add_argument("--variants", default="", help='debug: JSON list of {"name", "shift": {obj: [dx, dy, dz] world}, "off": [obj]} '
                'run on every selected layout (session-layer edits)')
a = ap.parse_args()
sys.path.insert(0, a.code)

from isaacsim import SimulationApp  # noqa: E402
g = int(a.gpu)
app = SimulationApp({"headless": True, "active_gpu": g, "physics_gpu": g, "multi_gpu": False})
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402
from isaacsim.core.api import SimulationContext  # noqa: E402
from bmk import sim_settings  # noqa: E402
import carb  # noqa: E402


def carb_float3(v):
    return carb.Float3(float(v[0]), float(v[1]), float(v[2]))


def carb_float4(q):
    im = q.GetImaginary()
    return carb.Float4(float(im[0]), float(im[1]), float(im[2]), float(q.GetReal()))

S = dict(sim_settings.canonical("floating"), physics_dt=1.0 / a.physics_hz, rendering_dt=1.0 / 25)
sim_settings.apply_carb_settings(S)
man = json.load(open(a.manifest))
rep = {"tol_m": a.tol, "settle_s": a.settle_s, "layouts": {}}


def poses(stage, prims):
    out = {}
    for p in prims:
        M = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        t = M.ExtractTranslation()
        z = M.ExtractRotationMatrix().GetRow(2)
        out[p.GetName()] = (np.array([t[0], t[1], t[2]]), float(z[2]))
    return out


VARS = json.loads(a.variants) if a.variants else [None]
jobs = [(e, v) for e in man if not (a.layouts and e["layout"] not in a.layouts.split(",")) for v in VARS]
for e, var in jobs:
    usd = "/geniesim_assets/" + e["scene_usd"]
    omni.usd.get_context().open_stage(usd)
    for _ in range(10):
        app.update()
    stage = omni.usd.get_context().get_stage()
    if not a.keep_robot and stage.GetPrimAtPath("/World/Robot").IsValid():
        stage.GetPrimAtPath("/World/Robot").SetActive(False)
    if var:
        from pxr import Gf
        for n in var.get("off", []):
            stage.GetPrimAtPath(f"/World/Objects/{n}").SetActive(False)
        for n, d in var.get("shift", {}).items():
            at = stage.GetPrimAtPath(f"/World/Objects/{n}").GetAttribute("xformOp:translate")
            at.Set(at.Get() + Gf.Vec3d(*d))
        if var.get("rotate"):                       # {"deg", "pivot", "objs"}: yaw these objects about the pivot
            rd = math.radians(var["rotate"]["deg"])
            piv = stage.GetPrimAtPath(f"/World/Objects/{var['rotate']['pivot']}").GetAttribute("xformOp:translate").Get()
            qz = Gf.Quatf(math.cos(rd / 2), 0, 0, math.sin(rd / 2))
            for n in var["rotate"]["objs"]:
                pr = stage.GetPrimAtPath(f"/World/Objects/{n}")
                t = pr.GetAttribute("xformOp:translate").Get()
                dx, dy = t[0] - piv[0], t[1] - piv[1]
                pr.GetAttribute("xformOp:translate").Set(Gf.Vec3d(piv[0] + math.cos(rd) * dx - math.sin(rd) * dy,
                                                                  piv[1] + math.sin(rd) * dx + math.cos(rd) * dy, t[2]))
                oa = pr.GetAttribute("xformOp:orient")
                oa.Set(qz * oa.Get())
        for _ in range(3):
            app.update()
    objs = [c for c in stage.GetPrimAtPath("/World/Objects").GetChildren()
            if any(q.HasAPI(UsdPhysics.RigidBodyAPI) for q in Usd.PrimRange(c))]
    sim = SimulationContext(physics_dt=S["physics_dt"], rendering_dt=S["rendering_dt"], stage_units_in_meters=1.0)
    sim_settings.apply_physics_settings(stage, S)
    sim.initialize_physics()
    sim.play()
    over = {}
    if a.overlaps:
        from omni.physx import get_physx_scene_query_interface
        from pxr import Gf
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
        sq = get_physx_scene_query_interface()
        for o in objs:
            box = bc.ComputeWorldBound(o)
            rng = box.GetRange()
            M = box.GetMatrix()
            c = M.Transform(rng.GetMidpoint())
            he = (rng.GetMax() - rng.GetMin()) / 2 - Gf.Vec3d(0.003, 0.003, 0.003)
            q = M.ExtractRotationQuat()
            hits = []

            def rep_fn(hit, hits=hits, me=str(o.GetPath())):
                if not hit.rigid_body.startswith(me) and not hit.collision.startswith(me):
                    hits.append(hit.collision)
                return True
            sq.overlap_box(carb_float3(he), carb_float3(c), carb_float4(q), rep_fn, False)
            over[o.GetName()] = sorted(set(hits))[:12]
            print(f"[overlap] {e['layout']} {o.GetName()}: {over[o.GetName()]}", flush=True)
    p0 = poses(stage, objs)
    track = {}
    n = int(round(a.settle_s * a.physics_hz))
    for i in range(n):
        sim.step(render=False)
        if i + 1 in (int(0.05 * a.physics_hz), int(0.25 * a.physics_hz), n):
            track[round((i + 1) / a.physics_hz, 2)] = poses(stage, objs)
    p1 = track[round(n / a.physics_hz, 2)]
    res = {}
    pl = track[0.25] if 0.25 in track else p0
    for k in p0:
        d = p1[k][0] - p0[k][0]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, p1[k][1]))))
        tilt0 = math.degrees(math.acos(max(-1.0, min(1.0, p0[k][1]))))
        horiz = float(np.linalg.norm(d[:2]))
        late = float(np.linalg.norm(p1[k][0] - pl[k][0]))
        res[k] = {"moved_m": round(float(np.linalg.norm(d)), 4), "horiz_m": round(horiz, 4), "late_m": round(late, 4),
                  "drop_m": round(float(-d[2]), 4), "d": [round(float(v), 4) for v in d], "tilt_deg": round(tilt, 1),
                  "track_m": {t: round(float(np.linalg.norm(v[k][0] - p0[k][0])), 4) for t, v in track.items()},
                  "bad": horiz >= a.tol or late >= a.tol or abs(tilt - tilt0) > a.max_tilt}
    worst = max([max(r["horiz_m"], r["late_m"]) for r in res.values()] or [0.0])
    unstable = [k for k, r in res.items() if r["bad"]]
    key = e["layout"] + (f":{var['name']}" if var else "")
    rep["layouts"][key] = {"task": e["task"], "stable": not unstable, "worst_m": worst, "unstable": unstable, "objects": res,
                          **({"overlaps": over} if over else {})}
    print(f"[settle] {key}: {'UNSTABLE ' + str(unstable) if unstable else 'stable'} worst (sideways / after landing) {worst:.4f} m " +
          json.dumps({k: [v["horiz_m"], v["late_m"], v["drop_m"]] for k, v in res.items() if v["moved_m"] > 0}), flush=True)
    sim.stop()
    sim.clear_instance()
json.dump(rep, open(a.out, "w"), indent=1)
print(f"[settle] {sum(v['stable'] for v in rep['layouts'].values())}/{len(rep['layouts'])} layouts stable -> {a.out}", flush=True)
app.close()
