"""Particle fluid (PBD) for the pour template: reuse genie_sim's baked fluid, write it into bmkgen task scenes, and
measure it in the judge hook.

genie_sim (pour_50ml_into_graduated_cylinder_*, 2026-11) bakes the fluid into the sub-scene USD: under
/World/Objects/liquid a PhysxParticleSystem ("System", isosurface + smoothing), a PointInstancer "Particles"
(PhysxParticleSetAPI, fluid, 22500 particles of 1 mm, 0.18 kg total, world-frame positions resting inside the
measuring jug) and a PBD material. genie needs no code to create it: the sub-scene is referenced to /Workspace and
the app yaml turns on GPU dynamics (app.enable_gpu_dynamics; PBD particles only simulate on the GPU).
app/controllers/fluid_reset.py snapshots / restores the particles between episodes on its own.

Host side (s6, pxr only):
  load_template(scene, source_prim, liquid_prim)   particle positions in the source container's frame + prim paths
  cavity(asset_usd)                                container cavity in the asset root frame, from its Wall_* colliders
                                                    (the same derivation as genie's PourVolume._receiver_cavity)
  write_fluid(layer, tpl, dst_path, src_matrix)    CopySpec the liquid subtree to dst_path (not under /World/Objects:
                                                    the judge hook treats every child of Objects as an object), particle
                                                    positions moved rigidly with the source container's new pose,
                                                    velocities zeroed, relationships re-rooted, simulationOwner dropped
                                                    (it pointed at the template's /physicsScene, outside the defaultPrim)
Hook side (Isaac, judge hook process):
  FluidSignals                                     per judge frame: particles inside the receiver cavity / the source
                                                    envelope / elsewhere, as fractions of the start count, into
                                                    WorldState.coverage["fluid.in_dst" | "fluid.in_src" | "fluid.spilled" |
                                                    "fluid.total"] (predicates: bmkgen/bmk_ext.py)
  install()                                        wraps the hook's SignalReader.augment when the bindings carry geo.fluid
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, Optional

LIQUID_PRIM = "/World/Objects/liquid"
SOURCE_PRIM = "/World/Objects/jug"
FLUID_ROOT = "/World/Fluid"                # where bmkgen scenes put the liquid (mounted at /Workspace/Fluid)
PARTICLES_REL = "entity/Particles"
WALL_PREFIX = "Wall_"
ENV_PAD_M = 0.015                          # source envelope: body wall ring + this, floor - 3 mm .. rim + 3x this
                                           # (a puddle on the table beside the jug is outside it: spilled)
CAVITY_RIM_PAD_M = 0.01                    # receiver: particles up to this above the rim still count as inside
CAVITY_FLOOR_PAD_M = 0.02                  # ... and down to this below its measured inner floor. Resting PBD
# particles sit with their centres under the mesh floor (contact offset + particle radius, and `cavity` reads the
# inner floor of the wall ring, which a thick base lifts): 12-12 LIQ-2 pooled ~21 % of the water 3-8 mm under the
# bowl's floor and the judge called it spilled, failing all three layouts of a pour that had visibly worked. Nothing
# can be below a container's floor and inside its radius without being in the container, so the pad is free.
SRC_FLOOR_PAD_M = 0.01                     # the source gets half of it: it is put back on the table at the end, and
# too deep a floor would count a puddle at its base as still-in-the-cup, understating the spill.
DIAG_PAD_M = 0.03                          # spill diagnostics (fluid.spill_at_src / _at_dst / _low)


# ============================================================================ host side
def _mat(prim):
    import numpy as np
    from pxr import UsdGeom
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0), float)


def load_template(scene: str, source_prim: str = SOURCE_PRIM, liquid_prim: str = LIQUID_PRIM) -> dict:
    """{scene, liquid_prim, local (N, 3) particle positions in the source container's frame, count}"""
    import numpy as np
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(scene, Usd.Stage.LoadNone)
    src = st.GetPrimAtPath(source_prim)
    pts = st.GetPrimAtPath(f"{liquid_prim}/{PARTICLES_REL}")
    if not src or not pts:
        raise KeyError(f"{scene}: {source_prim} / {liquid_prim}/{PARTICLES_REL} not found")
    P = np.array(UsdGeom.PointInstancer(pts).GetPositionsAttr().Get(), float)
    W = _mat(pts)                                           # particle prim frame -> world (identity in genie's scenes)
    Pw = (np.c_[P, np.ones(len(P))] @ W)[:, :3]
    L = (np.c_[Pw, np.ones(len(P))] @ np.linalg.inv(_mat(src)))[:, :3]
    return {"scene": scene, "liquid_prim": liquid_prim, "source_prim": source_prim, "local": L, "count": int(len(L))}


# ----------------------------------------------------------------------------- pour feasibility (seconds, offline)
# Two asset properties decide a body-grasp pour before any layout is solved, and both cost whole acceptance runs when
# they are found in the simulator instead (12-11/12 LIQ-3 S3 and LIQ-2 v1, ~2.5 h each):
#
#  1. the source has to fit the gripper. The grasp annotation's width_m is not enough: water_glass/nfoydb is annotated
#     narrower than its 0.090 m footprint and aborted on abort_on_miss in every episode.
#  2. a container with no spout pours a sheet along its whole rim, not a jet, so the receiver's mouth has to be wider
#     than the source's rim. LIQ-2 v1 poured a 3.54 cm mug rim into a 3.22 cm cup (ratio 0.91) and 30 % of the
#     particles landed in, against min_in 0.7. Measured: 2.24 / 2.25 / 2.3-3.8 pass, 0.91 / 0.83 fail. The band
#     between is untested, so RIM_RATIO_WARN only warns there.
POUR_GRIP_FAIL_M = 0.088      # footprint width (narrow axis) at or above which the G2 misses the grasp (nfoydb 0.090)
POUR_GRIP_WARN_M = 0.084      # measured passes: zbridw 0.085, evaida 0.084 - no margin left above this
RIM_RATIO_FAIL = 1.25         # receiver mouth r / source rim r
RIM_RATIO_WARN = 1.8


def _footprint(c: dict) -> float:
    """narrow axis of the asset's footprint: what the gripper has to close across for a body grasp (a handle or a
    spout sticks out along the other axis, so min() is the body)"""
    return min(c["hi"][0] - c["lo"][0], c["hi"][1] - c["lo"][1])


def pour_feasible(src_usd: str, dst_usd: str, grasp: str = "body") -> dict:
    """{ok, level, why, grip_w, rim_r, mouth_r, ratio} for pouring src into dst, from the baked *_fluid.usda cavities
    alone. level: ok | warn | fail. Cheap enough to run on every candidate pair in s4 and from tools/pour_check.py."""
    cs, cd = cavity(src_usd), cavity(dst_usd)
    w, rs, rd = _footprint(cs), cs["r_in"], cd["r_in"]
    out = {"grip_w": round(w, 4), "rim_r": round(rs, 4), "mouth_r": round(rd, 4),
           "ratio": round(rd / rs, 2) if rs else 0.0}
    if grasp == "body" and w >= POUR_GRIP_FAIL_M:
        return dict(out, ok=False, level="fail", why=f"source footprint {w:.3f} m >= the G2 grasp limit {POUR_GRIP_FAIL_M}")
    if out["ratio"] < RIM_RATIO_FAIL:
        return dict(out, ok=False, level="fail",
                    why=f"receiver mouth r {rd:.4f} is only {out['ratio']:.2f}x the source rim r {rs:.4f}: a rimless "
                        f"pour spreads over the source rim, so the receiver cannot catch it")
    if grasp == "body" and w >= POUR_GRIP_WARN_M:
        return dict(out, ok=True, level="warn", why=f"source footprint {w:.3f} m is close to the grasp limit")
    if out["ratio"] < RIM_RATIO_WARN:
        return dict(out, ok=True, level="warn", why=f"mouth / rim {out['ratio']:.2f}x is in the untested band")
    return dict(out, ok=True, level="ok", why="")


def cavity(asset_usd: str) -> dict:
    """{r_in, floor, mouth, r_out, top, c: [x, y]} of a container in its root frame (Wall_* colliders: inner radius =
    the smallest horizontal distance of a wall box to the wall ring's centre, floor = lowest wall bottom, mouth =
    highest wall top; r_out / top from the whole asset's bounds)"""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.Open(asset_usd)
    root = st.GetDefaultPrim()
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide", "proxy"], useExtentsHint=False)
    walls = []
    for p in Usd.PrimRange(root):
        if p.GetName().startswith(WALL_PREFIX) and p.HasAPI(UsdPhysics.CollisionAPI):
            r = bb.ComputeRelativeBound(p, root).ComputeAlignedRange()
            if not r.IsEmpty():
                walls.append((np.array(r.GetMin()), np.array(r.GetMax())))
    whole = bb.ComputeRelativeBound(root, root).ComputeAlignedRange()
    lo_all, hi_all = np.array(whole.GetMin()), np.array(whole.GetMax())
    if not walls:
        raise ValueError(f"{asset_usd}: no {WALL_PREFIX}* colliders (a fluid container needs a hollow collider)")
    lo = np.min([w[0] for w in walls], 0)
    hi = np.max([w[1] for w in walls], 0)
    c = (lo[:2] + hi[:2]) / 2
    dmin = sorted(float(np.hypot(*(np.array([[x, y] for x in (a[0], b[0]) for y in (a[1], b[1])]) - c).T).min())
                  for a, b in walls)
    r_in = dmin[0]
    r_ring = dmin[int(0.9 * (len(dmin) - 1))]                 # body wall ring (spout / handle walls stick out)
    floors = [float(a[2]) for a, b in walls]
    r_out = float(np.hypot(*(np.array([[x, y] for x in (lo_all[0], hi_all[0]) for y in (lo_all[1], hi_all[1])]) - c).T).max())
    ov = root.GetCustomDataByKey("bmkgen_cavity") or {}      # tools/fluid_prep.py: profile-following rings
    if not ov:      # 12-05: s0 wraps the asset by referencing </<root>/base_link>: the root's customData is not composed
        for lay in st.GetUsedLayers():
            dp = lay.defaultPrim and lay.GetPrimAtPath("/" + lay.defaultPrim)
            if dp and dp.customData.get("bmkgen_cavity"):
                ov = dict(dp.customData["bmkgen_cavity"])
                break
    if ov.get("r_in"):
        r_in = float(ov["r_in"])
    return {"r_in": round(r_in, 4), "r_ring": round(r_ring, 4), "floor": round(min(floors), 4), "mouth": round(float(hi[2]), 4),
            "r_out": round(r_out, 4), "top": round(float(hi_all[2]), 4), "c": [round(float(c[0]), 4), round(float(c[1]), 4)],
            "lo": [round(float(v), 4) for v in lo_all], "hi": [round(float(v), 4) for v in hi_all]}


def pose_matrix(xyz, yaw_deg: float):
    """row-vector 4x4 (USD convention: world = local @ M) of a pose translate + yaw"""
    import numpy as np
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    M = np.eye(4)
    M[0, :2] = [c, s]
    M[1, :2] = [-s, c]
    M[3, :3] = xyz
    return M


# PBD material of the liquid written into task scenes. genie's pour_50ml template (and so every bmkgen fluid template,
# tools/fluid_prep.py copies it) has viscosity 2.5e6 / cohesion 200: the liquid moves like paste - a sticky column,
# a standing mound in the bowl (12-14). "water" = PhysX's own preset, omni.physx particleUtils.AddPBDMaterialWater,
# which BEHAVIOR's FluidSystem uses for non-viscous fluids; "viscous" = AddPBDMaterialViscous; "template" = as copied.
PBD_PRESETS = {
    "water": {"cohesion": 0.01, "damping": 0.0, "friction": 0.1, "surfaceTension": 0.0074, "viscosity": 1.7e-6,
              "vorticityConfinement": 0.0},
    "viscous": {"cohesion": 0.2, "damping": 0.0, "friction": 0.2, "surfaceTension": 0.1, "viscosity": 0.0017,
                "vorticityConfinement": 0.0},
    "template": None,
}
PBD_PRESET = os.environ.get("BMK_FLUID_PBD", "water")


def set_pbd(layer, root_path, preset: str = None) -> dict:
    """every physxPBDMaterial:<k> under root_path in `layer` set to the preset's values; returns what was set"""
    from pxr import Sdf
    vals = PBD_PRESETS[preset or PBD_PRESET]
    if not vals:
        return {}
    done = {}

    def walk(spec):
        for k, v in vals.items():
            name = f"physxPBDMaterial:{k}"
            if name in spec.attributes:
                spec.attributes[name].default = float(v)
                done[name] = float(v)
            elif any(a.startswith("physxPBDMaterial:") for a in spec.attributes.keys()):
                Sdf.AttributeSpec(spec, name, Sdf.ValueTypeNames.Float).default = float(v)
                done[name] = float(v)
        for c in spec.nameChildren:
            walk(c)
    walk(layer.GetPrimAtPath(root_path))
    return done


def write_fluid(layer, tpl: dict, dst_path: str, src_matrix) -> str:
    """copy the template's liquid into `layer` at dst_path with particles at the source container's pose src_matrix
    (row-vector 4x4); returns the particle prim path (in the layer)"""
    import numpy as np
    from pxr import Gf, Sdf, Vt
    src = Sdf.Layer.FindOrOpen(tpl["scene"])
    lp = Sdf.Path(tpl["liquid_prim"])
    dp = Sdf.Path(dst_path)
    for q in dp.GetPrefixes()[:-1]:
        if not layer.GetPrimAtPath(q):
            Sdf.CreatePrimInLayer(layer, q).specifier = Sdf.SpecifierDef
    Sdf.CopySpec(src, lp, layer, dp)

    def walk(spec):
        for rel in list(spec.relationships):
            if rel.name == "simulationOwner":
                spec.RemoveProperty(rel)
                continue
            for lst in ("explicitItems", "prependedItems", "appendedItems"):
                items = list(getattr(rel.targetPathList, lst))
                if items and any(t.HasPrefix(lp) for t in items):
                    setattr(rel.targetPathList, lst, [t.ReplacePrefix(lp, dp) if t.HasPrefix(lp) else t for t in items])
        for c in spec.nameChildren:
            walk(c)
    walk(layer.GetPrimAtPath(dp))
    set_pbd(layer, dp)
    root = layer.GetPrimAtPath(dp)                             # liquid root frame = world (the template's is identity)
    for name in list(root.attributes.keys()):
        if name.startswith("xformOp"):
            root.RemoveProperty(root.attributes[name])
    ent = layer.GetPrimAtPath(dp.AppendPath("entity"))
    if ent is not None:
        for name in list(ent.attributes.keys()):
            if name.startswith("xformOp"):
                ent.RemoveProperty(ent.attributes[name])
    L = np.asarray(tpl["local"], float)
    W = (np.c_[L, np.ones(len(L))] @ np.asarray(src_matrix, float))[:, :3]
    pp = dp.AppendPath(PARTICLES_REL)
    ps = layer.GetPrimAtPath(pp)
    for k in ("positions", "velocities"):
        a = ps.attributes.get(k) or Sdf.AttributeSpec(ps, k, Sdf.ValueTypeNames.Point3fArray if k == "positions"
                                                       else Sdf.ValueTypeNames.Vector3fArray)
        a.default = Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in (W if k == "positions" else np.zeros_like(W))])
    for k in ("simulationPoints", "simulationVelocities", "physxParticle:simulationPoints"):
        if k in ps.attributes:
            ps.RemoveProperty(ps.attributes[k])
    return str(pp)


def geo_fluid(cfg: dict, src_obj: str, dst_obj: str, src_cav: dict, dst_cav: dict, count: int,
              liquid_name: str = "liquid") -> dict:
    """the card binding $geo.fluid the hook reads (object ids = contract ids = prim names under /Workspace/Objects)"""
    return {"particles": f"/Workspace/Fluid/{liquid_name}/{PARTICLES_REL}", "count": int(count),
            "src": src_obj, "dst": dst_obj,
            "src_env": {"c": src_cav["c"], "r": round(src_cav.get("r_ring", src_cav["r_out"]) + ENV_PAD_M, 4),
                        "z0": round(src_cav["floor"] - SRC_FLOOR_PAD_M, 4),
                        "z1": round(src_cav["top"] + 3 * ENV_PAD_M, 4)},
            **({"dst_cav": {"c": dst_cav["c"], "r": dst_cav["r_in"], "z0": round(dst_cav["floor"] - CAVITY_FLOOR_PAD_M, 4),
                            "z1": round(dst_cav["mouth"] + CAVITY_RIM_PAD_M, 4)}, "dst_r_out": dst_cav["r_out"]}
               if dst_cav else {})}


# ============================================================================ measurement (hook + tests)
def _inv_rotate(q, P):
    """world offsets P (N, 3) into the frame of quaternion q = (w, x, y, z)"""
    import numpy as np
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return P @ R


def inside_cyl(P, pos, quat, region: dict):
    """mask of world points P (N, 3) inside the vertical cylinder region {c, r, z0, z1} of a frame at pos / quat"""
    import numpy as np
    L = _inv_rotate(quat, np.asarray(P, float) - np.asarray(pos, float))
    c = region["c"]
    return (np.hypot(L[:, 0] - c[0], L[:, 1] - c[1]) <= region["r"]) & (L[:, 2] >= region["z0"]) & (L[:, 2] <= region["z1"])


def measure(P, geo: dict, objects: Dict[str, tuple]) -> Dict[str, float]:
    """fractions for WorldState.coverage; objects = {id: (pos, quat)}. Fallback for bmk mirrors older than the
    evaluation repository's bmk/fluid.py (same computation, which is the reference since 2026-12-05)"""
    import numpy as np
    n0 = max(1, int(geo.get("count") or len(P)))
    P = np.asarray(P, float).reshape(-1, 3)
    # no receiver (carry a filled container, 12-04): only in_src / spilled
    ind = inside_cyl(P, *objects[geo["dst"]], geo["dst_cav"]) if geo.get("dst") in objects else np.zeros(len(P), bool)
    ins = inside_cyl(P, *objects[geo["src"]], geo["src_env"]) if geo["src"] in objects else np.zeros(len(P), bool)
    ins &= ~ind
    sp = ~ind & ~ins
    out = {"fluid.in_dst": round(float(ind.sum()) / n0, 4), "fluid.in_src": round(float(ins.sum()) / n0, 4),
           "fluid.spilled": round(float(sp.sum()) / n0, 4), "fluid.total": round(len(P) / n0, 4)}
    # where the spilled water is (diagnostics, no predicate uses them): on / under the jug (its envelope widened by
    # DIAG_PAD_M), around the receiver (its outer radius + DIAG_PAD_M), lying low (below the receiver's floor + 1 cm)
    if geo["src"] in objects:
        e = dict(geo["src_env"], r=geo["src_env"]["r"] + DIAG_PAD_M, z0=geo["src_env"]["z0"] - 0.2, z1=geo["src_env"]["z1"] + DIAG_PAD_M)
        out["fluid.spill_at_src"] = round(float((sp & inside_cyl(P, *objects[geo["src"]], e)).sum()) / n0, 4)
    if geo.get("dst") in objects:
        d = geo["dst_cav"]
        e = dict(d, r=geo.get("dst_r_out", d["r"] + 0.04) + DIAG_PAD_M, z0=d["z0"] - 0.05, z1=d["z1"] + 0.05)
        out["fluid.spill_at_dst"] = round(float((sp & inside_cyl(P, *objects[geo["dst"]], e)).sum()) / n0, 4)
        out["fluid.spill_low"] = round(float((sp & (P[:, 2] < objects[geo["dst"]][0][2] + 0.01)).sum()) / n0, 4)
        # 12-05 nine_liq2: which side of the receiver the spill lies on (world xy, towards the source = near), its
        # median distance from the receiver axis, and the part still above the mouth (in flight)
        if geo["src"] in objects and sp.any():
            c0, s0 = np.asarray(objects[geo["dst"]][0], float), np.asarray(objects[geo["src"]][0], float)
            u = (s0 - c0)[:2]
            u = u / (np.linalg.norm(u) or 1.0)
            Q = P[sp, :2] - c0[:2]
            near = (Q @ u) > 0
            out["fluid.dbg_spill_near"] = round(float(near.sum()) / n0, 4)
            out["fluid.dbg_spill_far"] = round(float((~near).sum()) / n0, 4)
            out["fluid.dbg_spill_r_med"] = round(float(np.median(np.hypot(Q[:, 0], Q[:, 1]))), 4)
            out["fluid.dbg_spill_air"] = round(float((P[sp, 2] > c0[2] + d["z1"]).sum()) / n0, 4)
            out["fluid.dbg_spill_dz_med"] = round(float(np.median(P[sp, 2] - c0[2])) - d["z0"], 4)   # vs the cavity bottom
    return out


# ---------------------------------------------------------------------------- particle recording (replay videos)
REC_HZ = float(os.environ.get("BMK_FLUID_REC_HZ", "5"))      # 0 = off
REC_N = int(os.environ.get("BMK_FLUID_REC_N", "2000"))       # at most this many particles (evenly strided)
REC_FORMAT = "bmk-fluid-rec/1"                                # same format as evaluate_sim_bmk bmk/fluid.py FluidRecorder


class FluidRecorder:
    """particle positions every 1 / REC_HZ s, at most REC_N particles, appended to the episode's hook dir while it runs
    (a killed episode keeps what it had): fluid_particles.json (header: particle prim, count, stride, origin = mean of
    the first sampled frame, rate) + fluid_particles.bin (records: float32 t + n * 3 float16 position - origin, m).
    bmkgen/render_replay.py puts the particles back per frame, so the replay videos show the liquid (12-05)."""

    def __init__(self, out_dir, geo: dict):
        from pathlib import Path
        self.dir, self.geo = Path(out_dir), geo
        self.f = self.idx = self.origin = self.last = None

    def add(self, t: float, P) -> None:
        import numpy as np
        if REC_HZ <= 0 or (self.last is not None and t - self.last < 1.0 / REC_HZ - 1e-6):
            return
        if self.f is None:
            n = len(P)
            step = max(1, int(math.ceil(n / max(1, REC_N))))
            self.idx = np.arange(0, n, step)
            self.origin = P[self.idx].mean(0)
            (self.dir / "fluid_particles.json").write_text(json.dumps({
                "format": REC_FORMAT, "particles": self.geo["particles"], "count": int(n), "n": int(len(self.idx)),
                "stride": step, "origin": [float(x) for x in self.origin], "rate_hz": REC_HZ,
                "record": "float32 t + n*3 float16 (position - origin, m)"}))
            self.f = open(self.dir / "fluid_particles.bin", "ab")
        if len(P) <= self.idx[-1]:
            return
        self.f.write(np.float32(t).tobytes() + (P[self.idx] - self.origin).astype(np.float16).tobytes())
        self.f.flush()
        self.last = t

    def close(self) -> None:
        if self.f:
            self.f.close()
            self.f = None


def read_recording(hook_dir, stem: str = "fluid_particles"):
    """(header, times (k,), positions (k, n, 3) world m) of a hook dir's point recording <stem>.json / .bin, or None:
    fluid_particles (FluidRecorder) or cloth_nodes (bmkgen/cloth.py ClothRecorder), same record layout"""
    import numpy as np
    from pathlib import Path
    d = Path(hook_dir)
    if not (d / f"{stem}.json").exists() or not (d / f"{stem}.bin").exists():
        return None
    head = json.loads((d / f"{stem}.json").read_text())
    n = int(head["n"])
    raw = (d / f"{stem}.bin").read_bytes()
    size = 4 + n * 6
    k = len(raw) // size
    if k == 0:
        return None
    buf = np.frombuffer(raw[:k * size], np.uint8).reshape(k, size)
    times = buf[:, :4].copy().view(np.float32).reshape(k).astype(float)
    pos = buf[:, 4:].copy().view(np.float16).reshape(k, n, 3).astype(np.float32) + np.asarray(head["origin"], np.float32)
    return head, times, pos


class FluidSignals:
    def __init__(self, geo: dict):
        self.geo = geo
        self.attr = None
        self.err = None
        self.rec = None

    def record_to(self, out_dir) -> None:
        if self.rec:
            self.rec.close()
        self.rec = FluidRecorder(out_dir, self.geo) if REC_HZ > 0 else None

    def augment(self, s) -> None:
        import numpy as np
        if self.err:
            return
        try:
            if self.attr is None:
                from isaacsim.core.utils.stage import get_current_stage
                from pxr import UsdGeom
                prim = get_current_stage().GetPrimAtPath(self.geo["particles"])
                if not prim or not prim.IsValid():
                    raise KeyError(f"no particle prim {self.geo['particles']}")
                self.attr = UsdGeom.PointInstancer(prim).GetPositionsAttr()
            P = np.array(self.attr.Get(), float)
            objs = {k: (o.pos, o.quat) for k, o in s.objects.items() if k in (self.geo["src"], self.geo.get("dst"))}
            s.coverage.update(measure(P, self.geo, objs))
            if self.rec is not None:
                self.rec.add(float(s.t), P)
        except Exception as e:  # noqa: BLE001 - no signal -> the fluid predicates stay False (never a silent pass)
            self.err = f"{type(e).__name__}: {e}"
            print(f"[bmkgen] fluid signals off: {self.err}", flush=True)


DENSE_REC_N = int(os.environ.get("BMKGEN_FLUID_REC_N", "4000"))
DENSE_REC_HZ = float(os.environ.get("BMKGEN_FLUID_REC_HZ", "10"))
REC_STILL_M = float(os.environ.get("BMKGEN_FLUID_REC_STILL_M", "0.001"))   # skip a frame nothing moved this far in
REC_BEAT_S = 2.0                                                             # ... but keep one every this many s
REC_FLOW_MPS = 0.3      # a particle this fast is in the stream (falls at 1-2 m/s; a carried cup moves 0.1-0.2 m/s)
REC_FLOW_FRAC = 0.01    # this share of them that fast: pouring -> every frame (DENSE_REC_HZ)
REC_SLOW_HZ = 2.0       # carried / sloshing but not pouring


def tune_native_recorder() -> None:
    """the evaluation repository's FluidRecorder (bmk/fluid.py: 2000 particles at 5 Hz) records 4000 at 10 Hz, so the
    replay can rebuild a smooth liquid surface (render_replay LiquidSurface); a frame in which 95 % of the recorded particles
    moved less than REC_STILL_M since the last record is skipped (PBD water jitters: the max never rests), and while nothing pours (1 % of the particles faster than
    REC_FLOW_MPS) a moving liquid is kept at REC_SLOW_HZ (one kept every REC_BEAT_S), which keeps resting / carried-
    but-calm liquid from filling the sync (12-14). The replay interpolates linearly between records, any spacing."""
    import numpy as np
    import bmk.fluid as bf
    bf.REC_N, bf.REC_HZ = DENSE_REC_N, DENSE_REC_HZ
    add0 = bf.FluidRecorder.add
    if getattr(add0, "_bmkgen_dense", False):
        return

    def add(self, t, P):
        prev = getattr(self, "_bmkgen_prev", None)
        if prev is not None and self.idx is not None and self.last is not None and len(P) > self.idx[-1]:
            dt = t - self.last
            if dt < REC_BEAT_S:
                d = np.linalg.norm(P[self.idx] - prev, axis=1)
                flowing = float(np.mean(d > REC_FLOW_MPS * max(dt, 1e-3))) >= REC_FLOW_FRAC
                moving = float(np.percentile(d, 95)) >= REC_STILL_M
                if not flowing and not (moving and dt >= 1.0 / REC_SLOW_HZ - 1e-6):
                    return
        last = self.last
        add0(self, t, P)
        if self.last != last and self.idx is not None and len(P) > self.idx[-1]:
            self._bmkgen_prev = np.array(P[self.idx], copy=True)
    add._bmkgen_dense = True
    bf.FluidRecorder.add = add
    print(f"[bmkgen] fluid recording: {DENSE_REC_N} particles at {DENSE_REC_HZ:g} Hz, still frames skipped", flush=True)


def install() -> bool:
    """judge hook process: register the predicates; when BMK_BINDINGS carries geo.fluid, add the fluid signals to
    every frame (SignalReader.augment wrapper). Returns True when the signals are on."""
    from . import bmk_ext
    bmk_ext.register()
    try:
        geo = (json.loads(os.environ.get("BMK_BINDINGS") or "{}").get("geo") or {}).get("fluid")
    except ValueError:
        geo = None
    if not geo:
        return False
    if bmk_ext.native():             # the evaluation repository's SignalReader reads the particles (bmk/fluid.py)
        print(f"[bmkgen] fluid signals: judged by the evaluation repository (bmk/fluid.py), {geo['particles']}", flush=True)
        try:
            tune_native_recorder()
        except Exception as e:  # noqa: BLE001 - recording stays at the repository's defaults
            print(f"[bmkgen] fluid recording not tuned: {type(e).__name__}: {e}", flush=True)
        return True
    from bmk.adapters import geniesim_signals as gs
    aug0 = gs.SignalReader.augment
    if getattr(aug0, "_bmkgen_fluid", False):
        return True
    sig = FluidSignals(geo)

    def augment(self, s, *a, **k):
        r = aug0(self, s, *a, **k)
        sig.augment(s)
        return r
    augment._bmkgen_fluid = True
    gs.SignalReader.augment = augment
    try:                    # the judge hook's episode dir: record the particles there (FluidRecorder, replay videos)
        from bmk.adapters import geniesim_hook as gh
        st0 = gh.BmkJudgeHook.start_callback

        def start_callback(self, *a, **k):
            r = st0(self, *a, **k)
            try:
                if getattr(self, "out_dir", None) is not None:
                    sig.record_to(self.out_dir)
            except Exception as e:  # noqa: BLE001 - recording is optional
                print(f"[bmkgen] fluid recording off: {type(e).__name__}: {e}", flush=True)
            return r
        gh.BmkJudgeHook.start_callback = start_callback
    except Exception as e:  # noqa: BLE001
        print(f"[bmkgen] fluid recording off: {type(e).__name__}: {e}", flush=True)
    print(f"[bmkgen] fluid signals on: {geo['particles']} src {geo['src']} dst {geo['dst']}", flush=True)
    return True
