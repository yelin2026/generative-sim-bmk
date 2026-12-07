"""Physics parameters as ranges: material votes -> mass / friction with lower / nominal / upper values, PhysX solver
settings per object class, sampling inside the ranges, and the USD writers that put either into a layer.

Pure python + pxr (no Isaac). Used by
  s1_annotate   material_votes() + estimate(): the LLM names material / structure / fill N times, code computes
  s1b_physics   ranges for every parameter (range_for), solver class + settings (solver_class / solver_settings,
                author_solver), corner values for the robustness tests (corner)
  s8_oracle     corner values of the bound task objects for the physics-extreme oracle episodes
  s10_variants  sample() per variant, written into the genie task scene (sdf_override)
  sim_launch    sdf_override() on the live stage for the s8 extreme episodes (BMKGEN_PHYS_EPISODES)
"""
from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from typing import Dict, List, Optional

from . import rules

MATERIALS = list(rules.PHYS_MATERIALS)
STRUCTURES = list(rules.PHYS_STRUCTURES)
VOTE_SYSTEM = ("You classify everyday objects for a robot physics simulator. Look at the orthographic grey renders "
               "(same scale in all views), the file path and the size. Do not estimate any numbers except the fill "
               "fraction. Answer only with the JSON object.")
VOTE_SCHEMA = {"type": "object", "properties": {
    "material": {"type": "string", "enum": MATERIALS, "description": "main material of the body (what carries the mass "
                                                                     "and what a gripper / table touches)"},
    "structure": {"type": "string", "enum": STRUCTURES,
                  "description": "solid: one solid piece (fruit, block); filled_liquid: closed container holding a drink "
                                 "or liquid; hollow_empty: empty container / shell; frame: wire or tube construction "
                                 "(shopping cart, rack); appliance: closed housing with parts inside (microwave, oven, "
                                 "cabinet)"},
    "fill_fraction": {"type": "number", "description": "filled_liquid only: share of the inner volume filled (0..1); "
                                                       "else 0"},
    "rationale": {"type": "string", "description": "one sentence"}},
    "required": ["material", "structure", "fill_fraction", "rationale"]}


# ----------------------------------------------------------------------------- votes
def material_votes(llm, prompt: str, images, tag: str, n: int) -> List[dict]:
    """the same classification question n times (parallel; each answer cached under its own sample tag)"""
    from concurrent.futures import ThreadPoolExecutor

    def one(i):
        try:
            return llm.ask(VOTE_SYSTEM, prompt + f"\n(independent answer {i + 1} of {n})", schema=VOTE_SCHEMA,
                           images=images, tag=f"{tag}_v{i + 1}")
        except Exception:  # noqa: BLE001 - a failed sample is just missing
            return None
    with ThreadPoolExecutor(max_workers=max(1, n)) as ex:
        out = list(ex.map(one, range(n)))
    return [v for v in out if isinstance(v, dict) and v.get("material") in MATERIALS and v.get("structure") in STRUCTURES]


def mass_of(material: str, structure: str, V: float, A: float, fill: float = 0.0, which: int = 1) -> float:
    """mass from the solid volume V (m^3) and hull area A (m^2); which = 0 / 1 / 2 -> low / nominal / high density"""
    m = rules.PHYS_MATERIALS[material]
    rho, t = m["density"][which], m["wall_m"]
    if structure == "solid" or t <= 0:
        return rho * V
    shell_v = min(V, A * t)
    if structure == "hollow_empty":
        return rho * shell_v
    if structure == "filled_liquid":
        return rho * shell_v + rules.PHYS_LIQUID_DENSITY[which] * max(V - shell_v, 0.0) * min(max(fill, 0.0), 1.0)
    return rho * V * rules.PHYS_VOLUME_FRACTION[structure][which]


def estimate(votes: List[dict], V: Optional[float], A: Optional[float], fallback_material: str = "plastic",
             fallback_structure: str = "solid") -> dict:
    """aggregate the votes: majority material / structure, mass and friction as {lo, nominal, hi}, uncertainty.
    Without votes (LLM off) the fallback class from the category table is used with its full material range."""
    src = "llm_votes" if votes else "default"
    if not votes:
        votes = [{"material": fallback_material, "structure": fallback_structure, "fill_fraction": rules.PHYS_FILL_DEFAULT}]
    n = len(votes)
    mats = Counter(v["material"] for v in votes)
    structs = Counter(v["structure"] for v in votes)
    mat, n_mat = mats.most_common(1)[0]
    struct, n_struct = structs.most_common(1)[0]
    fills = [float(v.get("fill_fraction") or 0.0) for v in votes if v["structure"] == "filled_liquid"]
    fills = [f if 0.05 <= f <= 1.0 else rules.PHYS_FILL_DEFAULT for f in fills]
    fill = statistics.mean(fills) if fills else rules.PHYS_FILL_DEFAULT
    fill_sd = statistics.pstdev(fills) if len(fills) > 1 else 0.0
    out = {"source": src, "votes": n, "material": mat, "material_agreement": round(n_mat / n, 3),
           "material_votes": dict(mats), "structure": struct, "structure_agreement": round(n_struct / n, 3),
           "structure_votes": dict(structs), "fill_fraction": round(fill, 3), "fill_sd": round(fill_sd, 3),
           "volume_m3": V, "area_m2": A}
    if V:
        per_vote, lo, hi = [], math.inf, 0.0
        for v in votes:
            f = float(v.get("fill_fraction") or fill) if v["structure"] == "filled_liquid" else 0.0
            f = f if 0.05 <= f <= 1.0 else fill
            per_vote.append(mass_of(v["material"], v["structure"], V, A or 0.0, f, 1))
            spread = fill_sd + rules.PHYS_FILL_SPREAD
            lo = min(lo, mass_of(v["material"], v["structure"], V, A or 0.0, max(f - spread, 0.0), 0))
            hi = max(hi, mass_of(v["material"], v["structure"], V, A or 0.0, min(f + spread, 1.0), 2))
        nom = mass_of(mat, struct, V, A or 0.0, fill, 1)
        nom = min(max(nom, lo), hi)
        out["mass_kg"] = {"lo": round(lo, 5), "nominal": round(nom, 5), "hi": round(hi, 5),
                          "per_vote": [round(x, 5) for x in per_vote],
                          "cv": round(statistics.pstdev(per_vote) / max(statistics.mean(per_vote), 1e-9), 3)
                          if len(per_vote) > 1 else 0.0,
                          "rel_range": round((hi - lo) / max(nom, 1e-9), 3)}
    mu_lo = min(rules.PHYS_MATERIALS[m]["mu"][0] for m in mats)
    mu_hi = max(rules.PHYS_MATERIALS[m]["mu"][2] for m in mats)
    mu = rules.PHYS_MATERIALS[mat]["mu"][1]
    r = rules.PHYS_MATERIALS[mat]["mu_d_ratio"]
    out["static_friction"] = {"lo": mu_lo, "nominal": mu, "hi": mu_hi}
    out["dynamic_friction"] = {"lo": round(mu_lo * r, 4), "nominal": round(mu * r, 4), "hi": round(mu_hi * r, 4)}
    lo, nom, hi = rules.PHYS_RESTITUTION_RANGE_DEFAULT
    out["restitution"] = {"lo": lo, "nominal": nom, "hi": hi}
    out["uncertain"] = bool(out["material_agreement"] < rules.PHYS_MIN_MATERIAL_AGREEMENT
                            or (out.get("mass_kg") or {}).get("rel_range", 0) > rules.PHYS_MAX_REL_RANGE)
    return out


# ----------------------------------------------------------------------------- ranges
def range_for(name: str, value: float, source: str, est: Optional[dict] = None, wheeled: bool = False) -> List[float]:
    """[lo, hi] around the final value of one parameter.
    estimated (code / llm / calibrated): the estimate's range, shifted so it contains the value; provided / human:
    the material's relative spread around the provided value (real objects of one kind vary; the asset value stays
    the nominal); wheeled-cart friction / mass: the rolling-approximation calibration bounds."""
    v = float(value)
    if name == "mass_kg" and wheeled:
        return [round(min(v, rules.PHYS_CART_MASS_BOUNDS[0]), 5), round(max(v, rules.PHYS_CART_MASS_BOUNDS[1]), 5)]
    if name in ("static_friction", "dynamic_friction") and wheeled:
        lo, hi = rules.PHYS_CART_FLOOR_MU_BOUNDS
        return [round(min(v, lo), 5), round(max(v, hi), 5)]
    e = (est or {}).get(name)
    if name.startswith("hinge."):
        return [rules.MIN_HINGE_STATIC_FRICTION_NM, max(v, min(rules.PHYS_HINGE_FRICTION_NM_MAX, 2 * v))] if v > 0 else [v, v]
    if name == "angular_damping":
        return [v, v]
    if not e:
        if name == "restitution":
            lo, _, hi = rules.PHYS_RESTITUTION_RANGE_DEFAULT
            return [min(lo, v), max(hi, v)]
        return [v, v]
    lo, nom, hi = float(e["lo"]), float(e["nominal"]), float(e["hi"])
    if source in ("provided", "human") and name != "restitution" and nom > 0:
        lo, hi = v * lo / nom, v * hi / nom
    if name in ("static_friction", "dynamic_friction"):
        mlo, mhi = rules.PHYS_MU_RANGE
        lo, hi = max(lo, mlo), min(hi, mhi)
    return [round(min(lo, v), 5), round(max(hi, v), 5)]


def corner(params: Dict[str, dict], side: str, names=rules.PHYS_RANGE_PARAMS) -> Dict[str, float]:
    """values with every ranged parameter at its lower (side 'lo') or upper ('hi') bound; dynamic <= static"""
    k = 0 if side == "lo" else 1
    out = {n: float(p["value"]) for n, p in params.items()}
    for n in names:
        if n in params and params[n].get("range"):
            out[n] = float(params[n]["range"][k])
    if "dynamic_friction" in out and "static_friction" in out:
        out["dynamic_friction"] = min(out["dynamic_friction"], out["static_friction"])
    return out


def sample(params: Dict[str, dict], rng: random.Random, names=rules.PHYS_RANGE_PARAMS) -> Dict[str, float]:
    """one draw inside the ranges: uniform for friction / restitution, log-uniform for mass; the dynamic coefficient
    keeps its nominal ratio to the static one"""
    out = {}
    for n in names:
        p = params.get(n)
        if not p or not p.get("range") or p["range"][0] >= p["range"][1]:
            continue
        lo, hi = (float(x) for x in p["range"])
        if n == "dynamic_friction":
            continue
        out[n] = round(math.exp(rng.uniform(math.log(lo), math.log(hi))) if n == "mass_kg" and lo > 0 else rng.uniform(lo, hi), 5)
    if "static_friction" in out and params.get("dynamic_friction") and params.get("static_friction"):
        ratio = float(params["dynamic_friction"]["value"]) / max(float(params["static_friction"]["value"]), 1e-9)
        out["dynamic_friction"] = round(out["static_friction"] * min(ratio, 1.0), 5)
    return out


# ----------------------------------------------------------------------------- simulation rate
def sim_rate(project, card=None) -> tuple:
    """(physics Hz, base mode) the genie tasks of the project run with: project physics.hz > robot.physics_step >
    robot card control.physics_step > rules.GENIE_PHYSICS_STEP_DEFAULT (the same precedence as genie_task.robot_cfg,
    whose physics_step goes into every task yaml); free_base for a mobile robot"""
    ctl = (getattr(card, "control", None) or {}) if card is not None else {}
    hz = ((project.raw.get("physics") or {}).get("hz") or (project.robot or {}).get("physics_step")
          or ctl.get("physics_step") or rules.GENIE_PHYSICS_STEP_DEFAULT)
    return float(hz), ("free_base" if (project.robot or {}).get("mobile", True) else "fixed_base")


# ----------------------------------------------------------------------------- solver settings
def solver_class(articulated: bool, wheeled: bool, mass_kg: float) -> str:
    if articulated:
        return "articulated"
    if wheeled:
        return "wheeled_container"
    return "small_rigid" if mass_kg <= rules.SMALL_RIGID_MAX_MASS_KG else "large_rigid"


def solver_settings(cls: str) -> dict:
    return dict(rules.SOLVER_BY_CLASS[cls])


def author_solver(stage, root_path: str, s: dict) -> List[str]:
    """write the solver settings as opinions below root_path (host pxr has no PhysxSchema: applied schema names +
    attributes). Rigid body: PhysxRigidBodyAPI on the root (s0 makes the root the body); articulation: PhysxArticulationAPI
    on the articulation root link + max depenetration on every link; contact / rest offset on every collision prim that
    is not an instance proxy (instanced colliders keep theirs: the asset would have to be de-instanced)."""
    from pxr import Sdf, Usd, UsdPhysics
    root = stage.GetPrimAtPath(root_path)
    done, skipped = [], 0
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    art = next((p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)), None)

    def setv(prim, schema, name, typ, val):
        if val is None:
            return
        if prim.IsInstanceProxy():
            return
        p = stage.OverridePrim(prim.GetPath())
        p.AddAppliedSchema(schema)
        p.CreateAttribute(name, typ).Set(val)

    I, F, B = Sdf.ValueTypeNames.Int, Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Bool
    if art is not None:
        setv(art, "PhysxArticulationAPI", "physxArticulation:solverPositionIterationCount", I, s.get("pos_iters"))
        setv(art, "PhysxArticulationAPI", "physxArticulation:solverVelocityIterationCount", I, s.get("vel_iters"))
        done.append(f"articulation {art.GetPath()}")
        for p in prims:
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                setv(p, "PhysxRigidBodyAPI", "physxRigidBody:maxDepenetrationVelocity", F,
                     None if s.get("max_depenetration") is None else float(s["max_depenetration"]))
    else:
        body = next((p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)), root)
        setv(body, "PhysxRigidBodyAPI", "physxRigidBody:solverPositionIterationCount", I, s.get("pos_iters"))
        setv(body, "PhysxRigidBodyAPI", "physxRigidBody:solverVelocityIterationCount", I, s.get("vel_iters"))
        setv(body, "PhysxRigidBodyAPI", "physxRigidBody:maxDepenetrationVelocity", F,
             None if s.get("max_depenetration") is None else float(s["max_depenetration"]))
        if s.get("ccd"):
            setv(body, "PhysxRigidBodyAPI", "physxRigidBody:enableCCD", B, True)
        setv(body, "PhysxRigidBodyAPI", "physxRigidBody:angularDamping", F,
             None if s.get("angular_damping") is None else float(s["angular_damping"]))
        done.append(f"body {body.GetPath()}")
    if s.get("contact_offset") is not None or s.get("rest_offset") is not None:
        n = 0
        for p in prims:
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if p.IsInstanceProxy():
                skipped += 1
                continue
            setv(p, "PhysxCollisionAPI", "physxCollision:contactOffset", F,
                 None if s.get("contact_offset") is None else float(s["contact_offset"]))
            setv(p, "PhysxCollisionAPI", "physxCollision:restOffset", F,
                 None if s.get("rest_offset") is None else float(s["rest_offset"]))
            n += 1
        done.append(f"offsets on {n} colliders" + (f" ({skipped} instanced skipped)" if skipped else ""))
    if s.get("torsional_patch_m") is not None:
        # contact patch radius for torsional friction (PhysX default 0 = none): a pinched handle otherwise spins
        # freely about the closing axis (12-07 ego hang cups: 10-35 deg swing in transit, ~25 % dropped at the lift)
        r = float(s["torsional_patch_m"])
        n = 0
        for p in prims:
            if p.HasAPI(UsdPhysics.CollisionAPI) and not p.IsInstanceProxy():
                setv(p, "PhysxCollisionAPI", "physxCollision:torsionalPatchRadius", F, r)
                setv(p, "PhysxCollisionAPI", "physxCollision:minTorsionalPatchRadius", F, r)
                n += 1
        done.append(f"torsional patch {r} m on {n} colliders")
    return done


def scene_ccd(stage, on: bool = True):
    """physics-scene CCD switch (PhysxSceneAPI enableCCD): per-body CCD only works with it on"""
    from pxr import Sdf, UsdPhysics
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.Scene):
            p.AddAppliedSchema("PhysxSceneAPI")
            p.CreateAttribute("physxScene:enableCCD", Sdf.ValueTypeNames.Bool).Set(bool(on))


# ----------------------------------------------------------------------------- Sdf override (genie scene / live stage)
MATERIAL_NAME = "bmkgen_s1b_material"     # = physics_tests.MATERIAL_NAME (s1b binds it on the asset root)


def sdf_override(layer, obj_path: str, values: Dict[str, float]) -> List[str]:
    """opinions in `layer` (a genie task scene.usda, or the live stage's root layer) for one object referenced at
    obj_path (its root = the rigid body, s0/s1b): mass on the root; friction / restitution on a physics material
    obj_path/bmkgen_s1b_material (the one s1b binds, or a new one for assets whose own friction was provided) bound to
    the root strongerThanDescendants. Pass the full friction set (static, dynamic, restitution) when any is given."""
    from pxr import Sdf
    done = []
    root = Sdf.CreatePrimInLayer(layer, obj_path)

    def attr(spec, name, typ, v):
        a = spec.attributes.get(name) or Sdf.AttributeSpec(spec, name, typ)
        a.default = v

    def schemas(spec, names):
        cur = spec.GetInfo("apiSchemas") if spec.HasInfo("apiSchemas") else Sdf.TokenListOp()
        have = list(cur.prependedItems) + list(cur.explicitItems)
        add = [n for n in names if n not in have]
        if add:
            spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=list(cur.prependedItems) + add))

    if "mass_kg" in values:
        schemas(root, ["PhysicsMassAPI"])
        attr(root, "physics:mass", Sdf.ValueTypeNames.Float, float(values["mass_kg"]))
        done.append("mass")
    fr = {k: float(values[k]) for k in ("static_friction", "dynamic_friction", "restitution") if k in values}
    if fr:
        mp = f"{obj_path}/{MATERIAL_NAME}"
        m = Sdf.CreatePrimInLayer(layer, mp)
        m.specifier, m.typeName = Sdf.SpecifierDef, "Material"
        schemas(m, ["PhysicsMaterialAPI"])
        if "dynamic_friction" in fr and "static_friction" in fr:
            fr["dynamic_friction"] = min(fr["dynamic_friction"], fr["static_friction"])
        names = {"static_friction": "physics:staticFriction", "dynamic_friction": "physics:dynamicFriction",
                 "restitution": "physics:restitution"}
        for k, v in fr.items():
            attr(m, names[k], Sdf.ValueTypeNames.Float, v)
        schemas(root, ["MaterialBindingAPI"])
        rel = root.relationships.get("material:binding:physics") or Sdf.RelationshipSpec(root, "material:binding:physics")
        rel.targetPathList.ClearEditsAndMakeExplicit()
        rel.targetPathList.explicitItems = [Sdf.Path(mp)]
        rel.SetInfo("bindMaterialAs", "strongerThanDescendants")
        done.append("material")
    return done


def live_override(stage, obj_path: str, values: Dict[str, float]) -> dict:
    """values on a stage that is simulating (genie resets episodes without reloading the scene): attribute values
    only, no new API schemas or bindings (a schema change makes PhysX re-parse the body and invalidates the physics
    views, 2026-11-24). Mass on the rigid body prim(s) below obj_path; friction / restitution on every physics material
    bound to the object's colliders. Returns the previous values ({prim path: {attr: value}}) for restore_override."""
    from pxr import Usd, UsdPhysics, UsdShade
    prev: Dict[str, dict] = {}

    def setv(prim, name, v):
        a = prim.GetAttribute(name)
        prev.setdefault(str(prim.GetPath()), {})[name] = a.Get() if a and a.HasAuthoredValue() else None
        (a if a else prim.CreateAttribute(name, _float_type())).Set(float(v))

    root = stage.GetPrimAtPath(obj_path)
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    if "mass_kg" in values:
        bodies = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(bodies) == 1 and bodies[0].HasAPI(UsdPhysics.MassAPI):
            setv(bodies[0], "physics:mass", values["mass_kg"])
    names = {"static_friction": "physics:staticFriction", "dynamic_friction": "physics:dynamicFriction",
             "restitution": "physics:restitution"}
    fr = {k: float(values[k]) for k in names if k in values}
    if "dynamic_friction" in fr and "static_friction" in fr:
        fr["dynamic_friction"] = min(fr["dynamic_friction"], fr["static_friction"])
    if fr:
        mats = {}
        for p in prims:
            if p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI):
                m, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")
                if m and m.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
                    mats[str(m.GetPrim().GetPath())] = m.GetPrim()
        for mp in mats.values():
            for k, v in fr.items():
                setv(mp, names[k], v)
    return prev


def restore_override(stage, prev: dict):
    for path, attrs in prev.items():
        p = stage.GetPrimAtPath(path)
        for name, v in attrs.items():
            a = p.GetAttribute(name)
            if v is None:
                a.Clear()
            else:
                a.Set(v)


def _float_type():
    from pxr import Sdf
    return Sdf.ValueTypeNames.Float
