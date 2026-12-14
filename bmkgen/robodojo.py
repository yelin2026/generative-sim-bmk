"""RoboDojo object library (rax RoboDojo assets repo, Assets/Object/RoboDojo) -> generative-sim-bmk object entries.

What RoboDojo delivers, per instance <kind>/<category>/<NNNNN>/ (kind: Rigid, Geometry, Articulation, Clutter, ...):
  object.usdz       Z up, metres, origin at the bounding-box centre, default prim /root
                    (Rigid: RigidBodyAPI on /root, convex-decomposition collider /root/collision/model, NO mass)
  metadata.json     geometry.aligned_bbox (8 corners), physics {mass, friction}, active.place stable poses
  description.json  caption.name [names], caption.{color, material, shape, function}, description [sentences]
                    (missing for part of Geometry / Clutter / Articulation)

What bmkgen expects (objects/<library>/<category>/<id>/Aligned.usda + bmk_provided.json, bmkgen/provided.py):
  Aligned.usda      default prim /World with the body under /World/entity (same shape as the genie_sim benchmark
                    library). Here: /World/entity references object.usdz (copied next to it, so the entry is
                    self-contained for CPFS / eval packages); a rigid entity gets PhysicsMassAPI with the library mass
                    and a physics material with the library friction bound to every collider.
  bmk_provided.json annotation {category, aliases, mass_kg, static/dynamic_friction} + physics.params, so s1 does not
                    ask the LLM for the category and s1b starts from the library's values.

Run:
  python -m bmkgen.robodojo import --src <RoboDojo assets>/Assets/Object/RoboDojo --dest <assets_root>/objects/robodojo
         [--kinds Rigid,Geometry,Articulation] [--only bottle,bowl] [--force]
  -> <dest>/<kind>/<category>/robodojo_<category>_<NNNNN>/{object.usdz, Aligned.usda, bmk_provided.json,
     metadata.json, description.json} and <dest>/index.json (one row per entry: path, size, mass, names, rigid, joints)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

from bmkgen.simready import CATEGORY_RULES

SIDECAR = "bmk_provided.json"
WRAPPER = "Aligned.usda"
DEFAULT_KINDS = ("Rigid", "Geometry", "Articulation")


# ----------------------------------------------------------------------------- metadata -> bmkgen facts
def names_of(category: str, desc: Optional[dict]) -> List[str]:
    """English aliases: the library names first (instructions use aliases[0]), then the category folder name"""
    out: List[str] = []
    cap = (desc or {}).get("caption") or {}
    for a in list(cap.get("name") or []) + [category.replace("_", " ")]:
        a = re.sub(r"\s+", " ", str(a or "")).strip().lower()
        if a and not re.search(r"[一-鿿]", a) and a not in out:
            out.append(a)
    return out


def category_of(category: str, names: List[str]) -> str:
    """bmkgen category: simready's rules on the folder name and names (articulated kinds first), else the folder name"""
    texts = [category.replace("_", " ")] + names
    for cat, pat in CATEGORY_RULES:
        if any(re.search(pat, t, re.I) for t in texts):
            return cat
    return category


def size_of(meta: dict) -> Optional[List[float]]:
    vs = ((meta.get("geometry") or {}).get("aligned_bbox") or {}).get("vertices")
    if not vs:
        return None
    return [round(max(v[i] for v in vs) - min(v[i] for v in vs), 4) for i in range(3)]


def physics_of(meta: dict) -> Dict[str, float]:
    ph = meta.get("physics") or {}
    out = {}
    m = ph.get("mass")
    if isinstance(m, (int, float)) and math.isfinite(m) and m > 0:
        out["mass_kg"] = round(float(m), 6)
    f = ph.get("friction")
    if isinstance(f, (int, float)) and math.isfinite(f) and f > 0:
        out["static_friction"] = round(float(f), 4)
        out["dynamic_friction"] = round(float(f), 4)
    return out


def provided_of(kind: str, category: str, inst: str, meta: dict, desc: Optional[dict]) -> dict:
    names = names_of(category, desc)
    ann = {"category": category_of(category, names), "aliases": names}
    phys = physics_of(meta)
    ann.update(phys)
    out = {"annotation": ann,
           "robodojo": {"kind": kind, "category": category, "instance": inst, "uuid": meta.get("uuid"),
                        "has_description": desc is not None}}
    if phys:
        out["physics"] = {"params": dict(phys)}
    return out


def size_check(meta_size, usd_size, tol: float = 0.01) -> str:
    """ok | no_meta | axes (same extents, other axis order: the library box is in its own place pose) |
    scale (USD differs from the library box: check before use, e.g. a cm-unit mesh or an unapplied visual scale)"""
    if not meta_size or not usd_size:
        return "no_meta"
    if max(abs(a - b) for a, b in zip(meta_size, usd_size)) <= tol:
        return "ok"
    if max(abs(a - b) for a, b in zip(sorted(meta_size), sorted(usd_size))) <= tol:
        return "axes"
    return "scale"


# ----------------------------------------------------------------------------- USD wrapper
def write_wrapper(entry: Path, phys: Dict[str, float], src_name: str = "object.usdz") -> dict:
    """<entry>/Aligned.usda: /World/entity -> the copied object.usd[z], mass + friction applied; returns USD facts for the index"""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    out = entry / WRAPPER
    if out.exists():
        out.unlink()
    st = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    world = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(world.GetPrim())
    ent = UsdGeom.Xform.Define(st, "/World/entity").GetPrim()
    ent.GetReferences().AddReference(f"./{src_name}")

    rigid = [p for p in Usd.PrimRange(ent) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    colliders = [p for p in Usd.PrimRange(ent) if p.HasAPI(UsdPhysics.CollisionAPI)]
    joints = [p for p in Usd.PrimRange(ent) if p.IsA(UsdPhysics.Joint)]
    if "mass_kg" in phys and len(rigid) == 1:           # s0 copies the source body's mass up to its root
        UsdPhysics.MassAPI.Apply(rigid[0]).CreateMassAttr(float(phys["mass_kg"]))
    if "static_friction" in phys and colliders:
        mat = UsdShade.Material.Define(st, "/World/entity/RoboDojoPhysicsMaterial")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(float(phys["static_friction"]))
        pm.CreateDynamicFrictionAttr(float(phys["dynamic_friction"]))
        for c in colliders:
            UsdShade.MaterialBindingAPI.Apply(c).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    st.GetRootLayer().Save()
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(ent).ComputeAlignedRange()
    return {"rigid_bodies": len(rigid), "colliders": len(colliders), "joints": len(joints),
            "usd_size_m": [round(float(v), 4) for v in (bb.GetMax() - bb.GetMin())] if not bb.IsEmpty() else None}


# ----------------------------------------------------------------------------- import
def import_library(src: Path, dest: Path, kinds=DEFAULT_KINDS, only: Optional[List[str]] = None,
                   force: bool = False, log=print) -> List[dict]:
    rows: List[dict] = []
    for kind in kinds:
        kd = src / kind
        if not kd.is_dir():
            log(f"[robodojo] no {kd}")
            continue
        for usd in sorted(kd.glob("*/*/object.usd*")):
            inst_dir = usd.parent
            category, inst = inst_dir.parent.name, inst_dir.name
            if only and category not in only:
                continue
            entry = dest / kind.lower() / category / f"robodojo_{category}_{inst}"
            mj, dj = inst_dir / "metadata.json", inst_dir / "description.json"
            meta = json.loads(mj.read_text()) if mj.is_file() else {}
            desc = json.loads(dj.read_text()) if dj.is_file() else None
            entry.mkdir(parents=True, exist_ok=True)
            tgt = entry / usd.name                        # object.usdz, or object.usd + resource/ (Geometry)
            if force or not tgt.exists() or tgt.stat().st_size != usd.stat().st_size:
                shutil.copy2(usd, tgt)
            if (inst_dir / "resource").is_dir():
                shutil.copytree(inst_dir / "resource", entry / "resource", dirs_exist_ok=True)
            for f in (mj, dj):
                if f.is_file():
                    shutil.copy2(f, entry / f.name)
            prov = provided_of(kind, category, inst, meta, desc)
            (entry / SIDECAR).write_text(json.dumps(prov, ensure_ascii=False, indent=1) + "\n")
            row = {"id": entry.name, "kind": kind, "category": category, "bmk_category": prov["annotation"]["category"],
                   "path": str(entry.relative_to(dest) / WRAPPER), "aliases": prov["annotation"]["aliases"],
                   "size_m": size_of(meta), **physics_of(meta)}
            try:
                row.update(write_wrapper(entry, physics_of(meta), usd.name))
                row["check"] = size_check(row.get("size_m"), row.get("usd_size_m"))
            except Exception as e:  # noqa: BLE001 - one broken asset must not stop the library
                row["error"] = f"{type(e).__name__}: {e}"
                log(f"[robodojo] {entry.name}: {row['error']}")
            rows.append(row)
    dest.mkdir(parents=True, exist_ok=True)
    idx = dest / "index.json"
    old = {r["path"]: r for r in json.loads(idx.read_text())} if idx.is_file() else {}
    old.update({r["path"]: r for r in rows})
    idx.write_text(json.dumps(sorted(old.values(), key=lambda r: r["path"]), ensure_ascii=False, indent=1) + "\n")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bmkgen.robodojo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    im = sub.add_parser("import", help="convert RoboDojo objects into bmkgen object entries")
    im.add_argument("--src", required=True, type=Path, help=".../Assets/Object/RoboDojo")
    im.add_argument("--dest", required=True, type=Path, help="<assets_root>/objects/robodojo")
    im.add_argument("--kinds", default=",".join(DEFAULT_KINDS))
    im.add_argument("--only", default="", help="comma list of RoboDojo categories (folder names)")
    im.add_argument("--force", action="store_true", help="copy object.usdz again even when the size matches")
    a = ap.parse_args(argv)
    rows = import_library(a.src, a.dest, [k for k in a.kinds.split(",") if k],
                          [c for c in a.only.split(",") if c] or None, a.force)
    bad = [r for r in rows if "error" in r]
    by_kind: Dict[str, int] = {}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    print(f"[robodojo] {len(rows)} entries {by_kind}, {len(bad)} errors -> {a.dest}/index.json")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
