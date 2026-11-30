"""Information an input already ships, so the stage that would compute it uses it instead (README "资产自带的信息").

Where it comes from (later wins, sections merged key by key):
  1. a sidecar JSON next to the input file: <stem>.bmk_provided.json, else bmk_provided.json in the same directory
     (for an input given as a directory: <dir>/bmk_provided.json). Relative paths inside it are relative to that file.
  2. the project file: `provided:` under the asset entry / `scene:` / `robot:` - a dict with the same sections, or the
     path of such a JSON file.
  Older project keys still work: assets[].meta (flat AssetMeta fields = section "normalized"), scene.scene_meta,
  robot.card.

Sections (all optional; a stage computes whatever is missing):
  asset  normalized  {usd, size_m, origin, bottom_offset_m, collider, mass_kg, com, static_friction, dynamic_friction,
                      restitution, articulated, joints}               s0: `usd` = already Z-up / metres / rigid-body root /
                                                                      colliders -> used as is (no wrapper layer, no
                                                                      generated colliders); other fields override what
                                                                      s0 reads from the USD
         annotation  {category, name_zh, aliases, grasps, stable_poses, container_inner, com, mass_kg,
                      static_friction, dynamic_friction, restitution}  s1: given fields skip their step (category/name ->
                                                                      no LLM category question; grasps -> no sampling;
                                                                      stable_poses / container_inner -> not computed;
                                                                      mass + both frictions + restitution -> no LLM
                                                                      material votes)
         physics     {params: {mass_kg: v | {value, range}, static_friction, ..., "hinge.<joint>.static_friction"},
                      verified: bool, usd: overlay}                   s1b: params override the estimate; verified or a
                                                                      given usd -> no Isaac tests for this asset; usd ->
                                                                      used as the physics overlay
         hold        {stable: true}                                   s7: see scene.hold
  scene  scene_meta  path or dict (SceneMeta, needs surfaces)         s2 skipped
         hold        {stable: true}                                   s7: a layout whose scene and every placed object
                                                                      say stable skips its hold episode (report
                                                                      "provided"; s8 starts its own process, s9 runs
                                                                      the stand-still null policy in the simulator)
  robot  card        path or dict (RobotCard with arms, grippers, reach grids)   s3 skipped
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

SIDECAR = "bmk_provided.json"
PATH_KEYS = {("normalized", "usd"), ("physics", "usd"), ("scene_meta",), ("card",)}


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _abs_paths(d: dict, base: Path) -> dict:
    """relative file paths of a sidecar -> absolute (relative to the sidecar)"""
    d = copy.deepcopy(d)
    for keys in PATH_KEYS:
        cur = d
        for k in keys[:-1]:
            cur = cur.get(k) if isinstance(cur, dict) else None
        last = keys[-1]
        if isinstance(cur, dict) and isinstance(cur.get(last), str) and cur[last] and not Path(cur[last]).is_absolute():
            cur[last] = str((base / cur[last]).resolve())
    return d


def sidecar(path: str) -> Optional[Path]:
    """the sidecar of an input file / directory, or None"""
    if not path:
        return None
    p = Path(path)
    cands = [p / SIDECAR] if p.is_dir() else [p.with_name(p.stem + "." + SIDECAR), p.with_name(SIDECAR)]
    return next((c for c in cands if c.is_file()), None)


def load(path: str, inline: Any = None) -> Dict[str, Any]:
    """sections for one input: sidecar of `path`, then the project's inline dict / JSON path over it"""
    out: Dict[str, Any] = {}
    sc = sidecar(path)
    if sc:
        out = _abs_paths(json.loads(sc.read_text()), sc.parent)
    if isinstance(inline, str) and inline:
        f = Path(inline)
        out = _merge(out, _abs_paths(json.loads(f.read_text()), f.parent))
    elif isinstance(inline, dict):
        out = _merge(out, inline)
    return out


def asset(ctx, a: dict) -> Dict[str, Any]:
    d = load(ctx.local(a.get("path", "")), a.get("provided"))
    if a.get("meta"):                                   # older key: flat AssetMeta fields
        d["normalized"] = _merge(a["meta"], d.get("normalized") or {})
    return d


def asset_by_id(ctx, aid: str) -> Dict[str, Any]:
    a = next((x for x in (getattr(ctx.p, "assets", None) or []) if x.get("id") == aid), None)
    return asset(ctx, a) if a else {}


def scene(ctx) -> Dict[str, Any]:
    s = getattr(ctx.p, "scene", None) or {}
    d = load(ctx.local(s.get("usd", "")), s.get("provided"))
    if s.get("scene_meta"):
        d["scene_meta"] = s["scene_meta"]
    return d


def robot(ctx) -> Dict[str, Any]:
    r = getattr(ctx.p, "robot", None) or {}
    d = load(ctx.local(r.get("urdf") or r.get("usd") or ""), r.get("provided"))
    if r.get("card"):
        d["card"] = r["card"]
    return d


def digest(ctx, what: tuple) -> str:
    """hash of the provided sections a stage reads (part of its cache key); '' when nothing is provided, so the key
    of a project without provided information is the same as before this module existed.
    what: ("asset", section) | ("scene", section) | ("robot", section) items"""
    parts = []
    for kind, sec in what:
        if kind == "asset":
            for a in getattr(ctx.p, "assets", None) or []:
                v = asset(ctx, a).get(sec)
                if v:
                    parts.append([a["id"], sec, v])
        else:
            v = (scene(ctx) if kind == "scene" else robot(ctx)).get(sec)
            if v:
                parts.append([kind, sec, v])
    if not parts:
        return ""
    for p in parts:      # a provided file's content counts, not only its path
        v = p[-1]
        for f in ([v] if isinstance(v, str) else [v.get("usd")] if isinstance(v, dict) else []):
            if isinstance(f, str) and f and Path(f).is_file():
                p.append(hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16])
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]
