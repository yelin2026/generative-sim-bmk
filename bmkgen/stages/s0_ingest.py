"""s0_ingest: 资产接入与规范化

Input : project.assets[i] = {id, path, meta?}  (path: .usd/.usda/.usdc/.obj/.glb/.gltf/.stl/.ply/.fbx)
Output: artifacts/s0_ingest/<id>/asset.usda (normalized), artifacts/s0_ingest/<id>/meta.json (AssetMeta, partial)
Per field: provided -> code -> llm -> review
  format      : non-USD mesh -> USD via trimesh+pxr (code). fbx needs the Isaac asset converter (isaac stage) or review
  up axis/unit: read stage metadata (provided); else infer from bbox + LLM look at 3 renders (llm) -> review if unsure
  origin      : keep provided; else bbox centre, record bottom_offset_m (code)
  collider    : provided physics collider kept; else convex hull, or boxes fitted to walls for cavity objects (rules.COLLIDER_*)
  mass/COM    : provided kept; else left empty here and filled by s1 once the category is known
  friction    : provided physics material kept; else filled by s1 (material from category)
  articulation: joints read from USD physics (provided); a mesh with separate door/lid parts -> review (no auto-rigging)
Checks: mass <= MAX_DYNAMIC_MASS_KG, collider not filling a cavity, watertight-ish volume
"""
from __future__ import annotations

from .. import rules  # noqa: F401
from ..schema import *  # noqa: F401,F403

needs_isaac = False
PROJECT_KEYS: list = []      # project sections whose change reruns this stage
CODE_DEPS: list = []         # helper modules (paths relative to bmkgen/) whose change reruns this stage


def provided(ctx) -> bool:
    """True when the project already delivers this stage's output (the stage is then skipped)"""
    return False


def run(ctx) -> dict:
    """compute the stage output under ctx.art / "s0_ingest"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s0_ingest")
