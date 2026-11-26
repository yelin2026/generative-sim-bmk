"""s1_annotate: 资产语义与可操作性标注

Input : s0 meta + normalized USD
Output: artifacts/s1_annotate/<id>.json (AssetMeta complete), renders/<id>_{front,side,top}.png
  category/name/aliases: provided asset.json -> LLM on renders + file name (llm) -> review
  grasps      : provided interaction points -> antipodal sampling on the collider mesh, filtered by the robot's
                gripper width from s3 if available (code); handle parts by name/LLM (llm) -> score
  mass/COM    : solid volume x DENSITY_BY_CATEGORY[category] (code + default -> review if it matters)
  friction    : FRICTION_BY_MATERIAL[material], material from category / LLM (default/llm -> review)
  stable poses: trimesh.poses.compute_stable_poses (code)
  container   : cavity detection by ray casting from above inside the bbox (code) -> inner box
  joints      : handle prim near the moving link's free edge (code) + LLM confirmation from renders
Checks: at least one grasp with width <= gripper max - GRASP_MARGIN_M (else the object is marked non-graspable)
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
    """compute the stage output under ctx.art / "s1_annotate"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s1_annotate")
