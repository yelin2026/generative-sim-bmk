"""s6_build: 任务场景 USD 生成

Input : layouts, assets, robot card, scene
Output: <out>/tasks/<task_id>/L*.usda (+ <task_id>.usda = L0), relative asset paths, layout_json in customLayerData
  (generalized kosmo/build_tasks.py; pxr only): scene sublayer, physics override layer, robot reference with base-fix
  joint pinned at the start pose, start joint targets, head camera, object references with poses + mass/friction,
  articulation overrides (hinge friction), task block for the runner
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
    """compute the stage output under ctx.art / "s6_build"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s6_build")
