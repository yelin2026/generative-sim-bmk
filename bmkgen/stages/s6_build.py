"""s6_build: genie_sim 任务生成（G2 移动版）
Input : layouts, assets, robot card, scene, task cards
Output (same artifacts the hand-written tools/kosmo/g2m/build_*.py produce, names prefixed bmkgen_<project>_):
  GS/config/<sub>.yaml                                  app.physics_step, benchmark{task_name, platform, sub_task_name}
  GS/benchmark/config/eval_tasks/<task>.json            robot{arm, free_base, robot_cfg, robot_init_pose}, scene,
                                                        objects, stages, generalization.init_base, recording_setting
  GS/benchmark/config/llm_task/<sub>/0/scene.usda       foreground objects /World/Objects/<Name> (payload + pose),
                                                        physics overrides copied in with Sdf.CopySpec
                                          scene_info.json, problems.json (ActionSetWaitAny + final StepOut = t_max*30),
                                          instructions.json (instructions + subtask_steps with genie checkers)
  GS/benchmark/config/robot_init_states.py              one marked block per project (idempotent replace)
  <out>/manifest_g2m.json                               per layout {task, spec, platform, bindings, robot, route, ...}
  <out>/contract.yaml                                   bmk contract: ids -> /Workspace/Objects/<Name> prims
(GS = genie_sim/source/geniesim_benchmark/src/geniesim_benchmark; writes only bmkgen_* files + the marked block)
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
