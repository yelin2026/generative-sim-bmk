"""s4_tasks: 任务生成

Input : s1 assets, s2 scene, s3 robot card, project.tasks {templates, include, exclude, max_tasks}
Output: artifacts/s4_tasks/tasks.json (list[TaskSpec]), cards/<task_id>.yaml (judge card in the bmk spec dialect)
  1. enumerate (code): templates.py x graspable assets x surfaces/containers/articulated objects, filtered by
     capability (object width vs gripper, needs walking vs robot.mobile, reach map coverage of the surface)
  2. rank + write language (llm): pick a diverse set, write zh/en instructions and names; without LLM the
     template's own instruction patterns are used (code)
  3. judge card (code): the template fills success / checkpoints / failure tags / violations; thresholds from rules
  4. task freeze: tasks.json hash is what every later stage depends on (rules.FREEZE_TASK_BEFORE_LAYOUT)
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
    """compute the stage output under ctx.art / "s4_tasks"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s4_tasks")
