"""s3_robot: 机器人能力卡与可达图

Input : project.robot {id, usd, urdf?, card?, mobile?, arms?}
Output: artifacts/s3_robot/robot_card.json (RobotCard), reach_<arm>.npz (+ png slices), spec_sheet.json
provided(): project.robot.card given and complete -> skipped
  kinematic chains: from USD physics joints / URDF (code); which joints form each arm + tool frame:
                    name heuristics (left_/right_, wrist, hand) -> LLM over the joint list (llm) -> review
  gripper     : finger joint limits x geometry -> max width (code)
  reach map   : sample positions on a grid in the base frame, IK with waist search WAIST_YAW_SEARCH_DEG for the
                top / side approach -> reachable mask + residuals (code). This is the main input of s5
  mobile/base : project flag (provided) else assume fixed + review item (blocking for tasks that need walking)
  spec sheet  : LLM with web search fills the template (official speed, payload, gripper force, DoF, sensors,
                control interfaces) with source URLs (llm) -> every field stays `todo` until a person accepts it
  control     : physics/control Hz, action space, cameras from the runner config (provided) else rules defaults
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
    """compute the stage output under ctx.art / "s3_robot"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s3_robot")
