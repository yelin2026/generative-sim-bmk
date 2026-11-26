"""s3_robot: 机器人能力卡与可达图（v1: Agibot G2 crsB 90d, mobile）
Input : project.robot {id, platform, robot_cfg, urdf, usd, mobile, card?}
Output: artifacts/s3_robot/robot_card.json (RobotCard), reach_<arm>.npz (+ png slices), spec_sheet.json
provided(): project.robot.card given and complete -> skipped
  chains     : from the URDF (code): body joints idx01-05, arms idx21-27 / idx61-67, ee gripper_{l,r}_center_link;
               generic robots: name heuristics -> LLM over the joint list (llm) -> review
  gripper    : gp_90d angular gripper, control joints idx32/idx72, command 0 open .. -0.909 closed; max width from
               finger geometry at the open limit (code)
  base       : free wheeled base, POSE_DELTA [dx,dy,dyaw]; footprint ~0.75 x 0.64 m from the URDF base links (code)
  IK         : genie HardIKFKSolver(robot_cfg) + WaistChain when importable (inside geniesim4), else own DLS on the
               URDF chain (kin.py); elbow constraint y <= -0.17 (IK ignores self collision)
  reach map  : base-frame grid x height, top / side approach, body joints searched -> reachable mask + residuals
  control    : physics 120 Hz (genie app physics_step 60), control 30 Hz, actions EEF_ABS / JOINT_ABS / wheels;
               cameras head_front, Left, Right (from the genie task template)
  spec sheet : Claude Code with web search fills the official-spec template (speed, payload, gripper force, DoF,
               sensors, interfaces) with source URLs (llm) -> every field `todo` until a person accepts it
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
