"""s8_oracle: 通用参考解（websocket 策略服务 + genie_sim）
Input : genie tasks, tasks (skills), robot card, assets (grasps), layouts (stances, nav paths)
Output: artifacts/s8_oracle/<task>/<layout>_plan.json, runs/<layout>_r{1..3}/ (hook result.json, states)
  planner (code, offline): primitives navigate / grasp / lift / retreat / transit / place / place_in / release /
           follow_joint / hold / push_to -> base waypoints (POSE_DELTA, closed loop on ground truth) + arm
           keyframes -> IK -> precomputed JOINT_ABS trajectories (EEF_ABS tracking failed on G2m)
  server   : bmkgen/oracle_server.py (websocket + msgpack, answers genie --infer-host), reads ground truth from
             BMK_TARGET_FILE, keeps the base still with zero wheels during arm motion, gripper force 4,
             large steps per inference (genie waits for settling before each observation)
  runner   : maxinsights_sim_self tools/bmk_bench.sh with BMK_SPEC / BMK_BINDINGS / BMK_CONTRACT / BMK_CARD_END=1;
             ports 19100 + 50*gpu + 10*layout; ORACLE_RUNS runs, results must match
"""
from __future__ import annotations

from .. import rules  # noqa: F401
from ..schema import *  # noqa: F401,F403

needs_isaac = True
PROJECT_KEYS: list = []      # project sections whose change reruns this stage
CODE_DEPS: list = []         # helper modules (paths relative to bmkgen/) whose change reruns this stage


def provided(ctx) -> bool:
    """True when the project already delivers this stage's output (the stage is then skipped)"""
    return False


def run(ctx) -> dict:
    """compute the stage output under ctx.art / "s8_oracle"; return {"ok": bool, ...summary}"""
    raise NotImplementedError("s8_oracle")
