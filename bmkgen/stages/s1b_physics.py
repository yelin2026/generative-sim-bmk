"""s1b_physics: 物理参数估计与仿真验证
Input : s1 AssetMeta (category, size, collider, grasps, joints, container), robot card (gripper), rules
Output: artifacts/s1b_physics/<id>.json  {params: {mass_kg, com, static/dynamic friction, restitution, damping,
                                           hinge friction, ...} each with source + bounds, tests: {...}, calibrated: bool}
        artifacts/s1b_physics/<id>/physics.usda  thin override layer the later stages use instead of s1's values
Per parameter: provided (asset physics) -> code estimate -> LLM estimate -> combine -> verify in simulation -> calibrate
  estimate (code)  : mass = solid volume x density(category), COM from the mesh, friction / restitution from the
                     material table (rules.DENSITY_BY_CATEGORY / FRICTION_BY_MATERIAL)
  estimate (LLM)   : typical real-world mass, material, friction pair, restitution for this object type and size
                     (Gemini, JSON schema, optional web lookup); code checks plausibility (density 50-3000 kg/m3,
                     mu 0.05-1.2, restitution 0-0.6) and combines (provided > agreeing estimates > code)
  verify (Isaac)   : isolated scene per asset, tests chosen by what the object is used for:
     settle      - drop 1 cm on a table: comes to rest, no jitter, no penetration (every object)
     incline     - tilt the support until it slides: slide angle consistent with the set static friction
     grasp_hold  - robot gripper (G2 90d, rules.GRIPPER_FORCE_DEFAULT) closes on each top grasp, lifts 10 cm,
                   holds 3 s, shakes: slip < 5 mm, rotation < 5 deg (graspable objects)
     carry       - base-like acceleration 1 m/s^2 while held: no drop
     place_roll  - release 3 cm above a table: displacement < 2 cm within 2 s (round objects!)
     door_force  - articulated: pulling force on the handle needed to open 60 deg in 5-40 N; door does not drift
                   by itself in 2 s with the table tilted 1 deg
     push        - wheeled container: horizontal force that moves it < 60 N, no tipping at 0.5 m/s
  calibrate        : a failing test adjusts the responsible parameter inside its bounds (friction up for slip,
                     hinge friction up for drift, mass / floor friction down for a cart that does not move) and
                     reruns the test; max 3 rounds; unresolved -> review item (blocking for task-critical objects)
Reuses the ideas of maxinsights_sim_self kosmo/physics (BMK1: grasp_test, place_test, g2_gripper_test).
"""
from __future__ import annotations

from .. import rules  # noqa: F401
from ..schema import *  # noqa: F401,F403

needs_isaac = True
USES_LLM = True
PROJECT_KEYS: list = ["physics"]
CODE_DEPS: list = []


def provided(ctx) -> bool:
    return False


def run(ctx) -> dict:
    raise NotImplementedError("s1b_physics")
