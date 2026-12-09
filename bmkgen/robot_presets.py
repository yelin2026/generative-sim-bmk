"""Robot presets and what the pipeline can do with a robot (its capability level).

Project file:
    robot: {preset: g2}            default (no `robot:` section at all means the same): Agibot G2 mobile, crsB 90d gripper
    robot: {preset: g1}            Unitree G1 + Dex1 gripper (robot plugin robots/unitree_g1; base: fixed = pelvis fixed)
    robot: {preset: r1pro}         a preset of an installed robot plugin (bmkgen/robot_api.py; e.g. robots/galaxea_r1pro:
                                   Galaxea R1 Pro + Wuji Hand 2.2), optionally with plugin: <name>
    robot: {id: my_arm, urdf: ..., usd: ..., provided: ...}   your own robot (see docs/USAGE.md "新机器人")
Keys written next to `preset` override the preset's. A robot section without `preset` is used as written (the
project files written before presets existed name every G2 key and are unchanged by this module).

Capability levels (`level()`):
    kinematic   URDF (+ USD) only: s0..s5 (tasks, judge cards, layouts, reach maps); the simulator stages s6.. are
                skipped with a review item, because nothing can run an episode of this robot
    sim         a simulator backend runs episodes with the evaluate_sim_bmk judge hook: s6..s11 too
Simulator backends (`sim_backend()`):
    genie       genie_sim (Agibot robots; `platform` + `robot_cfg` name the genie robot config)
    g1_isaac    evaluate_sim_bmk tools/g1/run_episode.py (plain Isaac Sim + unitree_g1_loco; robots/unitree_g1)
    <plugin>    backends of robot plugins (their sim_backends; e.g. r1pro_isaac of robots/galaxea_r1pro)
    None        none known -> kinematic
A robot section picks its backend with `sim: genie | g1_isaac | none`; without it G2 (platform g2_*) -> genie,
the g1 preset -> g1_isaac, a plugin preset -> its `sim` key, anything else -> none.

This file is orchestration (bmkgen/pipeline.py _NOT_INPUTS): the expanded robot section is a hashed project key of
the stages that use it, so a preset change still reruns what depends on it.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Optional

G2 = {
    "id": "g2_crsb_90d",
    "platform": "g2_crsb_90d",
    "robot_cfg": "G2_crsB_90d_wbc.json",
    "urdf": "{genie_sim}/source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf",
    "usd": "{assets_root}/robot/G2_crsB_90d/robot_full_body_collision.usda",
    "mobile": True,
}

PRESETS: Dict[str, Dict[str, Any]] = {"g2": G2}     # core robots; more presets come from robot plugins
DEFAULT_PRESET = "g2"
SIM_STAGES = ("s6_build", "s7_physics", "s8_oracle", "s9_judge", "s10_variants", "s11_freeze")
IMPLEMENTED_BACKENDS = ("genie",)     # g1_isaac: being added (docs/G1_PLAN.md); until then G1 runs as kinematic


def expand(robot: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """the robot section with its preset filled in; no section -> the default preset"""
    if not robot:
        return copy.deepcopy(PRESETS[DEFAULT_PRESET]) | {"preset": DEFAULT_PRESET}
    r = dict(robot)
    name = r.get("preset")
    if not name:
        return r
    if name not in PRESETS:
        from . import robot_api
        plug = robot_api.get(r["plugin"]) if r.get("plugin") else robot_api.find_preset(name)[0]
        if plug is None or name not in plug.presets:
            raise ValueError(f"robot.preset '{name}': unknown (core: {', '.join(PRESETS)}; plugins: "
                             f"{ {p.name: sorted(p.presets) for p in robot_api.discover().values()} })")
        out = copy.deepcopy(plug.presets[name])
        out.update(r)
        return plug.expand_robot(out)
    out = copy.deepcopy(PRESETS[name])
    out.update(r)
    return out


def kind(robot: Dict[str, Any]) -> str:
    """g2 | g1 | <plugin kind, e.g. r1pro> | generic (from the section; s3 also recognises a G2 by its URDF joints)"""
    k = robot.get("kind")
    if k:
        return k
    if str(robot.get("platform", "")).lower().startswith("g2") or "G2_crsB" in str(robot.get("urdf", "")):
        return "g2"
    return "generic"


def sim_backend(robot: Dict[str, Any]) -> Optional[str]:
    s = robot.get("sim")
    if s:
        return None if str(s).lower() in ("none", "off", "false") else str(s)
    k = kind(robot)
    if k == "g2":
        return "genie"
    return None


def level(robot: Dict[str, Any]) -> str:
    """sim when a backend that this checkout implements can run the robot, else kinematic"""
    return "sim" if sim_backend(robot) in IMPLEMENTED_BACKENDS else "kinematic"


def why_kinematic(robot: Dict[str, Any]) -> str:
    b = sim_backend(robot)
    if b is None:
        return ("no simulator backend for this robot (robot.sim not set; only G2 runs in genie_sim): the pipeline stops "
                "after s5 (tasks, judge cards, layouts, reach maps). Set robot.sim to a backend that can run it")
    return f"simulator backend '{b}' is not implemented in this checkout yet: the pipeline stops after s5"


# backends whose task files this checkout builds (s6) although its episodes run elsewhere: G1 task USDs are built by
# s6 (robots/g1_task.py); the episodes (reference solution, null policies) run through tools/g1_accept.py
# robot plugins add theirs (RobotPlugin.sim_backends; R1 Pro: r1pro_isaac, episodes through the plugin's r1_accept.py)
BUILD_ONLY: Dict[str, tuple] = {}    # core backends built here only; plugins: RobotPlugin.sim_backends (G1 g1_isaac, R1 Pro r1pro_isaac)


def builds_here(robot: Dict[str, Any], stage: str) -> bool:
    b = sim_backend(robot) or ""
    if not b:
        return False
    if b in BUILD_ONLY:
        return stage in BUILD_ONLY[b]
    from . import robot_api
    return stage in robot_api.build_only().get(b, ())
