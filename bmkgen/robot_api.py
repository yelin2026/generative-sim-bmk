"""Robot plugins: robot-specific code that lives outside create_bmk (git submodules under robots/, or any importable
package), loaded by name from the project file.

Project yaml:
    robot: {plugin: galaxea_r1pro, preset: r1pro}      # plugin by name + one of its presets
    robot: {preset: r1pro}                              # the same: the installed plugin that offers preset r1pro
    robot: {hand: sharpa}                               # the plugin that offers hand sharpa (agibot_g2): G2 + dexterous hand
    (no robot section / preset g2 / own URDF)          # core robots: no plugin is imported at all (behaviour of main)

Where plugins come from (discover()):
    <create_bmk>/robots/<dir>/bmk_robot_*/__init__.py    one package per submodule repo, e.g. robots/galaxea_r1pro
    BMKGEN_ROBOT_PLUGINS=<dir or module>[:<dir or module>...]   more plugin repos / installed packages
Each package exposes PLUGIN, a RobotPlugin subclass instance. A plugin package imports the core as `bmkgen.*` (absolute
imports); the core never imports a plugin module by name.

Hooks (every hook may return None / do nothing: the core then does what it does for its own robots). A plugin owns a
robot section when the section names it (robot.plugin), its preset, its robot.kind or its robot.hand (plugin_for()).
    project      presets{name: robot section}, expand_robot(robot) before the site paths are filled in,
                 finalize_project(d) after (hand presets fill robot_cfg / usd / urdf / provided card, grip forces)
    capability   sim_backends{backend: stages built here}: s6 builds the task files, the episodes run elsewhere
    s1b          s1b_rig(ctx, card, cfg)                gripper / hand rig of the physics grasp tests
    s3           s3_profile(ctx, robot, urdf)           arm chains, grippers, init posture (= s3_robot._g2_profile keys);
                                                        None = the core profiles, and none of the s3 hooks below run
                 s3_base(ctx, robot, card, src)         card.mobile / base / base_height_m / footprint_radius_m
                 s3_check_usd_z                         compare the wheel base height with the USD root z (bool)
                 s3_gripper(ctx, robot, side, g)        (schema.Gripper, s1 width dict) or None = measured from the URDF
                 s3_control(ctx, robot, prof, usd_z)    card.control (runner, actions, rates) or None = generic
                 s3_default_urdf(robot), s3_urdf_ref(robot)   kinematic URDF when the section has none / what the card stores
                 s3_cameras(ctx, robot)                 camera list of the card
                 s3_fk_note(robot)                      why FK is not compared with the simulator (review text)
                 s3_spec_sheet(ctx, robot, card)        measured spec sheet values (footprint_m)
    s5           stance_geom{kind: geometry}            stance / item geometry of the store samplers without an IRM
                 (bmkgen/robots/g1_layouts.GEOM), uses_stance_samplers(robot)
    s5           s5_samplers{sampler: fn(S, tp)}       own layout samplers of capability sampler names (cap_tasks.sample;
                                                        no IRM restance after them), e.g. Franka Panda fixed mounts
                 s5_setup(world)                        plan model name, stance ring, cfg switches
                 s5_plan_check(world, task, layout)     reference-solution feasibility of a layout
                 s5_accept_check(world, task, layout)   last check before a layout is accepted (serial, in _fold):
                                                        None = keep, else the failed plan check (R1 Pro: cuRobo pre-plan)
    s6           s6_build(ctx, tasks, keep, scene, assets, card, errors)   task files + manifest + plans
    oracle       oracle_server, episode_script          paths (relative to the plugin repo) of the reference-solution
                                                        server and the one-episode launcher (tools/*_accept.py)
    hands        hands{name: preset}, hand_model(name) -> {wmax_m, w_open_m, grip_q_closed, sides.<side>.{e2c, tips}},
                 hand_rig(name, usd, side, force), hand_robot_defaults(name, assets_root) (bmkgen/dexhand.py uses them)
    export       export(project_path, task_id, **kw)    evaluation package of a BMK of this robot
Stage input hashes include the digest of the plugin a project uses (pipeline._hash_inputs: code_files()).
This file is dispatch only (pipeline._NOT_INPUTS)."""
from __future__ import annotations

import hashlib
import importlib
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
ROBOTS_DIR = REPO / "robots"                  # git submodules, one plugin repo each
ENV = "BMKGEN_ROBOT_PLUGINS"
CORE_KINDS = ("g2", "generic")          # robot.kind values the core handles itself
CORE_PRESETS = ("g2",)


class RobotPlugin:
    """base class: every hook is a no-op (core behaviour)"""
    name: str = ""
    presets: Dict[str, Dict[str, Any]] = {}
    kinds: tuple = ()
    hands: Dict[str, Dict[str, Any]] = {}
    sim_backends: Dict[str, tuple] = {}
    stance_geom: Dict[str, Dict[str, Any]] = {}
    s5_samplers: Dict[str, Any] = {}          # capability sampler name -> fn(S, tp) -> Layout (replaces the core one)
    oracle_server: Optional[str] = None
    episode_script: Optional[str] = None
    package_dir: Optional[Path] = None       # set by the loader: the plugin package (bmk_robot_*)

    # ------------------------------------------------------------------ files
    @property
    def root(self) -> Path:
        """the plugin repo (the dir holding the package)"""
        return Path(self.package_dir).parent if self.package_dir else REPO

    def code_files(self) -> List[Path]:
        """files whose content changes stage results (hashed into stage inputs, shipped to remote s5 hosts)"""
        if not self.package_dir:
            return []
        return sorted(f for f in Path(self.package_dir).rglob("*") if f.is_file() and "__pycache__" not in f.parts
                      and f.suffix in (".py", ".json", ".yaml", ".urdf", ".usda", ".txt"))

    def digest(self) -> str:
        if getattr(self, "_digest", None):
            return self._digest
        h = hashlib.sha256(self.name.encode())
        base = Path(self.package_dir) if self.package_dir else REPO
        for f in self.code_files():
            h.update(str(f.relative_to(base)).encode())
            h.update(f.read_bytes())
        self._digest = h.hexdigest()[:16]
        return self._digest

    # ------------------------------------------------------------------ ownership
    def owns(self, robot: Optional[dict]) -> bool:
        r = robot or {}
        if r.get("plugin"):
            return r["plugin"] == self.name
        return (r.get("kind") in self.kinds) or (str(r.get("hand") or "").lower() in self.hands)

    def owns_kind(self, robot: Optional[dict]) -> bool:
        """the robot's stage logic (s3 / s5 / s6 ...) is this plugin's (not only an end effector on a core robot)"""
        return (robot or {}).get("kind") in self.kinds

    # ------------------------------------------------------------------ project
    def expand_robot(self, robot: dict) -> dict:
        return robot

    def finalize_project(self, d: dict) -> dict:
        return d

    # ------------------------------------------------------------------ stages (None = core behaviour)
    def s1b_rig(self, ctx, card, cfg) -> Optional[dict]:
        return None

    def s3_profile(self, ctx, robot, urdf) -> Optional[dict]:
        return None

    s3_check_usd_z: bool = True

    def s3_base(self, ctx, robot, card, src) -> None:
        return None

    def s3_gripper(self, ctx, robot, side, g):
        return None

    def s3_control(self, ctx, robot, prof, usd_z) -> Optional[dict]:
        return None

    def s3_spec_sheet(self, ctx, robot, card) -> None:
        return None

    def s3_default_urdf(self, robot) -> Optional[str]:
        return None

    def s3_urdf_ref(self, robot) -> Optional[str]:
        return None

    def s3_cameras(self, ctx, robot) -> list:
        return []

    def s3_fk_note(self, robot) -> Optional[str]:
        return None

    def uses_stance_samplers(self, robot) -> bool:
        return (robot or {}).get("kind") in self.stance_geom

    def s5_setup(self, world) -> None:
        return None

    def s5_plan_check(self, world, task, layout) -> Optional[dict]:
        return None

    def s5_accept_check(self, world, task, layout) -> Optional[dict]:
        return None

    def s6_build(self, ctx, tasks, keep, scene, assets, card, errors) -> Optional[dict]:
        return None

    # ------------------------------------------------------------------ hands
    def hand_model(self, name: str) -> dict:
        raise KeyError(name)

    def hand_rig(self, name: str, usd: str, side: str = "right", force: Optional[float] = None) -> dict:
        raise KeyError(name)

    def hand_robot_defaults(self, name: str, assets: Optional[str] = None) -> dict:
        return {}

    # ------------------------------------------------------------------ export
    def export(self, project_path: str, task_id: str, **kw) -> dict:
        raise NotImplementedError(f"plugin {self.name}: no evaluation package export")


# ============================================================================ registry
_PLUGINS: Optional[Dict[str, RobotPlugin]] = None
_KEY: tuple = ()
_ERRORS: Dict[str, str] = {}


def _load_package(mod_name: str, path_dir: Optional[Path] = None) -> Optional[RobotPlugin]:
    if path_dir is not None and str(path_dir) not in sys.path:
        sys.path.insert(0, str(path_dir))
    try:
        m = importlib.import_module(mod_name)
    except Exception as e:  # noqa: BLE001 - one broken plugin must not stop the others (reported on use)
        _ERRORS[mod_name] = f"{type(e).__name__}: {e}"
        return None
    p = getattr(m, "PLUGIN", None)
    if not isinstance(p, RobotPlugin):
        _ERRORS[mod_name] = "module has no PLUGIN (a bmkgen.robot_api.RobotPlugin instance)"
        return None
    p.package_dir = Path(m.__file__).resolve().parent
    return p


def _scan_dir(d: Path) -> List[RobotPlugin]:
    out = []
    for init in sorted(d.glob("bmk_robot_*/__init__.py")):
        p = _load_package(init.parent.name, d)
        if p is not None:
            out.append(p)
    return out


def discover(refresh: bool = False) -> Dict[str, RobotPlugin]:
    """name -> plugin of every plugin found (robots/*/ submodules, then BMKGEN_ROBOT_PLUGINS)"""
    global _PLUGINS, _KEY
    key = (os.environ.get(ENV, ""), str(ROBOTS_DIR))      # rescan when the search path changed
    if _PLUGINS is not None and not refresh and key == _KEY:
        return _PLUGINS
    _KEY = key
    found: List[RobotPlugin] = []
    if ROBOTS_DIR.is_dir():
        for d in sorted(ROBOTS_DIR.iterdir()):
            if d.is_dir():
                found += _scan_dir(d)
    for ent in [e for e in os.environ.get(ENV, "").split(os.pathsep) if e]:
        pth = Path(os.path.expanduser(ent))
        if pth.is_dir():
            found += _scan_dir(pth) if not (pth / "__init__.py").exists() else \
                [x for x in [_load_package(pth.name, pth.parent)] if x is not None]
        else:
            found += [x for x in [_load_package(ent)] if x is not None]
    _PLUGINS = {}
    for p in found:
        _PLUGINS.setdefault(p.name, p)      # the first one wins (robots/ before the env)
    return _PLUGINS


def get(name: str) -> RobotPlugin:
    ps = discover()
    if name not in ps:
        err = "; ".join(f"{k}: {v}" for k, v in _ERRORS.items())
        raise LookupError(f"robot plugin {name!r} is not installed (found: {sorted(ps) or 'none'}; "
                          f"git submodule update --init robots/ or {ENV}=<plugin repo>){'; load errors: ' + err if err else ''}")
    return ps[name]


def _core_only(robot: Optional[dict]) -> bool:
    r = robot or {}
    return (not r.get("plugin") and str(r.get("hand") or "gripper").lower() == "gripper"
            and (r.get("kind") in (None, "") + CORE_KINDS)
            and (r.get("preset") in (None, "") + CORE_PRESETS))


def plugin_for(robot: Optional[dict]) -> Optional[RobotPlugin]:
    """the plugin owning this robot section, None for the core robots (no plugin is imported for those)"""
    if _core_only(robot):
        return None
    r = robot or {}
    if r.get("plugin"):
        return get(str(r["plugin"]))
    ps = list(discover().values())
    for p in ps:                       # the robot (kind / preset) first: a hand name never moves a robot to another plugin
        if r.get("kind") in p.kinds or (r.get("preset") and r["preset"] in p.presets):
            return p
    for p in ps:
        if p.owns(r):
            return p
    if r.get("hand") and str(r["hand"]).lower() != "gripper":
        raise LookupError(f"robot.hand {r['hand']!r}: no installed robot plugin offers it ({sorted(discover())})")
    if r.get("kind") not in (None, "") + CORE_KINDS:
        raise LookupError(f"robot.kind {r['kind']!r}: no installed robot plugin handles it ({sorted(discover())})")
    return None


def stage_plugin(robot: Optional[dict]) -> Optional[RobotPlugin]:
    """the plugin when it owns the robot's stage logic (not only a hand on the core G2)"""
    p = plugin_for(robot)
    return p if p is not None and p.owns_kind(robot) else None


def find_preset(name: str):
    """(plugin, preset dict) of the installed plugin that offers robot.preset `name`"""
    for p in discover().values():
        if name in p.presets:
            return p, p.presets[name]
    return None, None


def find_hand(name: str):
    for p in discover().values():
        if name in p.hands:
            return p, p.hands[name]
    return None, None


def stance_geom(kind: str) -> Optional[dict]:
    if kind in (None, "") + CORE_KINDS:
        return None
    for p in discover().values():
        if kind in p.stance_geom:
            return p.stance_geom[kind]
    return None


def build_only() -> Dict[str, tuple]:
    out: Dict[str, tuple] = {}
    for p in discover().values():
        out.update(p.sim_backends)
    return out


def digest_for(robot: Optional[dict]) -> str:
    """'' for core robots (stage hashes as before), else plugin name + content digest"""
    p = plugin_for(robot)
    return f"{p.name}:{p.digest()}" if p is not None else ""


def plugin_code_entries() -> List[tuple]:
    """(path relative to the create_bmk root, bytes) of the plugin packages under robots/ (robots/*/bmk_robot_*/), found
    without importing them: s5_remote / s1b_remote ship them next to bmkgen/ so a remote run finds the same plugins"""
    out = []
    if not ROBOTS_DIR.is_dir():
        return out
    for pkg in sorted(ROBOTS_DIR.glob("*/bmk_robot_*")):
        if not (pkg / "__init__.py").is_file():
            continue
        for f in sorted(pkg.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix in (".py", ".json", ".yaml", ".urdf", ".usda", ".txt"):
                out.append((str(f.relative_to(REPO)), f.read_bytes()))
    return out
