"""Shared data model of the BMK generator.

Every artifact a stage writes is one of these dataclasses, stored as JSON under <out>/artifacts/.
Every field that can come from several places carries its provenance in `source`:
  "provided" - read from the asset / scene package as delivered (stage skipped for that field)
  "code"     - computed by a deterministic code path (geometry, raycast, IK, physics)
  "llm"      - proposed by the language model (must be checked by code or queued for review)
  "human"    - entered / confirmed by a person through the review queue
  "default"  - a rule-of-thumb default from rules.py (always queued for review if it matters)
"""
from __future__ import annotations

import dataclasses as dc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

Vec3 = Tuple[float, float, float]
Poly = List[Tuple[float, float]]


def _clean(o):
    if dc.is_dataclass(o):
        return {k: _clean(v) for k, v in dc.asdict(o).items()}
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, float):
        return round(o, 6)
    return o


class Record:
    """mixin: json round trip for dataclasses (nested dataclasses rebuilt by the classmethod `load`)"""

    def to_dict(self) -> dict:
        return _clean(self)

    def save(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1))
        return p

    @classmethod
    def from_dict(cls, d: dict):
        kw = {}
        hints = {f.name: f for f in dc.fields(cls)}
        for k, v in d.items():
            if k not in hints:
                continue
            sub = _NESTED.get((cls.__name__, k))
            if sub is not None and v is not None:
                if isinstance(v, list):
                    v = [sub.from_dict(x) for x in v]
                elif isinstance(v, dict) and sub is not dict:
                    v = sub.from_dict(v) if not _NESTED_IS_MAP.get((cls.__name__, k)) else {kk: sub.from_dict(vv) for kk, vv in v.items()}
            kw[k] = v
        return cls(**kw)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


# ----------------------------------------------------------------------------- assets
@dc.dataclass
class Grasp(Record):
    """grasp in the object frame: palm/gripper centre position, approach direction (unit, pointing from the
    gripper towards the object), closing axis (unit) and the jaw opening it needs"""
    pos: Vec3
    approach: Vec3
    closing: Vec3
    width_m: float
    kind: str = "pinch"            # pinch | wrap | handle | top
    score: float = 1.0
    source: str = "code"


@dc.dataclass
class Joint(Record):
    name: str
    kind: str                      # revolute | prismatic
    axis: Vec3
    lo: float                      # rad or m
    hi: float
    damping: Optional[float] = None
    friction: Optional[float] = None
    handle_prim: Optional[str] = None
    source: str = "provided"


@dc.dataclass
class AssetMeta(Record):
    """one object asset after ingest + annotation (stage s0/s1)"""
    asset_id: str
    src: str                       # file as delivered (usd / obj / glb / stl / ply)
    usd: str                       # normalized USD: Z up, metres, origin = bbox centre (or provided), root = rigid body
    category: str = "unknown"
    name_zh: str = ""
    aliases: List[str] = dc.field(default_factory=list)
    size_m: Vec3 = (0.0, 0.0, 0.0)            # aligned bbox in the normalized frame
    origin: str = "center"                     # center | bottom
    bottom_offset_m: float = 0.0               # origin height above the resting face (for placing on a surface)
    mass_kg: float = 0.0
    com: Vec3 = (0.0, 0.0, 0.0)
    static_friction: float = 0.0
    dynamic_friction: float = 0.0
    restitution: float = 0.0
    collider: str = "convex_hull"              # convex_hull | boxes | convex_decomposition | mesh(static only)
    articulated: bool = False
    joints: List[Joint] = dc.field(default_factory=list)
    grasps: List[Grasp] = dc.field(default_factory=list)
    stable_poses: List[List[float]] = dc.field(default_factory=list)   # 4x4 row-major, most probable first
    container_inner: Optional[dict] = None     # {"lo": [x,y,z], "hi": [x,y,z]} inner cavity in the object frame
    source: Dict[str, str] = dc.field(default_factory=dict)            # field -> provided|code|llm|human|default
    notes: List[str] = dc.field(default_factory=list)
    # s1 physics estimate: LLM material votes -> mass / friction / restitution as {lo, nominal, hi} + uncertainty
    # (bmkgen/phys_ranges.estimate); computed for every asset, used where the asset provides no value
    phys: Dict[str, Any] = dc.field(default_factory=dict)


# ----------------------------------------------------------------------------- scene
@dc.dataclass
class Surface(Record):
    name: str
    top_z: float
    polygon: Poly                  # world xy outline of the support face
    free_polygon: Poly             # part of it that is free to place things on (scan clutter removed)
    kind: str = "table"            # counter | table | shelf | floor
    source: str = "code"


@dc.dataclass
class Furniture(Record):
    name: str
    footprint: Poly
    height: float
    source: str = "code"


@dc.dataclass
class SceneObject(Record):
    """an object instance already placed in the delivered scene (e.g. microwave on the counter)"""
    prim: str
    asset_id: str
    pose: List[float]              # 4x4 row-major world pose
    support: str = ""              # surface name it stands on
    movable: bool = True


@dc.dataclass
class SceneMeta(Record):
    """the machine-readable scene description of the report (scene_meta.json)"""
    scene_id: str
    scene_usd: str
    collision_usd: str = ""
    units: str = "m"
    up_axis: str = "Z"
    floor_z: float = 0.0
    surfaces: List[Surface] = dc.field(default_factory=list)
    walkable: List[Poly] = dc.field(default_factory=list)       # free floor (robot / cart can stand here)
    furniture: List[Furniture] = dc.field(default_factory=list)
    objects: List[SceneObject] = dc.field(default_factory=list)
    removed_from_scan: List[str] = dc.field(default_factory=list)
    source: Dict[str, str] = dc.field(default_factory=dict)


# ----------------------------------------------------------------------------- robot
@dc.dataclass
class ArmChain(Record):
    name: str                      # e.g. right_arm
    base_link: str                 # pelvis / torso
    joints: List[str]              # base -> tip, waist joints included if they move the arm
    ee_link: str
    ee_offset: List[float]         # 4x4 row-major, tool centre in the ee_link frame
    tuck: Dict[str, float] = dc.field(default_factory=dict)     # safe folded posture (rad)


@dc.dataclass
class Gripper(Record):
    kind: str                      # parallel | dex3 | suction | ...
    joints: List[str]
    max_width_m: float
    min_width_m: float = 0.0
    max_force_n: Optional[float] = None
    finger_length_m: Optional[float] = None
    source: str = "code"


@dc.dataclass
class RobotCard(Record):
    """robot capability card (report section 4); `todo` lists fields still to be confirmed"""
    robot_id: str
    usd: str
    urdf: str = ""
    root_prim: str = "/World/Robot"
    mobile: bool = False                       # can walk / drive IN THE SIMULATOR (not just on paper)
    base: str = "fixed"                        # fixed | floating_teleport | wheeled | legged_policy
    base_height_m: float = 0.0                 # pelvis / base frame height when standing
    footprint_radius_m: float = 0.25
    arms: List[ArmChain] = dc.field(default_factory=list)
    grippers: Dict[str, Gripper] = dc.field(default_factory=dict)  # arm name -> gripper
    reach: Dict[str, Any] = dc.field(default_factory=dict)         # arm -> {"grid": path, "summary": {...}}
    control: Dict[str, Any] = dc.field(default_factory=dict)       # {"physics_hz":120,"control_hz":30,"action":"joint_pos",...}
    cameras: List[dict] = dc.field(default_factory=list)
    spec_sheet: Dict[str, Any] = dc.field(default_factory=dict)    # official numbers (LLM lookup / human), with sources
    source: Dict[str, str] = dc.field(default_factory=dict)
    todo: List[str] = dc.field(default_factory=list)


# ----------------------------------------------------------------------------- tasks / layouts
@dc.dataclass
class TaskSpec(Record):
    """one benchmark task instantiated from a template (stage s4)"""
    task_id: str                   # e.g. pick_place__orange__wall_counter__T07
    template: str                  # pick_place | put_in_container | open_articulated | push_to_then_load
    name_zh: str
    instructions_zh: List[str]
    instructions_en: List[str]
    bindings: Dict[str, Any]       # template params: {"obj": asset_id, "src": surface, "dst": surface, ...}
    skills: List[str]              # primitive sequence the oracle will run
    capabilities: List[str]        # DEX MOB SPA PLN ...
    requires_mobile: bool = False
    success: Dict[str, Any] = dc.field(default_factory=dict)   # predicate tree in the bmk spec dialect
    checkpoints: List[dict] = dc.field(default_factory=list)
    failure_tags: Dict[str, Any] = dc.field(default_factory=dict)
    t_max_s: float = 90.0
    t_hold_s: float = 2.0
    card_yaml: str = ""            # path of the generated specs/tasks card
    source: Dict[str, str] = dc.field(default_factory=dict)


@dc.dataclass
class Placement(Record):
    prim: str                      # /World/Objects/<name>
    asset_id: str
    xyz: Vec3
    yaw_deg: float
    support: str = ""


@dc.dataclass
class Layout(Record):
    task_id: str
    name: str                      # L0..Ln or L4_s0007
    robot_xy: Tuple[float, float]
    robot_yaw_deg: float
    placements: List[Placement]
    stance_xy: Optional[Tuple[float, float]] = None     # where the oracle operates (may differ from start)
    stance_yaw_deg: Optional[float] = None
    params: Dict[str, Any] = dc.field(default_factory=dict)   # template extras (goal table, door, ...)
    seed: Optional[int] = None
    parent: Optional[str] = None   # variants: the base layout
    checks: Dict[str, Any] = dc.field(default_factory=dict)   # static check results (reach, clearance, t0 judge, robust)
    usd: str = ""


@dc.dataclass
class CheckResult(Record):
    name: str
    ok: bool
    detail: Dict[str, Any] = dc.field(default_factory=dict)
    needs_review: bool = False


_NESTED = {
    ("AssetMeta", "joints"): Joint, ("AssetMeta", "grasps"): Grasp,
    ("SceneMeta", "surfaces"): Surface, ("SceneMeta", "furniture"): Furniture, ("SceneMeta", "objects"): SceneObject,
    ("RobotCard", "arms"): ArmChain, ("RobotCard", "grippers"): Gripper,
    ("Layout", "placements"): Placement,
}
_NESTED_IS_MAP = {("RobotCard", "grippers"): True}
