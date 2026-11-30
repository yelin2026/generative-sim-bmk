"""Hand-made fixture = the known-good G2m move_orange task in bmkgen's schema (artifacts of s1..s5).

  python -m bmkgen.tests.fixtures.g2m_orange.make_fixture generate <maxinsights>/configs/kosmo_g2m/move_orange.json
        writes artifacts/ here from the hand-made manifest (done once; the JSON files are committed)
  python -m bmkgen.tests.fixtures.g2m_orange.make_fixture install [project.yaml]
        copies artifacts/ into <project out>/artifacts (s6..s9 then run with --only)

Mapping (build_move_orange.py -> bmkgen):
  orange on the wall counter, x -3.70, sphere centre 1 mm + 0.0325 above the counter top 0.836 -> Placement /World/Objects/Orange
  start = grasp stance (aisle x -4.23, orange y + 0.10, yaw 0)       -> Layout.robot_xy / stances.src
  table stance / place point / route                               -> stances.dst / targets.dst / paths.dst
  goal table per layout (T11 T10 T09 T07 T08)                      -> Layout.params.bindings.dst
  grip: top-down, gripper centre 2.4 cm below the sphere centre    -> AssetMeta.grasps[0] (kind top); +1 cm forward is
                                                                      primitives.TOP_GRASP_FWD_M for round objects
  judge: K02 0.2.0 semantics = s4's pick_place card (K10)
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
TASK_ID = "pick_place__orange__wall_counter__T11"
WALL = [[-3.839, -3.584], [-3.236, -3.584], [-3.236, 1.863], [-3.839, 1.863]]
WALL_Z = 0.836
sys.path.insert(0, str(HERE.parents[3]))
from bmkgen import sitecfg  # noqa: E402
ASSETS = sitecfg.path("assets_root")     # site paths.assets_root
ORANGE_USD = f"{ASSETS}/background/kosmo_appliances/assets/fruit/orange/orange.usd"


def generate(manifest_path):
    sys.path.insert(0, str(HERE.parents[3]))
    from bmkgen.schema import AssetMeta, Grasp, Layout, Placement, RobotCard, SceneMeta, Surface, TaskSpec
    from bmkgen.stages.s4_tasks import GEO_KEYS, build_card, _yaml
    from bmkgen.templates import TEMPLATES
    man = json.load(open(manifest_path))
    if ART.exists():
        shutil.rmtree(ART)
    orange = AssetMeta("orange", ORANGE_USD, ORANGE_USD, category="orange", name_zh="橘子", aliases=["orange"],
                       size_m=(0.074, 0.074, 0.064), origin="center", bottom_offset_m=0.0325, mass_kg=0.174,
                       static_friction=0.5, dynamic_friction=0.4, restitution=0.08,
                       grasps=[Grasp((0.0, 0.0, -0.024), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), 0.074, kind="top", source="human")],
                       source={"*": "provided", "grasps": "human"}, notes=["8-GPU host-measured top grasp (README_move_orange.md)"])
    orange.save(ART / "s1_annotate" / "orange.json")
    surfs = [Surface("wall_counter", WALL_Z, WALL, WALL, "counter", source="human")]
    for e in man:
        g = e["bindings"]["geo"]
        surfs.append(Surface(g["goal_table"], g["goal_top_z"], g["goal_polygon"], g["goal_polygon"], "table", source="human"))
    SceneMeta("kosmo_appliances", f"{ASSETS}/background/kosmo_appliances/scene.usda",
              surfaces=surfs, source={"*": "human"}).save(ART / "s2_scene" / "scene_meta.json")
    RobotCard("g2_crsb_90d", f"{ASSETS}/robot/G2_crsB_90d/robot_full_body_collision.usda",
              mobile=True, base="wheeled", control={"control_hz": 30.0, "action": "joint_pos", "arm": "right"},
              source={"*": "human"}).save(ART / "s3_robot" / "robot_card.json")
    tp = TEMPLATES["pick_place"]
    spec = TaskSpec(task_id=TASK_ID, template="pick_place", name_zh="把橘子拿到卡座桌上",
                    instructions_zh=["把水吧台上的橘子拿到卡座桌上"],
                    instructions_en=["Pick up the orange on the bar counter and put it on the booth table."],
                    bindings={"obj": "orange", "src": "wall_counter", "dst": "T11", "geo_keys": GEO_KEYS["pick_place"], "card_id": "K10"},
                    skills=list(tp["skills"]), capabilities=["DEX", "MOB", "SPA", "PLN"], requires_mobile=True,
                    t_max_s=180.0, t_hold_s=2.0, source={"*": "fixture (K02 0.2.0)"})
    card = build_card(spec, {"orange": orange})
    spec.success, spec.checkpoints, spec.failure_tags = card["goal"], card["steps"], card["failure_tags"]
    cp = ART / "s4_tasks" / "cards" / f"{TASK_ID}.yaml"
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(_yaml(card))
    spec.card_yaml = "@OUT@/artifacts/s4_tasks/cards/" + cp.name          # resolved by install
    (ART / "s4_tasks" / "tasks.json").write_text(json.dumps([spec.to_dict()], ensure_ascii=False, indent=1))
    for e in man:
        P = e["plan"]
        Layout(task_id=TASK_ID, name=e["layout"], robot_xy=tuple(P["start"][:2]), robot_yaw_deg=P["start"][2],
               placements=[Placement("/World/Objects/Orange", "orange", (P["orange_xy"][0], P["orange_xy"][1], P["orange_z"]), 0.0,
                                     "wall_counter")],
               stance_xy=tuple(P["grasp_stance"][:2]), stance_yaw_deg=P["grasp_stance"][2],
               params={"bindings": {"dst": e["bindings"]["goal_table"]},
                       "stances": {"src": P["grasp_stance"], "dst": P["stand"]},
                       "paths": {"dst": P["route"][1:]},
                       "targets": {"dst": [P["place_xy"][0], P["place_xy"][1], e["bindings"]["geo"]["goal_top_z"]]}},
               seed=0, checks={"source": "hand-made (build_move_orange.py), 5/5 on the 8-GPU host"}
               ).save(ART / "s5_layout" / TASK_ID / f"{e['layout']}.json")
    print("fixture ->", ART)


def install(project_path=str(HERE / "project.yaml")):
    sys.path.insert(0, str(HERE.parents[3]))
    from bmkgen.pipeline import Project, to_local
    p = Project.load(project_path)
    out = Path(to_local(p.out, p.path_map))
    dst = out / "artifacts"
    for d in ("s1_annotate", "s2_scene", "s3_robot", "s4_tasks", "s5_layout"):
        if (dst / d).exists():
            shutil.rmtree(dst / d)
        shutil.copytree(ART / d, dst / d)
    tf = dst / "s4_tasks" / "tasks.json"
    tf.write_text(tf.read_text().replace("@OUT@", p.out))
    print("installed ->", dst)


if __name__ == "__main__":
    if sys.argv[1] == "generate":
        generate(sys.argv[2])
    else:
        install(*sys.argv[2:])
