"""Writes bmkgen/tests/fixtures/kosmo_tasks.json: four TaskSpecs for the Kosmo tea room, built with the real s4 card
builder so checkpoints / success are exactly what s4 would emit. s5 uses this file while artifacts/s4_tasks/tasks.json
does not exist yet. Surface names are the hand-made ones (wall_counter, T07); `surface_hints` lets s5 find them in a
scene_meta whose surfaces still carry placeholder names (S01..).

    PYTHONPATH=. .venv/bin/python bmkgen/tests/fixtures/make_fixture.py
"""
import json
from pathlib import Path

from bmkgen import rules, templates
from bmkgen.schema import AssetMeta, Joint, TaskSpec
from bmkgen.stages import s4_tasks

HERE = Path(__file__).resolve().parent
HINTS = {"wall_counter": {"xy": [-3.70, -1.0], "top_z": 0.836}, "T07": {"xy": [-8.4, -2.3], "top_z": 0.750}}
DRINKS = ["grape_juice", "orange_juice", "cola"]


def assets():
    a = {k: AssetMeta(k, "x", "y", category=c) for k, c in
         [("orange", "orange"), ("grape_juice", "beverage_bottle"), ("orange_juice", "beverage_bottle"),
          ("cola", "beverage_bottle"), ("shopping_cart", "shopping_cart")]}
    a["microwave"] = AssetMeta("microwave", "x", "y", category="microwave", articulated=True,
                               joints=[Joint("door_hinge", "revolute", (0, 0, 1), 0, 1.85)])
    return a


def spec(template, bindings, mobile, card_id):
    tp = templates.TEMPLATES[template]
    key = "__".join([template] + [("+".join(v) if isinstance(v, list) else str(v)) for v in bindings.values()])
    caps = list(tp["capabilities"]) + (["MOB"] if mobile and "MOB" not in tp["capabilities"] else [])
    s = TaskSpec(task_id=key, template=template, name_zh=key, instructions_zh=[key], instructions_en=[key],
                 bindings=dict(bindings, geo_keys=s4_tasks.GEO_KEYS[template], card_id=card_id, surface_hints=HINTS),
                 skills=list(tp["skills"]), capabilities=caps, requires_mobile=mobile,
                 t_max_s=float(s4_tasks.T_MAX_GUESS[template]), t_hold_s=rules.T_HOLD_S, source={"fixture": "human"})
    cd = s4_tasks.build_card(s, assets())
    s.success, s.checkpoints, s.failure_tags = cd["goal"], cd["steps"], cd["failure_tags"]
    return s


def build():
    return [
        spec("pick_place", {"obj": "orange", "src": "wall_counter", "dst": "T07"}, True, "K90"),
        spec("put_in_container", {"objs": DRINKS, "src": "wall_counter", "container": "shopping_cart"}, False, "K91"),
        spec("push_then_load", {"cart": "shopping_cart", "objs": DRINKS, "src": "wall_counter"}, True, "K92"),
        spec("open_articulated", {"art": "microwave", "joint": "door_hinge"}, False, "K93"),
    ]


if __name__ == "__main__":
    out = HERE / "kosmo_tasks.json"
    out.write_text(json.dumps([s.to_dict() for s in build()], ensure_ascii=False, indent=1))
    print(out)
