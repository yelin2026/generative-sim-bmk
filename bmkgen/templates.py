"""Task templates: skill x object x place.

A template says which bindings it needs, which robot capability, which oracle primitives run, how the
judge card looks and how instructions are phrased. s4 instantiates them over the annotated scene.
Templates are data; adding one = adding an entry here (+ a primitive in primitives.py if it needs a new motion).

Mobility is first-class (the target is a supermarket): `mobile` = the template always moves the base between
manipulation steps (navigate primitive on the walkable grid); "auto" = mobile when the sites are not reachable
from one stance. s4 keeps at least project.tasks.require_mobile_share of the tasks mobile.
Articulated objects: cabinets and microwaves only in v1 (revolute doors with a handle).
Fluids (pour): genie_sim's baked PBD fluid starts in a source container named in the project (tasks.pour, see
bmkgen/fluid.py); the card judges the particles in the receiver / spilled (predicates in bmkgen/bmk_ext.py).
"""
TEMPLATES = {
    "pick_place": {
        "bindings": {"obj": "graspable asset", "src": "surface the object starts on", "dst": "goal surface"},
        "needs": ["grasp"], "mobile": "auto",
        "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "navigate(dst)", "place(obj, dst)", "release(obj)"],
        "capabilities": ["DEX", "SPA", "PLN"],
        "instructions_zh": ["把{src_zh}上的{obj_zh}拿到{dst_zh}上", "把那个{obj_zh}放到{dst_zh}上"],
        "instructions_en": ["Move the {obj_en} from the {src_en} to the {dst_en}.", "Put the {obj_en} on the {dst_en}."],
        "card": "pick_place",            # judge card builder in s4 (grasp -> lifted -> carried -> placed, hold)
    },
    "fetch_from_shelf": {
        "bindings": {"obj": "graspable asset on a shelf layer", "shelf": "shelf surface", "dst": "table / counter / basket"},
        "needs": ["grasp"], "mobile": True,
        "skills": ["navigate(shelf)", "grasp(obj)", "lift(obj)", "retreat()", "navigate(dst)", "place(obj, dst)", "release(obj)"],
        "capabilities": ["DEX", "MOB", "SPA", "PLN"],
        "instructions_zh": ["去{shelf_zh}拿一个{obj_zh}，放到{dst_zh}上", "从{shelf_zh}取{obj_zh}放到{dst_zh}"],
        "instructions_en": ["Fetch a {obj_en} from the {shelf_en} and put it on the {dst_en}."],
        "card": "pick_place",
    },
    "open_then_pick": {
        "bindings": {"art": "cabinet / microwave", "joint": "door joint", "obj": "graspable asset inside", "dst": "surface"},
        "needs": ["grasp_handle", "grasp"], "mobile": True, "articulated_categories": ["cabinet", "microwave", "fridge"],
        "skills": ["navigate(art)", "grasp(handle)", "follow_joint(joint, open)", "release(handle)", "grasp(obj)",
                   "lift(obj)", "navigate(dst)", "place(obj, dst)", "release(obj)"],
        "capabilities": ["DEX", "MOB", "SPA", "PLN"],
        "instructions_zh": ["打开{art_zh}，把里面的{obj_zh}拿到{dst_zh}上"],
        "instructions_en": ["Open the {art_en}, take the {obj_en} out and put it on the {dst_en}."],
        "card": "open_then_pick",
    },
    "put_in_container": {
        "bindings": {"objs": "1-3 graspable assets", "src": "surface", "container": "asset with container_inner"},
        "needs": ["grasp"], "mobile": "auto",
        "skills": ["navigate(src)", "for o in objs: grasp(o), lift(o), transit(container), place_in(o, container), release(o)"],
        "capabilities": ["DEX", "SPA", "PLN"],
        "instructions_zh": ["把{objs_zh}逐个放进{container_zh}里"],
        "instructions_en": ["Put the {objs_en} into the {container_en} one by one."],
        "card": "put_in_container",
    },
    "open_articulated": {
        "bindings": {"art": "articulated asset", "joint": "revolute/prismatic joint with a handle"},
        "needs": ["grasp_handle"], "mobile": "auto", "articulated_categories": ["cabinet", "microwave", "fridge"],
        "skills": ["navigate(art)", "grasp(handle)", "follow_joint(joint, target)", "release(handle)"],
        "capabilities": ["DEX", "SPA"],
        "instructions_zh": ["把{art_zh}的{part_zh}完全打开"],
        "instructions_en": ["Open the {art_en} {part_en} fully."],
        "card": "open_articulated",      # joint >= open threshold, hold
    },
    "push_then_load": {
        "bindings": {"cart": "wheeled container", "objs": "1-3 graspable assets", "src": "surface"},
        "needs": ["grasp"], "mobile": True,
        "skills": ["navigate(cart)", "hold(cart)", "push_to(src)", "release(cart)", "for o in objs: grasp(o), lift(o), place_in(o, cart), release(o)"],
        "capabilities": ["DEX", "MOB", "SPA", "PLN"],
        "instructions_zh": ["推购物车到{src_zh}前，把{objs_zh}逐个放进购物车"],
        "instructions_en": ["Push the cart to the {src_en}, then put the {objs_en} into it one by one."],
        "card": "push_then_load",
    },
    "pour": {
        "bindings": {"obj": "fluid source container (tasks.pour.sources, starts filled)", "container": "receiver with a "
                     "Wall_* cavity (tasks.pour.receivers)", "src": "surface both stand on"},
        "needs": ["grasp"], "mobile": False,
        "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "pour(obj, container)", "place(obj, src)", "release(obj)"],
        "capabilities": ["DEX", "SPA", "PLN"],
        "instructions_zh": ["把{obj_zh}里的水倒进{container_zh}，再把{obj_zh}放回桌上", "往{container_zh}里倒水，倒完把{obj_zh}放下"],
        "instructions_en": ["Pour the water from the {obj_en} into the {container_en}, then put the {obj_en} back on the table."],
        "card": "pour",                  # grasp -> lifted -> pouring -> poured (fraction in the receiver) -> put back; spill limit
    },
}
