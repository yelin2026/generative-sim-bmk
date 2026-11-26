"""Task templates: skill x object x place.

A template says which bindings it needs, which robot capability, which oracle primitives run, how the
judge card looks and how instructions are phrased. s4 instantiates them over the annotated scene.
Templates are data; adding one = adding an entry here (+ a primitive in primitives.py if it needs a new motion).
"""
TEMPLATES = {
    "pick_place": {
        "bindings": {"obj": "graspable asset", "src": "surface the object starts on", "dst": "goal surface"},
        "needs": ["grasp"], "mobile_if": "src and dst are not reachable from one stance",
        "skills": ["goto(src)", "grasp(obj)", "lift(obj)", "goto(dst)", "place(obj, dst)", "release(obj)"],
        "capabilities": ["DEX", "SPA", "PLN"],
        "instructions_zh": ["把{src_zh}上的{obj_zh}拿到{dst_zh}上", "把那个{obj_zh}放到{dst_zh}上"],
        "instructions_en": ["Move the {obj_en} from the {src_en} to the {dst_en}.", "Put the {obj_en} on the {dst_en}."],
        "card": "pick_place",            # judge card builder in s4 (grasp -> lifted -> carried -> placed, hold)
    },
    "put_in_container": {
        "bindings": {"objs": "1-3 graspable assets", "src": "surface", "container": "asset with container_inner"},
        "needs": ["grasp"],
        "skills": ["for o in objs: grasp(o), lift(o), transit(container), place_in(o, container), release(o)"],
        "capabilities": ["DEX", "SPA", "PLN"],
        "instructions_zh": ["把{objs_zh}逐个放进{container_zh}里"],
        "instructions_en": ["Put the {objs_en} into the {container_en} one by one."],
        "card": "put_in_container",
    },
    "open_articulated": {
        "bindings": {"art": "articulated asset", "joint": "revolute/prismatic joint with a handle"},
        "needs": ["grasp_handle"],
        "skills": ["goto(art)", "grasp(handle)", "follow_joint(joint, target)", "release(handle)"],
        "capabilities": ["DEX", "SPA"],
        "instructions_zh": ["把{art_zh}的{part_zh}完全打开"],
        "instructions_en": ["Open the {art_en} {part_en} fully."],
        "card": "open_articulated",      # joint >= open threshold, hold
    },
    "push_then_load": {
        "bindings": {"cart": "wheeled container", "objs": "1-3 graspable assets", "src": "surface"},
        "needs": ["grasp", "mobile"],
        "skills": ["hold(cart)", "push_to(src)", "release(cart)", "for o in objs: grasp(o), lift(o), place_in(o, cart), release(o)"],
        "capabilities": ["DEX", "MOB", "SPA", "PLN"],
        "instructions_zh": ["推购物车到{src_zh}前，把{objs_zh}逐个放进购物车"],
        "instructions_en": ["Push the cart to the {src_en}, then put the {objs_en} into it one by one."],
        "card": "push_then_load",
    },
}
