"""s7: unstable scene clutter far from the placed objects is reported, not a layout failure"""
import json

from bmkgen.stages.s7_physics import analyze


def _f(t, objs):
    return {"t": t, "objects": {k: {"pos": p, "quat": q} for k, (p, q) in objs.items()}, "joints": {}, "robot_contacts": []}


def test_scene_unstable(tmp_path):
    up, tip = [1, 0, 0, 0], [0.9659, 0.2588, 0, 0]          # 30 deg about x
    f0 = _f(0.5, {"Mug": ([0, 0, 1], up), "far_prop": ([2, 0, 1], up), "near_prop": ([0.1, 0, 1], up)})
    f1 = _f(3.0, {"Mug": ([0, 0, 1], up), "far_prop": ([2, 0, 1], tip), "near_prop": ([0.1, 0, 1], tip)})
    p = tmp_path / "states.jsonl"
    p.write_text("\n".join(json.dumps(f) for f in (f0, f1)))
    r = analyze(p, {"Mug"})
    assert not r["ok"] and set(r["bad_objects"]) == {"near_prop"} and set(r["scene_unstable"]) == {"far_prop"}
    p.write_text("\n".join(json.dumps(f) for f in (f0, _f(3.0, {"Mug": ([0, 0, 1], up), "far_prop": ([2, 0, 1], tip),
                                                               "near_prop": ([0.1, 0, 1], up)}))))
    assert analyze(p, {"Mug"})["ok"]
    assert not analyze(p)["ok"]                                # without task objects: old behaviour
