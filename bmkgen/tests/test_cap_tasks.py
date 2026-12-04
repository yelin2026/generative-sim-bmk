"""capability templates (bmkgen/cap_tasks.py) + the executor kinds they need"""
import ast
import math
from pathlib import Path

from bmkgen import cap_tasks as C
from bmkgen import primitives as PR
from bmkgen.schema import TaskSpec

ROOT = Path(__file__).resolve().parents[1]


def _kinds_in_step():
    """the w["kind"] == "<k>" tests of oracle_server.step(), in order"""
    tree = ast.parse((ROOT / "oracle_server.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "step")
    out = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Compare) and isinstance(n.left, ast.Subscript) and isinstance(n.comparators[0], ast.Constant):
            sl = n.left.slice
            if isinstance(sl, ast.Constant) and sl.value == "kind":
                out.append(n.comparators[0].value)
    return out


def test_executor_has_a_branch_per_kind():
    # 11-30: the answer branch swallowed the grip branch -> every grip step ran as a trajectory (KeyError 'traj')
    k = _kinds_in_step()
    for kind in ("drive", "grip", "answer"):
        assert kind in k, k
    src = (ROOT / "oracle_server.py").read_text()
    assert 'elif w["kind"] == "grip":' in src and 'elif w["kind"] == "answer":' in src


class _A:
    def __init__(self, cat):
        self.category = cat


def _bind(t):
    b = {"objs": ["a", "b"], "obj": "a", "obj2": "b", "container": "c", "c1": "c", "c2": "c", "distractors": ["x"],
         "pre": ["p"], "blocker": "x", "tool": "c", "anchor": "c", "cart": "c", "choices": ["a"], "landmark": "a", "art": "c", "card_id": "K40"}
    if t == "rep_count_report":
        b = {"count_obj": "a", "count": [2, 4], "objs": ["b"], "card_id": "K40"}
    return b


def test_every_template_builds_a_card():
    assets = {k: _A("thing") for k in "abcxp"}
    for t in C.CAP_TEMPLATES:
        b = _bind(t)
        spec = TaskSpec(task_id=t, template=t, name_zh=t, instructions_zh=["x"], instructions_en=["x"], bindings=b,
                        skills=[], capabilities=["PER"], t_max_s=60.0)
        c = C.card(spec, assets, C.roles_count(t, b))
        assert c["goal"] and c["failure_tags"], t
        tags = set(c["failure_tags"])
        assert set(C.CAP_TEMPLATES[t]["null"]) <= tags, (t, C.CAP_TEMPLATES[t]["null"], tags)
        if C.CAP_TEMPLATES[t]["card"] in ("answer", "ask", "put_answer", "mem_report"):
            assert c.get("answers"), t


def test_push_points_line_and_height():
    s = {"xyz": [1.0, 0.0, 0.80], "goal": [1.0, 0.20, 0.80], "size": [0.05, 0.08, 0.10], "yaw": 0.0, "support_z": 0.75}
    pre, a0, a1, post = PR.push_points(s, [0.0, 0.0, 0.0])
    assert a0[1] < 0.0 - 0.04 + 1e-9 and a1[1] < 0.20                  # starts behind the face, stops short of the goal
    assert abs(a0[2] - a1[2]) < 1e-9 and pre[2] > a0[2] and post[2] > a1[2]
    assert math.isclose(a0[0], 1.0, abs_tol=1e-9)


def test_grasp_gate_uses_s1b_result(tmp_path):
    # 12-01: tasks whose grasped asset failed the s1b grasp test went on to s8 and slipped there
    import json
    from types import SimpleNamespace
    from bmkgen.stages import s4_tasks as S4
    d = tmp_path / "s1b_physics"
    d.mkdir()
    (d / "scraper.json").write_text(json.dumps({"tests": {"grasp_hold": {"pass": False, "grasps": [{"kind": "top"}]}}}))
    (d / "box.json").write_text(json.dumps({"tests": {"grasp_hold": {"pass": True}}}))
    ctx = SimpleNamespace(art=tmp_path)
    skills = C.CAP_TEMPLATES["tool_push"]["skills"]
    assert S4.grasp_targets(skills, {"tool": "scraper", "obj": "box"}) == ["scraper"]       # pushed box: not grasped
    assert S4.grasp_unverified(ctx, skills, {"tool": "scraper", "obj": "box"}) == ["scraper"]
    put = C.CAP_TEMPLATES["per_attr_pick"]["skills"]
    assert S4.grasp_unverified(ctx, put, {"objs": ["box", "lemon"], "container": "basket"}) == []   # lemon: no s1b result


def test_store_a_track_cards():
    # 12-01 supermarket BMKs: nav_goto ends standing still near + facing the landmark; pick_lift ends holding it lifted;
    # place_on ends released on the goal surface
    assets = {k: _A("thing") for k in "abcxp"}
    for t, first, last in (("nav_goto", "arrived", "stopped"), ("pick_lift", "grasp", "lifted"), ("place_on", "grasp", "placed")):
        b = _bind(t)
        spec = TaskSpec(task_id=t, template=t, name_zh=t, instructions_zh=["x"], instructions_en=["x"], bindings=b,
                        skills=[], capabilities=["MOB"], t_max_s=60.0)
        c = C.card(spec, assets, C.roles_count(t, b))
        ids = [s["id"] for s in c["steps"]]
        assert ids[0] == first and ids[-1] == last, (t, ids)
    c = C.card(TaskSpec(task_id="n", template="nav_goto", name_zh="n", instructions_zh=["x"], instructions_en=["x"],
                        bindings=_bind("nav_goto"), skills=[], capabilities=["MOB"], t_max_s=60.0), assets, {"x": 1})
    leaf = c["steps"][1]["expr"]["all"]
    assert {"robot_still": {}} in leaf and "x1" in c["params"]
