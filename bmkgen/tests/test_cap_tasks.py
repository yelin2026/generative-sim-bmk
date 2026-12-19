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
        self.category = self.name_zh = cat


def _bind(t):
    b = {"objs": ["a", "b"], "obj": "a", "obj2": "b", "container": "c", "c1": "c", "c2": "c", "distractors": ["x"],
         "pre": ["p"], "blocker": "x", "tool": "c", "anchor": "c", "cart": "c", "choices": ["a"], "landmark": "a", "art": "c", "card_id": "K40",
         "mat": "c", "pan": "c", "marker": "c", "frame": "c"}
    if t == "rep_count_report":
        b = {"count_obj": "a", "count": [2, 4], "objs": ["b"], "card_id": "K40"}
    if t == "bin_hold_sweep":
        b["sweep"] = ["x"]
    if t == "tidy_chain":
        b["chain"] = {"fixtures": {"c": ["t", 0, 0, 0]}, "legs": [{"goal": {"in": "c"}}, {"goal": {"on": "t"}}]}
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


def test_tool_push_square_and_lead():
    # 12-01 tool_push L1: scraper held at yaw 96.26 deg (base), push mostly along -y: the blade ran 17 deg off square
    yaw_b = 96.26
    o, g = (-6.0317 + 6.6104, -0.6472 + 1.1055), (-5.8157 + 6.6104, -0.6889 + 1.1055)  # world minus stance, yaw 90
    # base frame of a stance at yaw 90 deg: (x, y) -> (y, -x)
    ob, gb = (o[1], -o[0]), (g[1], -g[0])
    d = (gb[0] - ob[0], gb[1] - ob[1])
    dl = PR.tool_align(yaw_b, d)
    assert abs(math.degrees(dl)) <= 45.0
    assert math.isclose(abs(math.degrees(dl)), 17.2, abs_tol=0.3)
    phi = math.degrees(math.atan2(d[1], d[0]))
    ax = (yaw_b + math.degrees(dl) - phi) % 90.0
    assert min(ax, 90.0 - ax) < 1e-6                                    # a tool face is now square to the push
    # squared tool: the leading edge is the real face (half size), the object face its half size (no corners)
    size = [0.16, 0.25, 0.047]
    tool = {"off": [0.0, 0.0, 0.03], "size": size, "bottom_offset": 0.005, "yaw_b": 90.0}
    s_ = {"xyz": [1.0, 0.0, 0.80], "goal": [1.0, 0.22, 0.80], "size": [0.057, 0.057, 0.057], "yaw": 20.0,
          "support_z": 0.775}
    hand = [1.0, -0.3, 0.9]
    pre, a0, a1, post = PR.push_points(s_, [0.0, 0.0, 0.0], tool=tool, hand=hand)
    lead = 0.16 / 2                                                     # tool x axis along the push (+y)
    assert math.isclose(a1[1] + lead, 0.22 - 0.0285 - PR.PUSH_STOP_M, abs_tol=1e-6)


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


def test_contract_carries_grip_delta(tmp_path):
    # 12-01: exported packages judged "holding" with the hook default 0.15; the G2 jaw closes 0.141 on a 65 mm lemon
    import yaml
    from bmkgen import genie_task as GT, rules
    p = GT.write_contract(tmp_path / "contract.yaml", [], {})
    d = yaml.safe_load(p.read_text())
    assert d["grip_delta"] == rules.JUDGE_GRIP_DELTA < 0.141


def test_serve_variants():
    one = {"counter": {"top": 1}, "start": [0, 0, 0], "routes": {"a": 1}}
    assert C.serve_variants(one) == [one]                     # projects with a single layout stay as they are
    a, b = C.serve_variants({"counter": {"top": 1}, "start": [0, 0, 0], "layouts": [{"name": "L1", "start": [1, 0, 0]}, {"name": "L2", "instruction_zh": "x"}]})
    assert a == {"counter": {"top": 1}, "start": [1, 0, 0], "name": "L1"}
    assert b == {"counter": {"top": 1}, "start": [0, 0, 0], "name": "L2", "instruction_zh": "x"}


def test_serve_takes_the_next_layout(monkeypatch):
    from types import SimpleNamespace as NS
    from bmkgen.stages import s5_layout as S5
    mk = lambda S, v: NS(name="", params={"primary_xy": [0, 0]}, stance_xy=[0, 0], robot_xy=v["start"])  # noqa: E731
    monkeypatch.setattr(C, "_serve_layout", mk)
    S = NS(b={"serve": {"layouts": [{"name": "L1", "start": [0, 0]}, {"name": "L2", "start": [5, 0]}]}}, acc_keys=[], _prims=set())
    first = C._s_serve(S, None)
    S.acc_keys = [S5._sim_key(first)]
    assert (first.name, C._s_serve(S, None).name) == ("L1", "L2")


def test_serve_turn_counts_the_whole_tour():
    from bmkgen.cap_tasks import serve_turn
    names = ("start>hub", "hub>open", "open>hub", "hub>close", "close>hub", "hub>grasp", "grasp>place")
    rt = {n: [[0, 0, 0], [0, 0, 0]] for n in names}
    rt["start>hub"] = [[0, 0, -26], [0, 0, -150], [0, 0, -296]]
    rt["grasp>place"] = [[0, 0, 64], [0, 0, -80], [0, 0, 165]]
    assert abs(serve_turn({"routes": rt}) - 529) < 1e-6
    rt["start>hub"] = [[0, 0, -26], [0, 0, 64]]
    assert serve_turn({"routes": rt}) < 180


def test_tidy_chain_any_order_and_background():
    b = _bind("tidy_chain")
    b["chain"]["fixtures"] = {"c": ["t", 0, 0, 0], "x": ["t", 0, 0, 0]}
    b.update(any_order=True, background=["x"])
    spec = TaskSpec(task_id="t", template="tidy_chain", name_zh="t", instructions_zh=["x"], instructions_en=["x"], bindings=b,
                    skills=[], capabilities=["PER"], t_max_s=60.0)
    c = C.card(spec, {k: _A("thing") for k in "abcxp"}, C.roles_count("tidy_chain", b))
    assert c["order"] == "any"
    txt = str(c["failure_tags"]["fixture_disturbed"])
    assert "$f1" in txt and "$f2" not in txt and "$f2" in str(c["related"])


def test_tidy_chain_any_pose():
    # 12-16: a bottle lying on the counter counts as placed; the other thing still has to stand
    b = _bind("tidy_chain")
    n = len(b["objs"])
    mk = lambda bb: C.card(TaskSpec(task_id="t", template="tidy_chain", name_zh="t", instructions_zh=["x"],  # noqa: E731
                                    instructions_en=["x"], bindings=bb, skills=[], capabilities=["PER"], t_max_s=60.0),
                           {k: _A("thing") for k in "abcxp"}, C.roles_count("tidy_chain", bb))
    c = mk({**b, "any_pose": [b["objs"][0]]})
    st = {s["id"]: str(s["expr"]) for s in c["steps"]}
    assert "tilted" not in st["placed_1"] and "on_polygon" in st["placed_1"] + st[f"placed_{n}"] and "released" in st["placed_1"]
    assert "not_upright_1" not in c["failure_tags"]
    assert all("tilted" in st[f"placed_{i}"] and f"not_upright_{i}" in c["failure_tags"] for i in range(2, n + 1))
    import pytest
    with pytest.raises(ValueError):
        mk({**b, "any_pose": ["nope"]})


def test_tidy_variants_override_only_what_they_name():
    import pytest
    ch = {"start": [0, 0, 0], "fixtures": {"k": ["t", 1, 1, 0], "c": ["t", 2, 2, 0]}, "q_ready": {"j": 1},
          "legs": [{"at": ["t", 0, 0, 0], "carry": [1]}, {"at": ["t", 1, 0, 0], "carry": [2]}],
          "layouts": [{"start": [1, 0, 0], "fixtures": {"k": ["t", 3, 3, 0]}, "legs": [{"at": ["t", 5, 5, 0]}, {}]}]}
    a, b = C.tidy_variants(ch)
    assert "layouts" not in a and a["start"] == [0, 0, 0] and a["legs"] == ch["legs"]
    assert b["start"] == [1, 0, 0] and b["fixtures"] == {"k": ["t", 3, 3, 0], "c": ["t", 2, 2, 0]} and b["q_ready"] == {"j": 1}
    assert b["legs"] == [{"at": ["t", 5, 5, 0], "carry": [1]}, {"at": ["t", 1, 0, 0], "carry": [2]}]
    for bad in ({"goal": 1}, {"legs": [{}]}, {"fixtures": {"new": ["t", 0, 0, 0]}}):
        with pytest.raises(ValueError):
            C.tidy_variants(dict(ch, layouts=[bad]))
