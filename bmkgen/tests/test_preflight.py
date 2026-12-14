"""bmkgen/preflight.py: one registry of task-level checks, the same on the capability and the template path"""
import json
import types

from bmkgen import preflight as PF
from bmkgen.review import Review
from bmkgen.stages import s4_tasks as S4


def _asset(aid, size, grasps=(), inner=None):
    return types.SimpleNamespace(asset_id=aid, size_m=list(size), grasps=list(grasps), container_inner=inner)


def _s1b(art, aid, grasps, passed=False):
    d = art / "s1b_physics"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{aid}.json").write_text(json.dumps({"tests": {"grasp_hold": {"pass": passed, "grasps": grasps}}}))


def _ctx(tmp_path, physics=None):
    return types.SimpleNamespace(art=tmp_path, review=Review(tmp_path / "review.json"), log=lambda m: None,
                                 p=types.SimpleNamespace(raw={"physics": physics or {}}))


PICK = {"skills": ["grasp(obj)", "place_on(obj, dst)"]}


def test_every_check_has_a_measurement():
    for c in PF.REGISTRY:
        assert c.measured, c.name
    assert len({c.name for c in PF.REGISTRY}) == len(PF.REGISTRY)


def test_a_single_failed_kind_only_warns(tmp_path):
    """12-14 replay: blocking on it refused five tasks that each passed five layouts (wuji lotion)"""
    _s1b(tmp_path, "lotion", [{"kind": "top", "pass": False}])
    ctx = _ctx(tmp_path)
    assets = {"lotion": _asset("lotion", (0.05, 0.05, 0.15))}
    assert PF.apply(ctx, "s4.cap.0", "place_on", PICK, {"obj": "lotion"}, assets) is None
    it = ctx.review.items["s4.cap.0.grasp_unverified"]
    assert not it.get("blocking")


def test_no_kind_held_only_warns(tmp_path):
    """12-14 replay over 534 tasks: 23 flagged, 10 of them passed (the planner, not the asset, decided)"""
    _s1b(tmp_path, "jar", [{"kind": "top", "pass": False}, {"kind": "pinch", "pass": False}])
    ctx = _ctx(tmp_path)
    assets = {"jar": _asset("jar", (0.08, 0.08, 0.12))}
    assert PF.apply(ctx, "s4.cap.0", "place_on", PICK, {"obj": "jar"}, assets) is None
    assert not ctx.review.items["s4.cap.0.grasp_gate"].get("blocking")


def test_a_low_item_is_refused_and_a_user_decision_keeps_it(tmp_path):
    ctx = _ctx(tmp_path)
    assets = {"pen": _asset("pen", (0.14, 0.012, 0.012))}
    tp = dict(PICK, lie=True)
    assert PF.apply(ctx, "s4.cap.0", "place_on", tp, {"obj": "pen"}, assets) == "grasp_too_low"
    assert ctx.review.items["s4.cap.0.grasp_too_low"]["blocking"]
    ctx.review.items["s4.cap.0.grasp_too_low"]["decision"] = "accept"
    assert PF.apply(ctx, "s4.cap.0", "place_on", tp, {"obj": "pen"}, assets) is None


def test_only_checks_with_no_false_positive_on_disk_block():
    """the replay numbers in `measured`: a blocking check must say 0 passed"""
    for c in PF.REGISTRY:
        if c.blocking:
            assert "0 passed" in c.measured, c.name


def test_a_handover_object_is_judged(tmp_path):
    """handover(obj) is not a grasp skill grasp_targets expands; the gate missed bim4_pen_cup without this"""
    _s1b(tmp_path, "pen", [{"kind": "top", "pass": False}, {"kind": "pinch", "pass": False}])
    tp = {"skills": ["navigate(src)", "handover(obj)", "place_in2(obj, container)"]}
    assets = {"pen": _asset("pen", (0.01, 0.01, 0.14)), "cup": _asset("cup", (0.08, 0.08, 0.1))}
    found = PF.run(tmp_path, "bim_handover", tp, {"obj": "pen", "container": "cup"}, assets, only={"grasp_gate"})
    assert found and found[0][1][0]["asset_id"] == "pen"


def test_a_binding_nothing_holds_is_not_judged(tmp_path):
    """replaying every binding put a counted tangerine (passed) under the gate"""
    _s1b(tmp_path, "tangerine", [{"kind": "top", "pass": False}, {"kind": "side", "pass": False}])
    tp = {"skills": ["count(count_obj)"]}
    assert PF.run(tmp_path, "count", tp, {"count_obj": "tangerine"}, {}, only={"grasp_gate"}) == []


def test_a_lying_pen_is_refused_on_the_template_path(tmp_path):
    """the template path had none of the capability checks before 12-14"""
    pen = _asset("pen", (0.14, 0.012, 0.012))
    ctx = _ctx(tmp_path)
    cands = [{"template": "pick_place", "bindings": {"obj": "pen", "src": "a", "dst": "b"}},
             {"template": "pick_place", "bindings": {"obj": "box", "src": "a", "dst": "b"}}]
    assets = {"pen": pen, "box": _asset("box", (0.06, 0.06, 0.08))}
    dropped = S4.preflight_candidates(ctx, cands, assets)
    assert dropped == {"pick_place": 1}
    assert cands[0]["irm"] == "preflight: grasp_too_low" and not cands[1].get("irm")


def test_a_check_that_passes_again_clears_its_stale_item(tmp_path):
    ctx = _ctx(tmp_path)
    ctx.review.add("s4.cap.0.grasp_too_low", "s4_tasks", "old", blocking=True)
    assets = {"box": _asset("box", (0.06, 0.06, 0.08))}
    assert PF.apply(ctx, "s4.cap.0", "place_on", PICK, {"obj": "box"}, assets) is None
    assert "s4.cap.0.grasp_too_low" not in ctx.review.items


def test_sampler_probe_reports_the_commonest_reason(monkeypatch):
    """s4 IRM mode: put_in_container / push_then_load also get the 16-draw s5 sampler probe (12-14 replay: 54 of 54
    dropped tasks never got a layout in s5)"""
    calls = []

    class Err(Exception):
        pass

    class Sampler:
        def __init__(self, w, spec, rng):
            calls.append(spec.template)

        def sample(self):
            raise Err("no stance at table_a with a free placing sector >= 0.2 m2")

    w = types.SimpleNamespace(S5=types.SimpleNamespace(Sampler=Sampler, SampleError=Err))
    c = {"template": "put_in_container", "bindings": {"objs": ["a"], "src": "table_a", "container": "tray"},
         "mobile": False}
    why = S4.sampler_probe(w, c)
    assert why.startswith("s5 sampler: no stance at table_a") and len(calls) == S4.STANCE_PROBE_DRAWS
    assert "pour" not in S4.SAMPLER_PROBE_TEMPLATES


def test_sampler_probe_stops_at_the_first_candidate():
    class Sampler:
        def __init__(self, *a):
            pass

        def sample(self):
            return object()

    w = types.SimpleNamespace(S5=types.SimpleNamespace(Sampler=Sampler, SampleError=Exception))
    assert S4.sampler_probe(w, {"template": "push_then_load", "bindings": {}, "mobile": True}) == ""
