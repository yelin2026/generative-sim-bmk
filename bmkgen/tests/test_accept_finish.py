"""12-05 speed-ups: infra reruns in sim_batch, accept select/export of the BMK layouts, s5 short-task hints"""
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

from bmkgen import accept
from bmkgen.stages import s5_layout as S5

TOOLS = Path(__file__).resolve().parents[2] / "tools"
spec = importlib.util.spec_from_file_location("sim_batch_f", TOOLS / "sim_batch.py")
PB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PB)


def _out(tmp_path, results):
    """out dir with kept tasks and s8 summaries {task: {layout: ok}}"""
    out = tmp_path / "out"
    art = out / "artifacts"
    (art / "s5_layout").mkdir(parents=True)
    (art / "s5_layout" / "kept_tasks.json").write_text(json.dumps({"kept": list(results)}))
    for t, lays in results.items():
        (art / "s8_oracle" / t).mkdir(parents=True)
        for lay, ok in lays.items():
            (art / "s8_oracle" / t / f"{lay}_summary.json").write_text(json.dumps({"ok": ok}))
    return out


def test_bmk_pick_first_passing_in_index_order(tmp_path):
    out = _out(tmp_path, {"a": {f"L{i}": i not in (1, 4) for i in range(12)}, "b": {"L0": False}, "c": {"L2": True}})
    (out / "artifacts" / "s8_oracle" / "a" / "L0_s1_summary.json").write_text(json.dumps({"ok": True}))  # variant: ignored
    assert accept.bmk_pick(out, 5) == {"a": ["L0", "L2", "L3", "L5", "L6"], "c": ["L2"]}


def test_s9_needs_pick(tmp_path):
    out = _out(tmp_path, {"a": {"L0": True, "L1": True}, "b": {"L0": False}})
    rp = out / "artifacts" / "s9_judge"
    rp.mkdir(parents=True)
    rp.joinpath("report.json").write_text(json.dumps({"a": {"ok": True}}))
    assert not accept.s9_needs_pick(out, 5)            # all run layouts of a passed, s9 ok; b has no success
    assert accept.s9_needs_pick(out, 1)                # more layouts than the BMK keeps
    rp.joinpath("report.json").write_text(json.dumps({"a": {"ok": False}}))
    assert accept.s9_needs_pick(out, 5)
    out2 = _out(tmp_path / "x", {"a": {"L0": True, "L1": False}})
    (out2 / "artifacts" / "s9_judge").mkdir(parents=True)
    (out2 / "artifacts" / "s9_judge" / "report.json").write_text(json.dumps({"a": {"ok": True}}))
    assert accept.s9_needs_pick(out2, 5)               # a failed layout is in the judged set


def test_steps_order():
    st = accept.STEPS
    assert st.index("sim") < st.index("select") < st.index("freeze") < st.index("summary") < st.index("export")


def test_s7_infra_and_verdict(tmp_path):
    assert PB.s7_infra({"ok": False, "error": "no states.jsonl", "end": "no_result"})
    assert not PB.s7_infra({"ok": False, "error": "no states.jsonl", "end": "success"})
    assert not PB.s7_infra({"ok": False, "objects": {}})
    out = tmp_path / "o"
    d = out / "artifacts" / "s7_physics" / "a"
    d.mkdir(parents=True)
    d.joinpath("L0.json").write_text(json.dumps({"ok": False, "error": "no states.jsonl", "end": "no_result"}))
    d.joinpath("L1.json").write_text(json.dumps({"ok": False, "bad_joints": ["x"]}))
    u = {"task": "a", "stages": ["s7_physics", "s8_oracle"], "state": "done"}
    assert PB.verdict(out, dict(u, layout="L0")) == "infra"
    assert PB.verdict(out, dict(u, layout="L1")) == "s7_fail"


def test_finalize_requeues_infra_then_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(PB, "INFRA_RETRIES", 2)
    logs = []
    b = SimpleNamespace(stopping=False, out=tmp_path, log=logs.append, result_ok=lambda u: True,
                        outcome=lambda u: "s7:fail s8:skip")
    monkeypatch.setattr(PB, "verdict", lambda out, u: "infra")
    u = {"kind": "L", "name": "L__a__L0", "attempts": 1, "started": time.time(), "gpu": 0, "slot": 1}
    for k in range(2):
        PB.Batch.finalize(b, u, 0)
        assert u["state"] == "queued" and u["infra_retries"] == k + 1 and "verdict" not in u
        u["attempts"] += 1
        u["started"] = time.time()
    PB.Batch.finalize(b, u, 0)
    assert u["state"] == "done" and u["verdict"] == "infra"
    monkeypatch.setattr(PB, "verdict", lambda out, u: "oracle_fail")
    v = {"kind": "L", "name": "L__a__L1", "attempts": 1, "started": time.time()}
    PB.Batch.finalize(b, v, 0)
    assert v["state"] == "done" and v["verdict"] == "oracle_fail" and "infra_retries" not in v
    # an rc failure after infra reruns still gets its one retry
    w = {"kind": "L", "name": "L__a__L2", "attempts": 3, "infra_retries": 2, "started": time.time()}
    b.result_ok = lambda u: False
    PB.Batch.finalize(b, w, 2)
    assert w["state"] == "queued"


def test_short_hint():
    rej = {"sample: no free spot": 254, "sample: no IRM stance with the target within 55 deg of the heading": 9,
           "duplicate": 300, "any:clearance": 999}
    k, n, h = S5.short_hint(rej, 345)
    assert n == 254 and "distractors" in h
    k, n, h = S5.short_hint({"sample: no IRM stance with the target within 55 deg of the heading": 1500}, 1500)
    assert "IRM_SCENE_TOP" in h
    k, n, h = S5.short_hint({"sample: no stance at t with a free placing sector >= 0.051 m2": 1500}, 1500)
    assert "emptier" in h
    k, n, h = S5.short_hint({"sample: no stance at t": 10}, 10)
    assert "standing spot" in h
    assert S5.short_hint({}, 0) is None
