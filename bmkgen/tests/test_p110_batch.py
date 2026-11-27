"""tools/p110_batch.py without P110: work list, unit plan, ordering, result detection; p110_run.sh syntax"""
import importlib.util
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parents[2] / "tools"
spec = importlib.util.spec_from_file_location("p110_batch", TOOLS / "p110_batch.py")
PB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PB)


def project(tmp_path, oracle=None):
    out = tmp_path / "out"
    (out / "artifacts" / "s5_layout").mkdir(parents=True)
    man = [{"task_id": t, "layout": lay, "template": tpl} for t, tpl in (("a", "pick_place"), ("b", "push_then_load"), ("c", "pick_place"))
           for lay in ("L0", "L1")]
    (out / "manifest_g2m.json").write_text(json.dumps(man))
    (out / "artifacts" / "s5_layout" / "kept_tasks.json").write_text(json.dumps({"kept": ["a", "b"]}))
    (out / "artifacts" / "repair").mkdir()
    (out / "artifacts" / "repair" / "rejected_layouts.json").write_text(json.dumps({"a": {"L1": "x"}}))
    return {"name": "t", "out": str(out), "oracle": oracle or {"runs": 1}, "path_map": [[str(tmp_path), "/ctr"]]}


def args(tmp_path, **kw):
    a = dict(project=str(tmp_path / "p.json"), stages=["s7", "s8", "s9"], tasks=None, gpus="6 7", slots=2, parallel=4,
             stagger=0, batch_dir=str(tmp_path / "batch"), consolidate=False, no_tmax=True)
    a.update(kw)
    return SimpleNamespace(**a)


def test_work_items(tmp_path, monkeypatch):
    monkeypatch.delenv("BMKGEN_ORACLE", raising=False)
    p = project(tmp_path)
    assert [(t, lay) for t, lay, _ in PB.work_items(p)] == [("a", "L0"), ("b", "L0"), ("b", "L1")]   # kept, not rejected
    assert [(t, lay) for t, lay, _ in PB.work_items(p, ["b"])] == [("b", "L0"), ("b", "L1")]
    p = project(tmp_path / "x", {"pick": [["b", "L1"]]})
    assert [(t, lay) for t, lay, _ in PB.work_items(p)] == [("b", "L1")]
    assert PB.to_ctr(p, str(tmp_path / "x" / "out" / "f.json")) == "/ctr/out/f.json"


def test_plan_order_and_results(tmp_path, monkeypatch):
    monkeypatch.delenv("BMKGEN_ORACLE", raising=False)
    p = project(tmp_path)
    b = PB.Batch(args(tmp_path), p)
    b.plan()
    kinds = sorted((u["kind"], u["task"]) for u in b.units.values())
    assert kinds == [("L", "a"), ("L", "b"), ("L", "b"), ("T", "a"), ("T", "b")]
    q = sorted((u for u in b.units.values() if b.ready(u)), key=lambda u: -u["expected_s"])
    assert q[0]["task"] == "b" and q[0]["kind"] == "L"                  # push_then_load is the longest
    assert all(u["kind"] == "L" for u in q)                              # s9 waits for the task's layouts
    u = b.units["L__a__L0"]
    u["started"] = time.time()
    assert not b.result_ok(u)
    d = Path(p["out"]) / "artifacts"
    (d / "s7_physics" / "a").mkdir(parents=True)
    (d / "s7_physics" / "a" / "L0.json").write_text(json.dumps({"ok": False}))
    assert b.result_ok(u) and b.outcome(u) == "s7:fail s8:skip"          # failed s7: s8 skipped, a result
    (d / "s8_oracle" / "a").mkdir(parents=True)
    (d / "s8_oracle" / "a" / "L0_summary.json").write_text(json.dumps({"ok": True}))
    assert b.outcome(u) == "s7:fail s8:ok"
    b.units["L__a__L0"]["state"] = "done"
    assert b.ready(b.units["T__a"]) and not b.ready(b.units["T__b"])
    b.write_progress()
    prog = json.loads((b.dir / "progress.json").read_text())
    assert prog["total"] == 5 and prog["done"] == 1


def test_p110_run_syntax():
    assert subprocess.run(["bash", "-n", str(TOOLS / "p110_run.sh")]).returncode == 0
