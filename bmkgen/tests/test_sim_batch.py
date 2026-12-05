"""tools/sim_batch.py without a sim host: work list, unit plan, ordering, result detection; sim_host_run.sh syntax"""
import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parents[2] / "tools"
spec = importlib.util.spec_from_file_location("sim_batch", TOOLS / "sim_batch.py")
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


def test_sim_host_run_syntax():
    assert subprocess.run(["bash", "-n", str(TOOLS / "sim_host_run.sh")]).returncode == 0


# ---------------------------------------------------------------- probe first, s9 gating, worker loop (2026-11-28)
def _probe_batch(tmp_path, monkeypatch, **kw):
    monkeypatch.delenv("BMKGEN_ORACLE", raising=False)
    out = tmp_path / "out"
    (out / "artifacts" / "s5_layout").mkdir(parents=True)
    man = [{"task_id": t, "layout": f"L{i}", "template": "pick_place", "task": f"g_{t}_l{i}"} for t in ("a", "b") for i in range(5)]
    (out / "manifest_g2m.json").write_text(json.dumps(man))
    p = {"name": "t", "out": str(out), "oracle": {"runs": 1}, "path_map": []}
    b = PB.Batch(args(tmp_path, probe_first=True, probe_max=2, probe_continue="success", **kw), p)
    b.plan()
    return b, out


def _finish(b, out, t, lay, s7=True, s8=None, end="timeout"):
    u = b.units[f"L__{t}__{lay}"]
    d = out / "artifacts"
    (d / "s7_physics" / t).mkdir(parents=True, exist_ok=True)
    (d / "s7_physics" / t / f"{lay}.json").write_text(json.dumps({"ok": s7}))
    if s8 is not None:
        (d / "s8_oracle" / t).mkdir(parents=True, exist_ok=True)
        (d / "s8_oracle" / t / f"{lay}_summary.json").write_text(json.dumps({"ok": s8, "runs": [{"end_reason": "success" if s8 else end}]}))
    u.update(state="running", started=time.time(), attempts=1)
    b.finalize(u, 0)
    b.gate()
    return u


def test_probe_first_sequence(tmp_path, monkeypatch):
    b, out = _probe_batch(tmp_path, monkeypatch)
    ready = lambda: sorted(u["name"] for u in b.units.values() if b.ready(u))   # noqa: E731
    assert ready() == ["L__a__L0", "L__b__L0"]                          # one probe per task, s9 waits
    assert b.is_probe(b.units["L__a__L0"]) and b.queue()[0]["kind"] == "L"
    _finish(b, out, "a", "L0", s8=False)                                # task a: oracle failed -> next probe
    assert "L__a__L1" in ready() and "L__a__L2" not in ready()
    _finish(b, out, "a", "L1", s7=False)                                # s7 failed: does not count, next probe
    assert "L__a__L2" in ready()
    _finish(b, out, "a", "L2", s8=False)                                # 2nd oracle failure = probe_max -> closed
    assert [b.units[f"L__a__L{i}"]["state"] for i in (3, 4)] == ["skipped", "skipped"]
    assert "oracle failed" in b.units["L__a__L3"]["reason"]
    assert b.units["T__a"]["state"] == "skipped"                         # no success -> no s9 unit
    _finish(b, out, "b", "L0", s8=True)                                 # task b: success opens every layout
    assert {"L__b__L1", "L__b__L2", "L__b__L3", "L__b__L4"} <= set(ready())
    for i in range(1, 5):
        _finish(b, out, "b", f"L{i}", s8=i % 2 == 0)
    assert b.ready(b.units["T__b"]) and b.units["T__b"]["pick"] == [["b", f"L{i}"] for i in range(5)]
    b.write_progress()
    assert json.loads((b.dir / "progress.json").read_text())["skipped"] == 3


def test_probe_infra_and_rank(tmp_path, monkeypatch):
    monkeypatch.setattr(PB, "INFRA_RETRIES", 0)                        # the verdict after the infra reruns
    b, out = _probe_batch(tmp_path, monkeypatch)
    _finish(b, out, "a", "L0", s8=False, end="no_result")               # infrastructure: does not count
    assert b.task_gate("a")[0] == "probing" and b.units["L__a__L0"]["verdict"] == "infra"
    b.probe_continue = "infra"
    assert b.task_gate("a")[0] == "open"
    assert PB.infra_run({"end_reason": "violation:fallen", "sim_s": 3.9})
    assert not PB.infra_run({"end_reason": "violation:fallen", "sim_s": 80.0}) and not PB.infra_run({"end_reason": "timeout"})
    (out / "artifacts" / "s5_layout" / "b").mkdir(parents=True)
    (out / "artifacts" / "s5_layout" / "b" / "L3.json").write_text(json.dumps({"rank": 0}))
    assert PB.layout_rank(out, "b", "L3") < PB.layout_rank(out, "b", "L0") < PB.layout_rank(out, "b", "L1")


def test_worker_mode_result_paths(tmp_path, monkeypatch):
    b, out = _probe_batch(tmp_path, monkeypatch, mode="worker")
    u = b.units["L__a__L2"]
    assert "runs/g_a_l2" in b.result_paths(u) and "artifacts/s8_oracle/a/L2_summary.json" in b.result_paths(u)
    assert b.result_paths(b.units["T__a"])[0] == "artifacts/s9_judge"
    # a stale result from an earlier batch is not this job's result
    _finish(b, out, "a", "L2", s8=True)
    u2 = b.units["L__a__L2"]
    u2.update(state="running", job_t0=time.time() + 100)
    assert not b.result_ok(u2)


def test_shell_syntax():
    for f in ("sim_worker.sh", "sim_entry.sh", "site_env.sh", "setup_venv.sh"):
        assert subprocess.run(["bash", "-n", str(TOOLS / f)]).returncode == 0, f


def test_sim_worker_loop(tmp_path):
    """tools/sim_worker.sh runs queued jobs in order, writes done/<job>.rc = 'rc t0 t1', stops on the stop file"""
    w = tmp_path / "w"
    (w / "inbox").mkdir(parents=True)
    (w / "slot").write_text("6 4")
    (w / "inbox" / "j1.job").write_text('{"pick": [["a", "L0"]]}\n-c\nimport json,os,sys; d=json.loads(os.environ["BMKGEN_ORACLE"]); sys.exit(0 if d["port_base"] == 23400 else 5)\n')
    (w / "inbox" / "j2.job").write_text('{}\n-c\nimport sys; print("hello"); sys.exit(1)\n')
    p = subprocess.Popen(["bash", str(TOOLS / "sim_worker.sh"), str(w), str(tmp_path)], env={**__import__("os").environ, "PORT_BASE": "23400"},
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while not (w / "done" / "j2.rc").exists() and time.time() - t0 < 30:
            time.sleep(0.2)
        assert (w / "ready").exists()
        assert (w / "done" / "j1.rc").read_text().split()[0] == "0"
        assert (w / "done" / "j2.rc").read_text().split()[0] == "1"
        assert "hello" in (w / "logs" / "j2.log").read_text()
        assert not list((w / "cur").iterdir())
        (w / "stop").touch()
        assert p.wait(10) == 0
    finally:
        if p.poll() is None:
            p.kill()


def test_batch_id_unique_and_kept(tmp_path):
    """batch ids are <dir name>_<random>, kept in <dir>/batch_id (resume), different for two dirs of the same second"""
    d1, d2 = tmp_path / "a" / "20261129_120000", tmp_path / "b" / "20261129_120000"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)
    i1 = PB.batch_id(d1)
    assert i1.startswith("20261129_120000_") and PB.batch_id(d1) == i1 and (d1 / "batch_id").read_text() == i1
    assert PB.batch_id(d2) != i1
    assert PB.batch_owner(d1).endswith(str(d1.resolve()))


def _sel_block():
    src = (TOOLS / "sim_host_run.sh").read_text()
    a = src.index('eval "$(python3 - "$PCTR" "$CTR_TO_WS" "$CTR_TO_HOST" <<\'EOF\'\n')
    a = src.index("\n", a) + 1
    return src[a:src.index("\nEOF\n", a)]


def test_sync_verify_list(tmp_path):
    """sim_host_run.sh lists the out-dir files the sims read by absolute path (plan, the spec it names, contract, the
    manifest) for the sha256 check after the sync; results of s7 / s8 / s9 are not on it"""
    ws = tmp_path / "assets"
    out = ws / "bmkgen_out" / "p"
    (out / "artifacts" / "s6_build" / "t").mkdir(parents=True)
    (out / "artifacts" / "s4_tasks" / "cards").mkdir(parents=True)
    (out / "artifacts" / "s8_oracle" / "t").mkdir(parents=True)
    card = out / "artifacts" / "s4_tasks" / "cards" / "t.yaml"
    card.write_text("id: K10\n")
    plan = out / "artifacts" / "s6_build" / "t" / "L0_plan.json"
    plan.write_text(json.dumps({"card": f"/geniesim_assets/bmkgen_out/p/artifacts/s4_tasks/cards/t.yaml"}))
    (out / "artifacts" / "s8_oracle" / "t" / "L0_summary.json").write_text("{}")
    (out / "contract.yaml").write_text("x: 1\n")
    man = [{"task_id": "t", "layout": "L0", "plan": str(plan),
            "summary": str(out / "artifacts" / "s8_oracle" / "t" / "L0_summary.json")},
           {"task_id": "t", "layout": "L1", "plan": str(out / "artifacts" / "s6_build" / "t" / "L1_plan.json")}]
    (out / "manifest_g2m.json").write_text(json.dumps(man))
    proj = {"name": "p", "out": str(out), "path_map": [[str(ws), "/geniesim_assets"]], "external": {}}
    (out / "project.used.json").write_text(json.dumps(proj))
    script = tmp_path / "sel.py"
    script.write_text(_sel_block())
    env = {**os.environ, "BMKGEN_ORACLE": json.dumps({"pick": [["t", "L0"]]})}
    r = subprocess.run(["python3", str(script), "/geniesim_assets/bmkgen_out/p/project.used.json",
                        f"/geniesim_assets={ws}", "/geniesim_assets=/remote/assets"], env=env, capture_output=True,
                       text=True, check=True)
    v = subprocess.run(["bash", "-c", 'eval "$1"; printf "%s" "$VERIFY_REL"', "_", r.stdout], capture_output=True,
                       text=True, check=True).stdout.split("\n")
    assert v == ["artifacts/s4_tasks/cards/t.yaml", "artifacts/s6_build/t/L0_plan.json", "contract.yaml", "manifest_g2m.json"]
