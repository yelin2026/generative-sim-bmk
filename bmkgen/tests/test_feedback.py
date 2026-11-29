"""outcome feedback (bmkgen/feedback.py): per-task probe budget from earlier oracle outcomes of the same object asset /
goal support and oracle code version, and its use in the batch gate (tools/p110_batch.py)"""
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

from bmkgen import feedback as FB

TOOLS = Path(__file__).resolve().parents[2] / "tools"
spec = importlib.util.spec_from_file_location("p110_batch_fb", TOOLS / "p110_batch.py")
PB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PB)

C = {"min_n": 3, "dead_budget": 1, "use_dst": True}


def summ(ok=False, ff=None, end="timeout", tags=None, **kw):
    t = list(tags or []) + ([f"first_fail:{ff}"] if ff else [])
    return {"ok": ok, "runs": [{"end_reason": end, "failure_tags": t, "sim_exit": 0}], **kw}


def rec(stage, obj="obj/pen", dst="tray", code="K", task="x", scene="lab"):
    return {"stage": stage, "obj": obj, "dst": dst, "code": code, "task": task, "scene": scene, "template": "pick_place"}


def test_stage_of():
    assert FB.stage_of(summ(ok=True, end="success")) == "ok"
    assert FB.stage_of(summ(ff="lifted", tags=["lost:grasp"])) == "lifted"
    assert FB.stage_of(summ(ff="placed")) == "placed"
    assert FB.stage_of(summ(end=None)) == "infra"
    assert FB.stage_of(summ(tags=["no_result"])) == "infra"
    assert FB.stage_of({"ok": False, "plan_error": "ik", "runs": []}) == "infra"
    assert FB.stage_of(summ(ff="navigated")) == "other"            # not attributable to object or goal


def test_budget_object_never_carried():
    m = {"template": "pick_place", "obj": "obj/pen", "dst": "tray", "scene": "lab"}
    recs = [rec("lifted"), rec("grasp"), rec("carried", task="y")]
    b, why, ev = FB.budget(m, "K", recs, C)
    assert b == 1 and "never carried" in why and ev["obj_n"] == 3 and ev["obj_carried"] == 0
    assert FB.budget(m, "K", recs[:2], C)[0] is None                       # fewer than min_n: no prior
    assert FB.budget(m, "K", recs + [rec("placed")], C)[0] is None          # carried once (placement failed): object fine
    assert FB.budget(m, "K2", recs, C)[0] is None                           # other oracle code: old failures do not count
    assert FB.budget(dict(m, obj="obj/cup"), "K", recs, C)[0] is None       # other object
    assert FB.budget(m, "K", recs + [rec("infra")] * 5, C)[2]["obj_n"] == 3  # infrastructure is no evidence
    own = [dict(r, project="P") for r in recs]
    assert FB.budget(m, "K", own, C, exclude_task=("P", "x"))[0] is None    # own layouts in this project: probe-max handles them
    assert FB.budget(m, "K", own, C, exclude_task=("Q", "x"))[0] == 1       # same task id in another project: history


def test_budget_goal_never_accepted():
    m = {"template": "pick_place", "obj": "obj/new", "dst": "stool", "scene": "lab"}
    recs = [rec("placed", obj=f"obj/{i}", dst="stool") for i in range(3)]
    b, why, _ = FB.budget(m, "K", recs, C)
    assert b == 1 and "goal stool" in why
    assert FB.budget(m, "K", recs + [rec("ok", obj="obj/z", dst="stool")], C)[0] is None
    assert FB.budget(dict(m, scene="other"), "K", recs, C)[0] is None       # same support name in another scene
    assert FB.budget(m, "K", recs, dict(C, use_dst=False))[0] is None
    assert FB.budget(m, "K", [rec("lifted", obj=f"obj/{i}", dst="stool") for i in range(3)], C)[0] is None  # never reached it


def test_code_key_follows_oracle_files(tmp_path):
    for f in FB.CODE_FILES:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("a")
    k = FB.code_key(tmp_path, "v1")
    assert k == FB.code_key(tmp_path, "v1") and k != FB.code_key(tmp_path, "v2")
    (tmp_path / FB.CODE_FILES[0]).write_text("b")
    assert FB.code_key(tmp_path, "v1") != k


def _project(tmp_path, tasks):
    out = tmp_path / "out"
    (out / "artifacts" / "s4_tasks").mkdir(parents=True, exist_ok=True)
    (out / "artifacts" / "s4_tasks" / "tasks.json").write_text(json.dumps([
        {"task_id": t, "template": "pick_place", "bindings": {"obj": o, "src": "a", "dst": d}} for t, o, d in tasks]))
    p = {"name": "proj", "out": str(out), "scene": {"usd": "/x/background/lab/b.usda"},
         "assets": [{"id": "pen", "path": "{assets_root}/objects/pen/A.usda"}, {"id": "cup", "path": "{assets_root}/objects/cup/A.usda"}],
         "feedback": {"enabled": True, "db": str(tmp_path / "db.jsonl")}, "oracle": {"runs": 1}, "path_map": []}
    return p, out


def _write_s8(out, t, lay, s):
    (out / "artifacts" / "s8_oracle" / t).mkdir(parents=True, exist_ok=True)
    (out / "artifacts" / "s8_oracle" / t / f"{lay}_summary.json").write_text(json.dumps(s))


def test_batch_feedback_history_online_flush(tmp_path):
    p, out = _project(tmp_path, [("pp__pen__a__t", "pen", "t"), ("pp__pen__b__t", "pen", "t"), ("pp__cup__a__t", "cup", "t")])
    fb = FB.BatchFeedback(p, out, tmp_path, "v")
    assert fb.enabled and fb.meta["pp__pen__a__t"]["obj"] == "objects/pen/A.usda" and fb.meta["pp__pen__a__t"]["scene"] == "lab/b.usda"
    assert fb.probe_max("pp__pen__b__t", 3) == (3, "")                         # no history
    for i in range(3):                                                          # this batch: task 1's pen slips 3 times
        _write_s8(out, "pp__pen__a__t", f"L{i}", summ(ff="lifted"))
        fb.note("pp__pen__a__t", f"L{i}")
    b, why = fb.probe_max("pp__pen__b__t", 3)
    assert b == 1 and "never carried" in why                                    # online: the sibling pen task gets 1 probe
    assert fb.probe_max("pp__cup__a__t", 3) == (3, "")
    assert fb.probe_max("pp__pen__a__t", 3) == (3, "")                          # own failures are not a prior
    fbo = FB.BatchFeedback(dict(p, name="proj2"), out, tmp_path, "v")           # another project, same task id
    fbo.hist = list(fb.live.values())
    assert fbo.probe_max("pp__pen__a__t", 3)[0] == 1
    assert fb.flush() == 3 and fb.flush() == 0                                  # once per layout / code version
    fb2 = FB.BatchFeedback(p, out, tmp_path, "v")                               # next batch, same code: history
    assert len(fb2.hist) == 3 and fb2.probe_max("pp__pen__b__t", 3)[0] == 1
    fb3 = FB.BatchFeedback(p, out, tmp_path, "v-new")                           # new genie / oracle version: no prior
    assert fb3.probe_max("pp__pen__b__t", 3) == (3, "")
    off = FB.BatchFeedback(dict(p, feedback={"enabled": False, "db": p["feedback"]["db"]}), out, tmp_path, "v")
    assert not off.enabled and off.probe_max("pp__pen__b__t", 3) == (3, "") and off.flush() == 0


def test_harvest_batch_window(tmp_path, monkeypatch):
    p, out = _project(tmp_path, [("pp__pen__a__t", "pen", "t")])
    pf = tmp_path / "p.yaml"
    import yaml
    pf.write_text(yaml.safe_dump(p))
    bd = out / "p110_batch" / "b1"
    (bd / "units").mkdir(parents=True)
    _write_s8(out, "pp__pen__a__t", "L0", summ(ff="grasp"))
    _write_s8(out, "pp__pen__a__t", "L1", summ(ok=True, end="success"))
    now = time.time()
    (bd / "progress.json").write_text(json.dumps({"project": str(pf), "units": [
        {"kind": "L", "task": "pp__pen__a__t", "layout": "L0", "state": "done", "started": now - 100},
        {"kind": "L", "task": "pp__pen__a__t", "layout": "L1", "state": "done", "started": now - 50},
        {"kind": "L", "task": "pp__pen__a__t", "layout": "L2", "state": "skipped"}]}))
    db = tmp_path / "h.jsonl"
    assert FB.harvest_batch(bd, db) == 2 and FB.harvest_batch(bd, db) == 0
    assert sorted(r["stage"] for r in FB.load(db)) == ["grasp", "ok"]
    import os
    old = now - 5 * 86400                                                       # summary rewritten long before: not this batch's
    os.utime(out / "artifacts" / "s8_oracle" / "pp__pen__a__t" / "L0_summary.json", (old, old))
    assert FB.harvest_batch(bd, tmp_path / "h2.jsonl") == 1


# ---------------------------------------------------------------- batch gate
def args(tmp_path, **kw):
    a = dict(project=str(tmp_path / "p.json"), stages=["s7", "s8", "s9"], tasks=None, gpus="0 1", slots=2, parallel=4,
             stagger=0, batch_dir=str(tmp_path / "batch"), consolidate=False, no_tmax=True, probe_first=True, probe_max=3,
             probe_continue="success", probe_parallel=True, s9_early=False)
    a.update(kw)
    return SimpleNamespace(**a)


def _batch(tmp_path, monkeypatch, enabled=True, n_lay=5):
    monkeypatch.delenv("BMKGEN_ORACLE", raising=False)
    tasks = [("pp__pen__a__t", "pen", "t"), ("pp__cup__a__t", "cup", "t")]
    p, out = _project(tmp_path, tasks)
    p["feedback"]["enabled"] = enabled
    (out / "artifacts" / "s5_layout").mkdir(parents=True, exist_ok=True)
    man = [{"task_id": t, "layout": f"L{i}", "template": "pick_place", "task": f"g_{t}_l{i}"} for t, _, _ in tasks for i in range(n_lay)]
    (out / "manifest_g2m.json").write_text(json.dumps(man))
    # history: the pen was never carried in 3 layouts of an earlier project with this code
    ck = FB.code_key(PB.REPO, None)
    FB.append(Path(p["feedback"]["db"]), [dict(rec("lifted", obj="objects/pen/A.usda", dst="z", code=ck, task=f"old{i}"),
                                              project="old", layout="L0", seed=i) for i in range(3)])
    b = PB.Batch(args(tmp_path), p)
    b.plan()
    return b, out


def _finish(b, out, u, ok):
    t, lay = u["task"], u["layout"]
    d = out / "artifacts"
    (d / "s7_physics" / t).mkdir(parents=True, exist_ok=True)
    (d / "s7_physics" / t / f"{lay}.json").write_text(json.dumps({"ok": True}))
    _write_s8(out, t, lay, summ(ok=True, end="success") if ok else summ(ff="lifted"))
    b.finalize(u, 0)
    b.gate()


def _start(b, u):
    u.update(state="running", started=time.time(), attempts=u.get("attempts", 0) + 1, probe=b.is_probe(u),
             probe_spec=b.is_spec_probe(u))


def test_batch_gate_dead_prior_one_probe(tmp_path, monkeypatch):
    b, out = _batch(tmp_path, monkeypatch)
    ready = lambda: [u["name"] for u in b.queue() if u["kind"] == "L"]       # noqa: E731
    _start(b, b.units["L__pp__pen__a__t__L0"])
    q = ready()
    assert "L__pp__pen__a__t__L1" not in q                   # budget 1: no parallel second probe of the pen task
    _start(b, b.units["L__pp__cup__a__t__L0"])
    assert {"L__pp__cup__a__t__L1", "L__pp__cup__a__t__L2"} <= set(ready())   # cup: the usual 3
    _finish(b, out, b.units["L__pp__pen__a__t__L0"], ok=False)
    st, why = b.task_gate("pp__pen__a__t")
    assert st == "closed" and "feedback: object" in why
    assert all(b.units[f"L__pp__pen__a__t__L{i}"]["state"] == "skipped" for i in range(1, 5))
    rep = b.feedback_report()
    assert rep["budgets"]["pp__pen__a__t"]["budget"] == 1 and rep["appended"] == 1


def test_batch_gate_dead_prior_probe_success_opens(tmp_path, monkeypatch):
    b, out = _batch(tmp_path, monkeypatch)
    _start(b, b.units["L__pp__pen__a__t__L0"])
    _finish(b, out, b.units["L__pp__pen__a__t__L0"], ok=True)
    assert b.task_gate("pp__pen__a__t")[0] == "open"
    assert all(b.units[f"L__pp__pen__a__t__L{i}"]["state"] == "queued" for i in range(1, 5))


def test_batch_gate_feedback_off_unchanged(tmp_path, monkeypatch):
    b, out = _batch(tmp_path, monkeypatch, enabled=False)
    _start(b, b.units["L__pp__pen__a__t__L0"])
    assert {"L__pp__pen__a__t__L1", "L__pp__pen__a__t__L2"} <= {u["name"] for u in b.queue()}
    _finish(b, out, b.units["L__pp__pen__a__t__L0"], ok=False)
    assert b.task_gate("pp__pen__a__t")[0] == "probing"
    assert b.feedback_report() == {"enabled": False}
    assert not Path(tmp_path / "db.jsonl").read_text().count("\n") > 3        # nothing appended when off
