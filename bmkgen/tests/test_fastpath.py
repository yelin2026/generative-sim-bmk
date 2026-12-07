"""12-05 acceptance fast path: drive stall + idle cap (episodes that ran to t_max), keep-passed ledger, oracle.enough
reserves in the batch, s5 oversampling defaults, export / videos limited to the BMK's layouts"""
import json
import os
import time
from pathlib import Path

from bmkgen import accept as AC
from bmkgen import primitives as PR
from bmkgen import rules
from bmkgen.tests.test_accept_speedup import PB, batch, finish, start


# ---------------------------------------------------------------- episode: drive stall, idle cap
def test_drive_stall():
    d = PR.DriveStall(calls=3, m=0.01, deg=1.0)
    assert not any(d.update(1.0 - 0.05 * k, 10.0) for k in range(10))      # getting closer: never stalls
    assert not d.update(0.5, 10.0)                                          # still 5 cm closer: progress
    assert not d.update(0.505, 10.0) and not d.update(0.5, 9.5)             # within 1 cm / 1 deg: no progress
    assert d.update(0.498, 9.2)                                             # 3rd call without progress
    d.reset()
    assert not d.update(0.5, 9.5)
    assert not d.update(0.5, 8.0) and not d.update(0.5, 8.0)               # yaw progress counts too


def test_oracle_uses_drive_stall():
    src = (Path(PR.__file__).parent / "oracle_server.py").read_text()
    assert "from bmkgen.primitives import DriveStall" in src and 'st["drive_stall"].update(dist, math.degrees(dyaw))' in src
    assert 'event="drive_stall"' in src


def test_idle_cap():
    import importlib.util
    spec = importlib.util.spec_from_file_location("sim_launch_t", Path(PR.__file__).parent / "sim_launch.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert not m.idle_cap(10.0, None, 15.0)               # never idle
    assert not m.idle_cap(20.0, 10.0, 15.0)
    assert m.idle_cap(25.0, 10.0, 15.0)
    assert not m.idle_cap(1e6, 10.0, 0.0)                 # 0 = off (old behaviour: wait for a static scene)
    assert m.IDLE_MAX_S == 15.0


# ---------------------------------------------------------------- keep-passed ledger
def _out(tmp_path, lays=("L0", "L1", "L2"), task="t1"):
    out = tmp_path / "out"
    art = out / "artifacts"
    (art / "s5_layout" / task).mkdir(parents=True)
    (art / "s5_layout" / "kept_tasks.json").write_text(json.dumps({"kept": [task]}))
    man = []
    for i, lay in enumerate(lays):
        (art / "s5_layout" / task / f"{lay}.json").write_text(json.dumps(
            {"task_id": task, "name": lay, "robot_xy": [i, 0], "robot_yaw_deg": 0, "placements": [{"xyz": [i, 1, 0]}],
             "stance_xy": [i, 0], "stance_yaw_deg": 0, "params": {}, "seed": 100 + i, "checks": {"t": time.time()}}))
        man.append({"task_id": task, "layout": lay, "template": "pick_place", "bindings": {"obj": "cola"},
                    "card_id": "c", "contract": "k", "arm": "right", "instruction": "x", "files": [], "plan": "p"})
    (out / "manifest_g2m.json").write_text(json.dumps(man))
    return out


def _s8(out, lay, ok, task="t1"):
    d = out / "artifacts" / "s8_oracle" / task
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{lay}_summary.json").write_text(json.dumps({"ok": ok, "layout": lay, "duration_s": 20}))


def test_ledger_roundtrip(tmp_path):
    out = _out(tmp_path)
    t0 = time.time() - 1
    _s8(out, "L0", True)
    _s8(out, "L1", False)
    _s8(out, "L2", True)
    assert AC.update_ledger(out, t0, "sim1", "acc1") == {"added": 2, "removed": 0}
    led = AC.load_ledger(out)["t1"]
    assert set(led) == {"L0", "L2"} and led["L0"]["sim"] == "sim1"
    # next acceptance: s8 summaries gone (another round), L2 redrawn (other placement), checks changed in L0 (ignored)
    for f in (out / "artifacts" / "s8_oracle" / "t1").glob("*"):
        f.unlink()
    f0 = out / "artifacts" / "s5_layout" / "t1" / "L0.json"
    f0.write_text(json.dumps(dict(json.loads(f0.read_text()), checks={"other": 1})))
    f2 = out / "artifacts" / "s5_layout" / "t1" / "L2.json"
    f2.write_text(json.dumps(dict(json.loads(f2.read_text()), placements=[{"xyz": [9, 9, 0]}])))
    since = time.time() - 0.5
    assert AC.keep_passed(out, "sim1") == {"t1": ["L0"]}
    s = json.loads((out / "artifacts" / "s8_oracle" / "t1" / "L0_summary.json").read_text())
    assert s["ok"] and s["kept_from"] == "acc1"
    assert AC.keep_passed(out, "sim2") == {}                     # another genie_sim / G2 control version: rerun all
    assert AC.bmk_pick(out, 5, since) == {"t1": ["L0"]}
    # a failure of a layout in the ledger removes it; the restored summary is not re-recorded
    _s8(out, "L0", False)
    assert AC.update_ledger(out, since, "sim1", "acc2") == {"added": 0, "removed": 1}
    assert "L0" not in AC.load_ledger(out)["t1"]


def test_pick_ignores_stale_summaries(tmp_path):
    out = _out(tmp_path)
    _s8(out, "L0", True)
    _s8(out, "L1", True)
    old = time.time() - 3600
    os.utime(out / "artifacts" / "s8_oracle" / "t1" / "L1_summary.json", (old, old))   # an earlier round's draw
    since = time.time() - 60
    assert AC.bmk_pick(out, 5) == {"t1": ["L0", "L1"]}           # without since: as before
    assert AC.bmk_pick(out, 5, since) == {"t1": ["L0"]}
    assert AC.s9_needs_pick(out, 5, since)                       # no s9 report of this acceptance


def test_keep_step_and_pick_yaml(tmp_path):
    import yaml
    from types import SimpleNamespace
    out = _out(tmp_path, lays=[f"L{i}" for i in range(8)])
    for lay in ("L0", "L1", "L2"):
        _s8(out, lay, True)
    AC.update_ledger(out, 0, "sim1", "acc1")
    A = object.__new__(AC.Accept)
    A.a = SimpleNamespace(bmk_layouts=5, keep_passed=True, project=str(tmp_path / "p.yaml"))
    A.out, A.status, A.status_f = out, {"steps": {"workstation": {"rc": 0}}, "sim_version": {"id": "sim1"}}, tmp_path / "s.json"
    A.log = lambda m: None
    assert A.keep() == 0
    assert A.status["keep_enough"] == {"t1": 2}
    assert [x[1] for x in A.status["keep_todo"]] == ["L3", "L4", "L5", "L6", "L7"]
    y = tmp_path / "sim_accept.yaml"
    y.write_text(yaml.safe_dump({"name": "p", "oracle": {"runs": 1, "layouts": ["L0", "L3", "L4"]}}))
    A._apply_keep(y)
    o = yaml.safe_load(y.read_text())["oracle"]
    assert o["pick"] == [["t1", "L3"], ["t1", "L4"]] and o["enough"] == {"t1": 2} and "layouts" not in o
    A.a.keep_passed = False
    assert A.keep() == 0                                         # off: nothing recorded, the batch runs everything


# ---------------------------------------------------------------- batch: oracle.enough
def test_batch_enough_reserves(tmp_path, monkeypatch):
    monkeypatch.setattr(PB, "INFRA_RETRIES", 0)
    b, out = batch(tmp_path, monkeypatch, n_lay=8, probe_first=False)
    b.enough = {"a": 2}
    ready = lambda: [u["name"] for u in b.queue() if u["kind"] == "L"]   # noqa: E731
    assert ready()                                              # 2 missing, nothing in flight
    start(b, b.units["L__a__L0"])
    start(b, b.units["L__a__L1"])
    assert ready() == []                                        # 2 in flight can close the task: L2..L7 are reserves
    finish(b, out, b.units["L__a__L0"], "fail")
    assert len(ready()) >= 1                                    # a failure: one reserve may start
    start(b, b.units["L__a__L2"])
    finish(b, out, b.units["L__a__L1"], "success")
    finish(b, out, b.units["L__a__L2"], "success")
    assert all(b.units[f"L__a__L{i}"]["state"] == "skipped" for i in range(3, 8))
    assert "enough" in b.units["L__a__L7"]["reason"]


def test_batch_without_enough_unchanged(tmp_path, monkeypatch):
    b, out = batch(tmp_path, monkeypatch, n_lay=4, probe_first=False)
    assert b.enough == {}
    assert len([u for u in b.queue() if u["kind"] == "L"]) == 4


# ---------------------------------------------------------------- s5 defaults
def test_s5_layout_section_hashed_and_oversample():
    from bmkgen.stages import s5_layout as S5
    assert "layout" in S5.PROJECT_KEYS
    assert rules.LAYOUTS_SAMPLED == 8 and rules.LAYOUTS_MIN_KEEP == 5
    src = Path(S5.__file__).read_text()
    assert 'int(self.cfg.get("per_task") or rules.LAYOUTS_SAMPLED)' in src


# ---------------------------------------------------------------- export / videos only the BMK's layouts
def test_videos_pick_filter(tmp_path):
    from bmkgen import videos as V
    sel = V.select([{"task_id": "t", "layout": "L0", "ok": True}, {"task_id": "t", "layout": "L1", "ok": False}],
                   1, failures=False)
    assert [r["layout"] for r in sel] == ["L0"]
    src = Path(V.__file__).read_text()
    assert "pick.get(tid)" in src


def test_accept_videos_only_picks(tmp_path):
    from types import SimpleNamespace
    A = object.__new__(AC.Accept)
    A.a = SimpleNamespace(no_videos=False, videos_failures=False, bmk_layouts=5, project="p.yaml")
    A.dir, A.out, A.project = tmp_path, tmp_path, "p.yaml"
    A.log = lambda m: None
    ran = []
    A.sh = lambda cmd, **kw: ran.append([str(c) for c in cmd]) or 0
    A._video_line = lambda rc: None
    A.status = {"bmk_pick": {}}
    assert A.videos() == 0 and not ran                          # nothing passed: nothing rendered
    A.status = {"bmk_pick": {"t": ["L0", "L2"]}}
    A.videos()
    assert "--pick" in ran[-1] and "--no-failures" in ran[-1]
    assert json.loads((tmp_path / "bmk_pick.json").read_text()) == {"t": ["L0", "L2"]}
    A.a.videos_failures = True
    A.videos()
    assert "--pick" not in ran[-1]                              # the old selection


# ---------------------------------------------------------------- stage keys: rules mutated at run time
def test_rules_digest_ignores_runtime_mutation(tmp_path, monkeypatch):
    from bmkgen import pipeline as P
    f = tmp_path / "x.py"
    f.write_text("n = rules.LAYOUTS_PER_TASK\n")
    d0 = P._rules_digest([f])
    monkeypatch.setattr(rules, "LAYOUTS_PER_TASK", 8)            # s5 World: project layout.per_task
    assert P._rules_digest([f]) == d0


# ---------------------------------------------------------------- s9 reuse when every BMK layout was kept
def test_s9_reuse(tmp_path):
    from types import SimpleNamespace
    out = _out(tmp_path)
    (out / "artifacts" / "s9_judge").mkdir(parents=True)
    (out / "artifacts" / "s9_judge" / "report.json").write_text(json.dumps({"t1": {"ok": True}}))
    A = object.__new__(AC.Accept)
    A.a = SimpleNamespace(bmk_layouts=5, keep_passed=True)
    A.out, A.dir = out, tmp_path / "acc"
    A.status = {"t0": 0, "sim_version": {"id": "sim1"}, "kept_passed": {"t1": ["L0", "L2"]}}
    picks = {"t1": ["L0", "L2"]}
    assert not A._s9_reusable(picks)                             # nothing recorded yet
    A._record_s9(picks)
    assert A._s9_reusable(picks)
    assert not A._s9_reusable({"t1": ["L0", "L1"]})              # another layout set
    A.status["kept_passed"] = {"t1": ["L0"]}                     # L2 ran in this acceptance: s9 again
    assert not A._s9_reusable(picks)
    A.status.update(kept_passed={"t1": ["L0", "L2"]}, sim_version={"id": "sim2"})
    assert not A._s9_reusable(picks)
    assert AC.keep_passed(out, "sim1") == {}                     # "_s9" is not a task


def test_enough_ignores_stale_s8_summary(tmp_path):
    """a summary left from an earlier run (older than the unit's start) is not a success: s7 failed, s8 never ran"""
    import importlib.util, json, os, sys, time
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("sim_batch_t", root / "tools" / "sim_batch.py")
    sb = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(root / "tools"))
    spec.loader.exec_module(sb)
    a = tmp_path / "artifacts"
    (a / "s8_oracle" / "t").mkdir(parents=True)
    (a / "s7_physics" / "t").mkdir(parents=True)
    f8 = a / "s8_oracle" / "t" / "L6_summary.json"
    f8.write_text(json.dumps({"ok": True}))
    old = time.time() - 3600
    os.utime(f8, (old, old))
    (a / "s7_physics" / "t" / "L6.json").write_text(json.dumps({"ok": False}))
    u = {"task": "t", "layout": "L6", "state": "done", "stages": ["s7_physics", "s8_oracle"], "started": time.time() - 60}
    assert sb.verdict(tmp_path, u) != "success"
    f8.write_text(json.dumps({"ok": True}))           # written during this run
    assert sb.verdict(tmp_path, u) == "success"
