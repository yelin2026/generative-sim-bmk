"""bmkgen.cli accept / state: acceptance project copy, summary, state.json recovery (no simulator, no network)"""
import json
from types import SimpleNamespace

import yaml

from bmkgen import accept, state_tools
from bmkgen import pipeline as P


def _project(tmp_path, **extra):
    out = tmp_path / "out"
    d = {"name": "t", "out": str(out), "scene": {}, "assets": [], "robot": {"id": "r"}, "llm": {"enabled": False, "backend": "off"},
         "isaac": {"cmd": "tools/run_in_isaac.sh"}, "oracle": {"runs": 3, "timeout_s": 900}, **extra}
    f = tmp_path / "p.yaml"
    f.write_text(yaml.safe_dump(d))
    return f, out


def test_sim_project_overrides(tmp_path):
    f, out = _project(tmp_path, accept={"oracle": {"runs": 2}})
    out.mkdir()
    y = yaml.safe_load(accept.sim_project(str(f), out).read_text())
    assert y["isaac"]["cmd"] == "tools/sim_host_run.sh" and y["confirm_runs"] is False and y["repair"] == {"enabled": False}
    assert y["oracle"]["runs"] == 2 and y["oracle"]["timeout_s"] == 900 and y["oracle"]["port_base"] == 19440
    assert "accept" not in y


def test_sim_project_local(tmp_path):
    """--host local (no remote sim host in the site): the project's own isaac.cmd, the local container by default"""
    f, out = _project(tmp_path)
    out.mkdir()
    assert yaml.safe_load(accept.sim_project(str(f), out, local=True).read_text())["isaac"]["cmd"] == "tools/run_in_isaac.sh"
    (tmp_path / "b").mkdir()
    f2, out2 = _project(tmp_path / "b", isaac={})
    out2.mkdir()
    assert yaml.safe_load(accept.sim_project(str(f2), out2, local=True).read_text())["isaac"]["cmd"] == "tools/run_in_isaac.sh"


def test_summarize(tmp_path):
    out = tmp_path / "out"
    a = out / "artifacts"
    (a / "s5_layout").mkdir(parents=True)
    (a / "s5_layout" / "kept_tasks.json").write_text(json.dumps({"kept": ["x", "y"]}))
    (a / "s8_oracle" / "x").mkdir(parents=True)
    for lay, ok in (("L0", True), ("L1", False)):
        (a / "s8_oracle" / "x" / f"{lay}_summary.json").write_text(json.dumps({"ok": ok}))
    s = accept.summarize(out)
    assert (s["oracle_ok"], s["oracle_layouts"], s["tasks_with_success"], s["tasks_all_ok"]) == (1, 2, 1, 0)


def test_state_rebuild_and_adopt(tmp_path):
    f, out = _project(tmp_path)
    (out / "artifacts" / "s0_ingest").mkdir(parents=True)
    (out / "artifacts" / "s0_ingest" / "a.json").write_text("{}")
    (out / "state.json").write_text('{"s0_ingest": {"status": "ok", "in_ha')          # truncated
    assert not state_tools.parses(str(f))
    done = state_tools.rebuild(str(f), ["s0_ingest", "s3_robot"], log=lambda *_: None)
    assert list(done) == ["s0_ingest"] and state_tools.parses(str(f))
    st = json.loads((out / "state.json").read_text())
    assert st["_hash_scheme"] == state_tools.HASH_SCHEME and st["s0_ingest"]["status"] == "ok"
    assert list(out.glob("state.json.corrupt_*"))
    # adopt: once per scheme only
    st["s0_ingest"]["in_hash"] = "old"
    del st["_hash_scheme"], st["s0_ingest"]["rebuilt"]
    (out / "state.json").write_text(json.dumps(st))
    assert state_tools.adopt(str(f), ["s0_ingest"], log=lambda *_: None, only_if_unmigrated=True) == {"s0_ingest": P._hash_inputs(
        P.Ctx(P.Project.load(str(f)), llm_enabled=False), __import__("bmkgen.stages.s0_ingest", fromlist=["x"]), "s0_ingest")}
    st = json.loads((out / "state.json").read_text())
    st["s0_ingest"]["in_hash"] = "changed-later"
    (out / "state.json").write_text(json.dumps(st))
    assert state_tools.adopt(str(f), ["s0_ingest"], log=lambda *_: None, only_if_unmigrated=True) == {}
    assert json.loads((out / "state.json").read_text())["s0_ingest"]["in_hash"] == "changed-later"


def test_accept_resume_skips_done_steps(tmp_path, monkeypatch):
    f, out = _project(tmp_path)
    a = SimpleNamespace(project=str(f), slots=1, host="gpu8", mode="worker", gpus=None, slot_ids=None, probe_first=True,
                        probe_max=3, probe_continue="success", resume=False, detach=False)
    acc = accept.Accept(a)
    calls = []
    for n in accept.STEPS:
        monkeypatch.setattr(acc, n, lambda n=n: calls.append(n) or 0)
    acc.status["steps"]["recover"] = {"done": True, "rc": 0}
    acc.save()
    a.resume = True
    acc2 = accept.Accept(a)
    assert acc2.dir == acc.dir
    for n in accept.STEPS:
        monkeypatch.setattr(acc2, n, lambda n=n: calls.append(n) or 0)
    acc2.run()
    assert calls == accept.STEPS[1:]
