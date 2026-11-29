"""s7 hold episode + s8 oracle episodes in one Isaac process (bmkgen/episode_plan.py, oracle.s7_s8_one_process);
host only, the genie process is faked."""
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from bmkgen import episode_plan as EP
from bmkgen.stages import s7_physics as S7
from bmkgen.stages import s8_oracle as S8

UP = [1, 0, 0, 0]


def test_episode_policy():
    assert EP.episode_policy("", 3, "oracle") == "oracle"
    assert [EP.episode_policy("stand_still,oracle", n, "x") for n in range(4)] == ["stand_still", "oracle", "oracle", "oracle"]
    assert EP.episode_policy(" stand_still , flail ", 1, "x") == "flail"


def test_enabled_and_hold_env():
    assert EP.enabled({}) and not EP.enabled({"s7_s8_one_process": False})
    assert not EP.enabled({"persistent": False}) and not EP.enabled({"variants": True})
    h = EP.hold_episode_env(0.25)
    assert h["BMK_SPEC"] is None and h["BMK_BINDINGS"] is None and h["BMK_SNAPSHOT"] == "0" and h[EP.HOLD_SCALE_ENV] == "0.25"
    assert EP.shift_phys({"2": {"a": 1}, "3": {"b": 2}}, 1) == {"3": {"a": 1}, "4": {"b": 2}}


def test_oracle_server_wiring():
    src = (Path(__file__).resolve().parents[1] / "oracle_server.py").read_text()
    assert '"--episode-policies"' in src and "EP_N[0] += 1" in src
    assert "if cur_policy() != \"oracle\":" in src and "a.policy != \"oracle\":\n        return null_step" not in src


# ---------------------------------------------------------------- sim_launch: per-episode environment + limits
def _fake_genie(monkeypatch):
    class StepOut:
        def __init__(self, env, max_step):
            self.max_step = max_step

        def update(self, delta_time):
            return self.max_step

    class TimeOut:
        def __init__(self, env, time_out):
            self.time_out = time_out

        def update(self, delta_time):
            return self.time_out

    so = StepOut.__init__

    def card_end_init(self, env, max_step):          # what the hook's BMK_CARD_END does: never expires by itself
        so(self, env, 10 ** 9)
    StepOut.__init__ = card_end_init
    ca = types.ModuleType("common_actions")
    ca.StepOut, ca.TimeOut = StepOut, TimeOut
    names = ["geniesim_benchmark", "geniesim_benchmark.plugins", "geniesim_benchmark.plugins.ader",
             "geniesim_benchmark.plugins.ader.action"]
    for n in names:
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    monkeypatch.setitem(sys.modules, "geniesim_benchmark.plugins.ader.action.common_actions", ca)
    sys.modules["geniesim_benchmark.plugins.ader.action"].common_actions = ca
    return ca


def test_sim_launch_episode_env(tmp_path, monkeypatch):
    from bmkgen import sim_launch as SL
    ca = _fake_genie(monkeypatch)
    monkeypatch.setenv("BMK_SPEC", "/card.yaml")
    monkeypatch.setenv("BMK_BINDINGS", "{}")
    monkeypatch.delenv("BMK_SNAPSHOT", raising=False)
    monkeypatch.delenv(EP.HOLD_SCALE_ENV, raising=False)
    f = tmp_path / "ep.json"
    f.write_text(json.dumps({"0": EP.hold_episode_env(0.2)}))
    seen = []
    mod = SimpleNamespace(get_hook_callbacks=lambda policy: seen.append(
        {k: os.environ.get(k) for k in ("BMK_SPEC", "BMK_BINDINGS", "BMK_SNAPSHOT")}) or ([], [], [], []))
    SL.patch_episode_env(str(f), mod)
    so0 = ca.StepOut(None, 900)                       # built before episode 0's hooks (genie builds the task chain early)
    mod.get_hook_callbacks(None)                      # episode 0: hold
    assert seen[-1] == {"BMK_SPEC": None, "BMK_BINDINGS": None, "BMK_SNAPSHOT": "0"}
    assert so0.update(0.0) == 180 and ca.TimeOut(None, 30.0).update(0.0) == pytest.approx(6.0)
    assert ca.StepOut(None, max_step=900).update(0.0) == 180                 # genie passes the limits by keyword
    assert ca.TimeOut(None, time_out=30.0).update(delta_time=0.0) == pytest.approx(6.0)
    mod.get_hook_callbacks(None)                      # episode 1: oracle, process values back
    assert seen[-1] == {"BMK_SPEC": "/card.yaml", "BMK_BINDINGS": "{}", "BMK_SNAPSHOT": None}
    assert ca.StepOut(None, 900).update(0.0) == 10 ** 9 and ca.TimeOut(None, 30.0).update(0.0) == 30.0
    assert so0.update(0.0) == 10 ** 9                 # an object reused across episodes gets its built limit back


# ---------------------------------------------------------------- s7 one-process mode -> s8 prerun
def _ctx(tmp_path, oracle):
    out = tmp_path / "out"
    art = out / "artifacts"
    art.mkdir(parents=True, exist_ok=True)

    def path(*parts):
        p = art.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    class Rev:
        items = {}

        def add(self, *a, **k):
            self.items[a[0]] = a

        def decided(self, rid):
            return False
    return SimpleNamespace(art=art, out=out, local=lambda p: p, log=lambda m: None, path=path, review=Rev(),
                           p=SimpleNamespace(raw={"oracle": oracle}, external={"bmk_mirror": "/x"}, robot={}), state={})


def _entry(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"task_id": "T", "layout": "L0"}))
    return {"task_id": "T", "layout": "L0", "task": "gT", "plan": str(plan), "build_hash": "b1", "control_hz": 30.0,
            "objects": [{"name": "Mug", "xyz": [0, 0, 1.0]}]}


def _episode(W, k, frames=None, success=False):
    d = Path(W) / "hook" / f"20261130-00000{k}_gT"
    d.mkdir(parents=True)
    if frames is not None:
        d.joinpath("states.jsonl").write_text("\n".join(json.dumps(f) for f in frames))
    d.joinpath("result.json").write_text(json.dumps({"result": {"success": success, "end_reason": "success" if success else "timeout",
                                                                "steps_used": 300},
                                                     "diag": {"ticks": 300, "sim_time_first": 0.0, "sim_time_last": 5.0}}))


def _fake_process(tmp_path, monkeypatch, static: bool, calls: list):
    def fake(ctx, e, policy, tags, judge=True, extra_env=None, timeout_s=None, offset=0, episode_policies=None,
             episode_env=None, watch=None):
        calls.append({"policy": policy, "tags": tags, "episode_policies": episode_policies, "episode_env": episode_env,
                      "extra_env": extra_env})
        W = tmp_path / "out" / "runs" / "gT" / f"run{len(calls)}"
        end = [0, 0, 1.0] if static else [0.2, 0, 1.0]
        _episode(W, 0, [{"t": 0.6, "objects": {"Mug": {"pos": [0, 0, 1.0], "quat": UP}}, "joints": {}, "robot_contacts": []},
                        {"t": 4.0, "objects": {"Mug": {"pos": end, "quat": UP}}, "joints": {}, "robot_contacts": []}])
        stopped = watch(W)
        n = 1 if stopped else len(tags)
        for k in range(1, n):
            _episode(W, k, success=True)
        out = []
        for k, t in enumerate(tags):
            s = S8._summ(sorted(Path(W).glob("hook/*/result.json"))[k]) if k < n else S8._summ(None)
            s.update(run_dir=str(W), tag=t, episode=k, wall_s=99.0, policy=EP.episode_policy(",".join(episode_policies), k, policy))
            if stopped:
                s["stopped"] = stopped
            out.append(s)
        return out
    monkeypatch.setattr(S8, "run_episodes", fake)
    monkeypatch.setattr(S8, "run_episode", lambda *a, **k: pytest.fail("s8 must not start Isaac again"))
    monkeypatch.setattr(S7, "run_episode", lambda *a, **k: pytest.fail("no separate hold run"))


def test_s7_one_process_pass_then_s8_takes_episodes(tmp_path, monkeypatch):
    monkeypatch.delenv("BMKGEN_ORACLE", raising=False)
    ctx = _ctx(tmp_path, {"runs": 2, "physics_extremes": False, "ik_check": False})
    e = _entry(tmp_path)
    calls = []
    _fake_process(tmp_path, monkeypatch, True, calls)
    rep = S7.run_one_process(ctx, e, 0, 0.2, (60.0, "free_base"), [e])
    c = calls[0]
    assert c["policy"] == "oracle" and c["tags"] == ["hold", "oracle_r1", "oracle_r2"]
    assert c["episode_policies"] == ["stand_still", "oracle"] and c["episode_env"] == {"0": EP.hold_episode_env(0.2)}
    assert rep["ok"] and rep["states"].endswith("20261130-000000_gT/states.jsonl") and rep["one_process"]["episodes"] == 3
    assert rep["rate"]["physics_hz_measured"] == 60.0
    assert EP.prerun_path(ctx, e).exists()
    # s8 of the same unit: takes the two oracle episodes, no Isaac start, normal summary
    monkeypatch.setattr(S8.genie_task, "load_manifest", lambda ctx: [dict(e)])
    monkeypatch.setattr(S8.sim_version, "describe", lambda raw, local: {})
    monkeypatch.setattr(S8.sim_version, "short", lambda d: "simv1")
    monkeypatch.setattr(S8.traj_reuse, "enabled", lambda cfg: False)
    monkeypatch.setattr(S8.traj_reuse, "reuse_info", lambda d: None)
    r = S8.run(ctx)
    summ = json.loads((ctx.art / "s8_oracle" / "T" / "L0_summary.json").read_text())
    assert r["ok"] and summ["ok"] and [x["tag"] for x in summ["runs"]] == ["oracle_r1", "oracle_r2"]
    assert not EP.prerun_path(ctx, e).exists() and EP.take_prerun(ctx, e, S8.ocfg(ctx)) is None   # consumed


def test_s7_one_process_fail_stops_and_leaves_no_prerun(tmp_path, monkeypatch):
    monkeypatch.delenv("BMKGEN_ORACLE", raising=False)
    ctx = _ctx(tmp_path, {"runs": 2, "physics_extremes": False})
    e = _entry(tmp_path)
    calls = []
    _fake_process(tmp_path, monkeypatch, False, calls)
    rep = S7.run_one_process(ctx, e, 0, 0.2, (60.0, "free_base"), [e])
    assert not rep["ok"] and "Mug" in rep["bad_objects"] and rep["one_process"]["stopped"]
    assert not EP.prerun_path(ctx, e).exists()


def test_prerun_token(tmp_path):
    ctx = _ctx(tmp_path, {})
    e = _entry(tmp_path)
    EP.write_prerun(ctx, e, {"runs": 1}, {"runs": [{}]}, lambda p, t: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text(t)))
    assert EP.take_prerun(ctx, e, {"runs": 2}) is None                     # other oracle config: not taken
    assert not EP.prerun_path(ctx, e).exists()                              # and never offered again
    EP.write_prerun(ctx, e, {"runs": 1, "pick": [["T", "L0"]]}, {"runs": [{}]}, lambda p, t: p.write_text(t))
    assert EP.take_prerun(ctx, e, {"runs": 1, "pick": [["T", "L1"]]}) is not None   # pick does not matter
    EP.write_prerun(ctx, e, {}, {"runs": [{}]}, lambda p, t: p.write_text(t))
    Path(e["plan"]).write_text(json.dumps({"changed": 1}))
    assert EP.take_prerun(ctx, e, {}) is None                               # plan changed


def test_s7_run_uses_separate_run_when_off(tmp_path, monkeypatch):
    monkeypatch.setenv("BMKGEN_ORACLE", json.dumps({"s7_s8_one_process": False}))
    ctx = _ctx(tmp_path, {})
    e = _entry(tmp_path)
    monkeypatch.setattr(S7.genie_task, "load_manifest", lambda ctx: [dict(e)])
    monkeypatch.setattr(S7, "layout_key", lambda ctx, st, e: "k")
    monkeypatch.setattr(S7.sim_version, "describe", lambda raw, local: {})
    monkeypatch.setattr(S7.sim_version, "short", lambda d: "simv1")
    monkeypatch.setattr(S7, "run_one_process", lambda *a, **k: pytest.fail("switch is off"))
    got = []

    def hold(ctx, e, policy, tag="", judge=True, extra_env=None, timeout_s=None, offset=0):
        got.append((policy, judge, extra_env))
        W = tmp_path / "out" / "runs" / "gT" / "hold"
        _episode(W, 0, [{"t": 0.6, "objects": {"Mug": {"pos": [0, 0, 1.0], "quat": UP}}, "joints": {}, "robot_contacts": []}])
        return dict(S8._summ(next(W.glob("hook/*/result.json"))), run_dir=str(W))
    monkeypatch.setattr(S7, "run_episode", hold)
    r = S7.run(ctx)
    assert r["ok"] and got[0][0] == "stand_still" and not got[0][1] and got[0][2]["BMK_SNAPSHOT"] == "0"
