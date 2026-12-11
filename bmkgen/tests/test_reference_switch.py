"""oracle.reference_solution switch (12-10): default every layout gets a full reference solution; off = cheap checks
only (s5 reach + collision, s7 settle, s8 offline IK plan, offline null policies per layout), no oracle episode."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

from bmkgen import accept as AC
from bmkgen import bmk_report as BR
from bmkgen import episode_plan as EP
from bmkgen import export_eval as EX
from bmkgen.stages import s8_oracle as S8
from bmkgen.stages import s9_judge as S9
from bmkgen.tests.test_fastpath import _out


def test_reference_on_values():
    assert EP.reference_on({}) and EP.reference_on({"reference_solution": True})
    for v in (False, "off", "OFF", "none", "false", "no", 0, "0"):
        assert not EP.reference_on({"reference_solution": v}), v
    assert EP.enabled({}) and not EP.enabled({"reference_solution": False})     # no s7+s8 joint process without oracle


class _Review:
    def __init__(self):
        self.items = {}

    def add(self, rid, stage, text, **kw):
        self.items[rid] = text


def _ctx(tmp_path, oracle=None):
    art = tmp_path / "artifacts"

    def path(*parts):
        p = art.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return SimpleNamespace(p=SimpleNamespace(raw={"oracle": oracle or {}}), art=art, out=tmp_path, path=path,
                           log=lambda *a: None, review=_Review(), local=lambda x: x)


def _e(lay="L0"):
    return {"task_id": "t1", "task": f"g_t1_{lay}", "layout": lay, "template": "pick_place", "_key": "k"}


def _patch(monkeypatch, offline):
    monkeypatch.setattr(S8.sim_version, "describe", lambda *a: {})
    monkeypatch.setattr(S8.sim_version, "short", lambda d: "sv")
    monkeypatch.setattr(S9, "offline_null", offline)
    sim_runs = []

    def run_episode(ctx, e, pol, tag="", offset=0, **kw):
        sim_runs.append(pol)
        return {"success": False, "end_reason": "timeout", "failure_tags": ["never_grasped"]}
    monkeypatch.setattr(S8, "run_episode", run_episode)
    return sim_runs


def test_cheap_summary_pass_and_fail(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, {"reference_solution": False})
    good = {"success": False, "end_reason": "timeout", "failure_tags": ["never_grasped"]}
    sim = _patch(monkeypatch, lambda ctx, e, pol: dict(good) if pol == "stand_still" else
                 {"success": False, "end_reason": "false_claim", "failure_tags": []})
    s = S8.cheap_summary(ctx, _e(), {"ok": True, "msg": "plan ok"})
    assert s["ok"] and s["reference"] == "off" and s["runs"] == [] and s["duration_s"] is None
    assert set(s["checks"]["nulls"]) == {"stand_still", "declare_done"} and sim == []     # flail stays in s9
    assert not S8.cheap_summary(ctx, _e(), {"ok": False, "msg": "no IK"})["ok"]
    assert not S8.cheap_summary(ctx, _e(), None)["ok"]
    # the task already done at the start: stand_still "succeeds" -> the layout is rejected
    _patch(monkeypatch, lambda ctx, e, pol: {"success": True, "end_reason": "success", "failure_tags": []})
    s = S8.cheap_summary(ctx, _e(), {"ok": True})
    assert not s["ok"] and any("null stand_still" in w for w in s["why"])


def test_cheap_summary_falls_back_to_sim(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, {"reference_solution": False, "null_policies": ["stand_still"]})
    sim = _patch(monkeypatch, lambda ctx, e, pol: None)          # s7 frames not usable here
    s = S8.cheap_summary(ctx, _e(), {"ok": True})
    assert sim == ["stand_still"] and s["ok"] and s["checks"]["nulls"]["stand_still"]["source"] == "sim"


def test_s8_run_off_runs_no_oracle_episode(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, {"reference_solution": "off", "ik_check": False})
    man = [_e("L0"), _e("L1")]
    monkeypatch.setattr(S8.genie_task, "load_manifest", lambda ctx: [dict(e) for e in man])
    monkeypatch.setattr(S8, "layout_key", lambda *a, **k: "k")
    monkeypatch.setattr(S8, "reusable", lambda *a: None)
    called = []
    monkeypatch.setattr(S8, "ik_check", lambda ctx, m: called.append(len(m)) or
                        {"t1/L0": {"ok": True}, "t1/L1": {"ok": False, "msg": "unreachable"}})
    monkeypatch.setattr(S8, "run_episodes", lambda *a, **k: (_ for _ in ()).throw(AssertionError("oracle ran")))
    _patch(monkeypatch, lambda ctx, e, pol: {"success": False, "end_reason": "false_claim" if pol == "declare_done"
                                             else "timeout", "failure_tags": ["never_grasped"]})
    r = S8.run(ctx)
    assert called == [2]                                          # ik_check forced on although ik_check: false
    assert r["reference"] == "off" and r["layouts"] == {"t1/L0": True, "t1/L1": False} and not r["ok"]
    s0 = json.loads((ctx.art / "s8_oracle" / "t1" / "L0_summary.json").read_text())
    assert s0["ok"] and s0["reference"] == "off"
    assert "s8.g_t1_L1" in ctx.review.items


def test_ledger_keeps_cheap_pass_only_for_cheap_acceptance(tmp_path):
    out = _out(tmp_path)
    d = out / "artifacts" / "s8_oracle" / "t1"
    d.mkdir(parents=True, exist_ok=True)
    (d / "L0_summary.json").write_text(json.dumps({"ok": True, "layout": "L0", "reference": "off"}))
    (d / "L1_summary.json").write_text(json.dumps({"ok": True, "layout": "L1", "duration_s": 30}))
    AC.update_ledger(out, time.time() - 5, "sim1", "acc1")
    assert AC.keep_passed(out, "sim1") == {"t1": ["L1"]}                       # full acceptance: L0 must be solved
    assert AC.keep_passed(out, "sim1", reference_off=True) == {"t1": ["L0", "L1"]}


def test_export_ref_and_report_labels(tmp_path):
    art = tmp_path / "artifacts"
    (art / "s9_judge" / "tasks").mkdir(parents=True)
    (art / "s9_judge" / "tasks" / "t1.json").write_text(json.dumps(
        {"oracle": {"L0": {"ok": True, "duration_s": None, "reference": "off"}, "L1": {"ok": True, "duration_s": 40}}}))
    r = EX._ref_results(art)
    assert r[("t1", "L0")]["reference"] == "off" and "reference" not in r[("t1", "L1")]
    off = {"ref": "5/5", "ref_all": "48/50", "ref_mode": "off"}
    assert "未跑" in BR._ref_cell(off) and "空策略判失败" in BR._ref_line(off)
    assert BR._ref_cell({"ref": "5/5"}) == "5/5" and BR._ref_line({"ref": "5/5", "ref_all": "7/8"}) == "参考解：包内 5/5，全部 layout 7/8"


def test_sim_project_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(AC, "_load", lambda p: {"name": "x", "oracle": {"runs": 3}, "accept": {"oracle": {"runs": 1}}})
    import yaml
    y = AC.sim_project("p.yaml", tmp_path)
    assert "reference_solution" not in yaml.safe_load(y.read_text())["oracle"]          # default: project value
    y = AC.sim_project("p.yaml", tmp_path, reference=False)
    o = yaml.safe_load(y.read_text())["oracle"]
    assert o["reference_solution"] is False and o["runs"] == 1


def test_accept_reference_off_resolution(tmp_path, monkeypatch):
    a = SimpleNamespace(reference_solution=None)
    acc = SimpleNamespace(a=a, project="p.yaml")
    monkeypatch.setattr(AC, "_load", lambda p: {"oracle": {}, "accept": {"oracle": {"reference_solution": False}}})
    assert AC.Accept._reference_off(acc) is True
    a.reference_solution = True                                   # --reference-solution wins over the project
    assert AC.Accept._reference_off(acc) is False
