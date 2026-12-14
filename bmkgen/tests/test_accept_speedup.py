"""acceptance wall-clock speed-ups (2026-11-29): abort-on-miss (bmkgen/grasp_miss.py), parallel probes and the early s9
null phase (tools/sim_batch.py, bmkgen/stages/s9_judge.py)"""
import importlib.util
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

from bmkgen import grasp_miss as GM
from bmkgen.stages import s9_judge

TOOLS = Path(__file__).resolve().parents[2] / "tools"
spec = importlib.util.spec_from_file_location("sim_batch_speed", TOOLS / "sim_batch.py")
PB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PB)

CLOSED = -0.909
DESC = {"kind": "jt", "name": "descend", "fix": {"obj": "Pen", "g": [0.5, 0.0, 0.8], "o_nom": [0.5, 0.0, 0.81]}}
PLAN1 = [{"kind": "jt", "name": "approach"}, DESC, {"kind": "grip", "grip": "closed", "n": 4},
         {"kind": "grip", "grip": "closed", "n": 2}, {"kind": "jt", "name": "lift_carry"}, {"kind": "drive"},
         {"kind": "grip", "grip": "open", "n": 3}]


# ---------------------------------------------------------------- abort-on-miss
def test_hand_empty_cases():
    # the three real patterns of the feas3 baseline (2026-11-29 server logs / hook frames)
    assert not GM.hand_empty("Screwdriver", ["Screwdriver"], -0.909, CLOSED, 0.02)      # held: contact reported
    assert GM.hand_empty("Pen", [], -0.70, CLOSED, 0.37)                                # approach stalled 37 cm short
    assert GM.hand_empty("PenCup", [], -0.909, CLOSED, 0.05)                           # slipped out in the lift: shut
    assert not GM.hand_empty("Pen", [], -0.20, CLOSED, 0.03)                           # still closing at the object
    assert not GM.hand_empty("Pen", ["Table"], -0.909, CLOSED, 0.30)                   # any contact: not sure, keep going
    assert not GM.hand_empty("Pen", [], None, CLOSED, None)                            # nothing known: keep going
    # grasped 10 cm off its centre (long tool): 15 cm centre distance is still in the hand
    assert not GM.hand_empty("Screwdriver", [], -0.5, CLOSED, 0.15, offset=0.10)
    assert GM.hand_empty("Screwdriver", [], -0.5, CLOSED, 0.19, offset=0.10)


def test_plan_helpers():
    assert GM.last_grasp_index(PLAN1) == 1
    assert GM.last_grasp_index([{"kind": "jt", "name": "descend", "fix": {}}]) == -1      # no object: not a grasp
    assert abs(GM.planned_offset(DESC["fix"]) - 0.01) < 1e-9
    assert GM.planned_offset({}) == 0.0


def test_miss_check_counts_and_resets():
    m = GM.MissCheck(True, CLOSED, PLAN1)
    assert not m.update(2, [], -0.909, 0.05)                    # not armed (no closed grip yet)
    m.arm("Pen", 0.01)
    assert [m.update(2, [], -0.909, 0.05) for _ in range(2)] == [False, False]
    assert not m.update(3, ["Pen"], -0.6, 0.01)                 # one good inference resets the counter
    assert [m.update(3, [], -0.909, 0.05) for _ in range(3)] == [False, False, True]
    assert m.fired and not m.update(4, [], -0.909, 0.05)        # fires once: the plan is cut a single time
    m2 = GM.MissCheck(True, CLOSED, PLAN1)
    m2.arm("Pen")
    m2.disarm()                                                 # open grip: releasing on purpose
    assert not any(m2.update(6, [], -0.909, 0.5) for _ in range(5))
    m3 = GM.MissCheck(False, CLOSED, PLAN1)                     # --abort-on-miss off
    m3.arm("Pen")
    assert not any(m3.update(3, [], -0.909, 0.5) for _ in range(5))


def test_miss_check_not_before_a_later_grasp():
    plan = PLAN1[:-1] + [{"kind": "grip", "grip": "open", "n": 3}, dict(DESC, fix=dict(DESC["fix"], obj="Cup")),
                         {"kind": "grip", "grip": "closed", "n": 4}]
    m = GM.MissCheck(True, CLOSED, plan)
    m.arm("Pen")
    assert not any(m.update(3, [], -0.909, 0.5) for _ in range(5))   # a later block grasps the cup: keep the plan
    assert m.update(9, [], -0.909, 0.5)                              # after the last descend the counter decides


def test_oracle_server_wiring():
    """the server keeps the existing drop logic and adds the miss check next to it (flag, arm at closed grip, disarm at
    open, cut the plan like abort_dropped); s8 passes the flag by default"""
    src = (Path(__file__).resolve().parents[1] / "oracle_server.py").read_text()
    assert '"--abort-on-miss"' in src and "check_miss(tg, S)" in src and 'event="abort_missed"' in src
    assert 'st["miss"].arm(st["grasp_obj"], st["grasp_off"])' in src and 'st["miss"].disarm()' in src
    s8 = (Path(__file__).resolve().parents[1] / "stages" / "s8_oracle.py").read_text()
    assert 'cfg.get("abort_on_miss", True)' in s8 and '"grasp_miss.py"' in s8


# ---------------------------------------------------------------- batch: parallel probes, early s9
def args(tmp_path, **kw):
    a = dict(project=str(tmp_path / "p.json"), stages=["s7", "s8", "s9"], tasks=None, gpus="0 1", slots=2, parallel=4,
             stagger=0, batch_dir=str(tmp_path / "batch"), consolidate=False, no_tmax=True, probe_first=True, probe_max=3,
             probe_continue="success", probe_parallel=True, s9_early=True)
    a.update(kw)
    return SimpleNamespace(**a)


def batch(tmp_path, monkeypatch, n_lay=6, tasks=("a",), **kw):
    monkeypatch.delenv("BMKGEN_ORACLE", raising=False)
    out = tmp_path / "out"
    (out / "artifacts" / "s5_layout").mkdir(parents=True, exist_ok=True)
    man = [{"task_id": t, "layout": f"L{i}", "template": "pick_place", "task": f"g_{t}_l{i}"} for t in tasks for i in range(n_lay)]
    (out / "manifest_g2m.json").write_text(json.dumps(man))
    p = {"name": "t", "out": str(out), "oracle": {"runs": 1}, "path_map": []}
    b = PB.Batch(args(tmp_path, **kw), p)
    b.plan()
    return b, out


def start(b, u):
    u.update(state="running", started=time.time(), attempts=u.get("attempts", 0) + 1, probe=b.is_probe(u),
             probe_spec=b.is_spec_probe(u))


def finish(b, out, u, outcome):
    """outcome: success | fail | s7 | infra (L units) or None (s9 units: write their result file)"""
    d = out / "artifacts"
    if u["kind"] == "L":
        t, lay = u["task"], u["layout"]
        (d / "s7_physics" / t).mkdir(parents=True, exist_ok=True)
        (d / "s7_physics" / t / f"{lay}.json").write_text(json.dumps({"ok": outcome != "s7"}))
        if outcome != "s7":
            (d / "s8_oracle" / t).mkdir(parents=True, exist_ok=True)
            end = {"success": "success", "fail": "timeout", "infra": "no_result"}[outcome]
            (d / "s8_oracle" / t / f"{lay}_summary.json").write_text(json.dumps({"ok": outcome == "success", "runs": [{"end_reason": end}]}))
    else:
        sub = "nulls" if u["kind"] == "N" else "tasks"
        (d / "s9_judge" / sub).mkdir(parents=True, exist_ok=True)
        (d / "s9_judge" / sub / f"{u['task']}.json").write_text(json.dumps({"ok": True, "results": {}}))
    b.finalize(u, 0)
    b.gate()


def test_parallel_probes_cap_and_order(tmp_path, monkeypatch):
    monkeypatch.setattr(PB, "INFRA_RETRIES", 0)                        # infra verdicts as after the reruns (test_accept_finish covers them)
    b, out = batch(tmp_path, monkeypatch, tasks=("a", "b"))
    ready = lambda: [u["name"] for u in b.queue()]                 # noqa: E731
    assert ready() == ["L__a__L0", "L__b__L0"]                      # first probe of each task first, s9 units wait
    start(b, b.units["L__a__L0"])
    q = ready()
    assert q[0] == "L__b__L0" and set(q[1:]) == {"L__a__L1", "L__a__L2"}   # 3 - 0 fails - 1 running = 2 more, queued last
    assert b.is_spec_probe(b.units["L__a__L1"]) and not b.is_spec_probe(b.units["L__b__L0"])
    start(b, b.units["L__a__L1"])
    start(b, b.units["L__a__L2"])
    assert "L__a__L3" not in ready()                                # in flight + failures = probe_max
    finish(b, out, b.units["L__a__L1"], "fail")
    assert "L__a__L3" not in ready()                                # 1 failure + 2 in flight = 3
    finish(b, out, b.units["L__a__L2"], "infra")                    # infrastructure does not count: one more probe
    assert "L__a__L3" in ready() and "L__a__L4" not in ready()
    b.probe_parallel = False
    assert "L__a__L3" not in ready()                                # off: one probe of a task at a time (old behaviour)


def _simulate(tmp_path, monkeypatch, outcomes, parallel, workers, seed):
    """drive the batch with `workers` slots, units finishing in random order; returns what ran and what was skipped"""
    b, out = batch(tmp_path, monkeypatch, n_lay=len(outcomes), probe_parallel=parallel, s9_early=False, probe_max=3)
    rng = random.Random(seed)
    running = []
    for _ in range(200):
        while len(running) < workers:              # as the driver: one dispatch per idle worker, queue recomputed
            q = [u for u in b.queue() if u["kind"] == "L"]
            if not q:
                break
            start(b, q[0])
            running.append(q[0])
        if not running:
            break
        u = running.pop(rng.randrange(len(running)))
        finish(b, out, u, outcomes[int(u["layout"][1:])])
    ran = sorted(u["layout"] for u in b.units.values() if u["kind"] == "L" and u["state"] == "done")
    skipped = sorted(u["layout"] for u in b.units.values() if u["kind"] == "L" and u["state"] == "skipped")
    peak = (b.probe_report().get("a") or {}).get("max_in_flight", 0)
    return ran, skipped, b.task_gate("a")[0], b.units["T__a"]["state"], peak


def test_parallel_probes_same_layouts_and_skips_as_sequential(tmp_path, monkeypatch):
    """the set of layouts that run, the skipped ones and the s9 gate are those of the one-at-a-time order, for random
    outcomes and finish orders (150 outcome sets x 4 worker counts)"""
    rng = random.Random(7)
    peaks = []
    for case in range(150):
        outcomes = [rng.choice(["success", "fail", "fail", "fail", "s7", "infra"]) for _ in range(6)]
        seq = _simulate(tmp_path / f"s{case}", monkeypatch, outcomes, parallel=False, workers=1, seed=case)
        for w in (2, 3, 4, 8):
            par = _simulate(tmp_path / f"p{case}_{w}", monkeypatch, outcomes, parallel=True, workers=w, seed=case + w)
            assert par[:4] == seq[:4], (outcomes, w, seq, par)
            peaks.append(par[4])
        assert seq[4] <= 1
    assert max(peaks) == 3                                              # probes really ran side by side


def test_s9_null_phase_after_first_success(tmp_path, monkeypatch):
    b, out = batch(tmp_path, monkeypatch, n_lay=4)
    n, t = b.units["N__a"], b.units["T__a"]
    assert n["expected_s"] > t["expected_s"]                        # T only finishes up when the nulls ran early
    assert not b.ready(n)                                           # no success yet
    start(b, b.units["L__a__L0"])
    finish(b, out, b.units["L__a__L0"], "success")
    assert b.ready(n) and n["pick"] == [["a", "L0"]] and n["gtasks"] == ["g_a_l0"]
    assert b.s9_opts(n) == {"s9_phase": "nulls", "s9_nulls_token": n["token"]}
    assert n["token"].endswith(":a") and n["token"].startswith(b.bid)
    start(b, n)
    for i in (1, 2, 3):
        u = b.units[f"L__a__L{i}"]
        start(b, u)
        finish(b, out, u, "fail" if i == 2 else "success")
    assert not b.ready(t)                                           # nulls still running: T waits for them
    finish(b, out, n, None)
    assert n["state"] == "done" and n["outcome"].startswith("nulls")
    assert b.ready(t) and b.s9_opts(t) == {"s9_nulls_token": n["token"]}
    assert t["pick"] == [["a", f"L{i}"] for i in range(4)]
    assert b.result_paths(n) == ["artifacts/s9_judge/nulls/a.json", "runs/g_a_l0"]


def test_s9_null_phase_skipped_when_layouts_finish_first(tmp_path, monkeypatch):
    b, out = batch(tmp_path, monkeypatch, n_lay=2)
    for i in (0, 1):
        u = b.units[f"L__a__L{i}"]
        start(b, u)
        finish(b, out, u, "success")
    assert b.units["N__a"]["state"] == "skipped" and "T runs the null policies" in b.units["N__a"]["reason"]
    assert b.ready(b.units["T__a"]) and b.s9_opts(b.units["T__a"]) == {}     # no token: s9 runs the nulls itself


def test_s9_target_is_first_layout_not_the_probe(tmp_path, monkeypatch):
    b, out = batch(tmp_path, monkeypatch, n_lay=4)
    (out / "artifacts" / "s5_layout" / "a").mkdir(parents=True)
    (out / "artifacts" / "s5_layout" / "a" / "L2.json").write_text(json.dumps({"rank": 0}))
    b.units.clear()                                                 # rank is read at plan time: re-plan
    b.plan()
    assert [u["name"] for u in b.queue()] == ["L__a__L2"]           # best-ranked layout probes first
    start(b, b.units["L__a__L2"])
    finish(b, out, b.units["L__a__L2"], "success")
    assert not b.ready(b.units["N__a"])                             # s9 runs the nulls on L0: wait for it
    start(b, b.units["L__a__L0"])
    finish(b, out, b.units["L__a__L0"], "fail")
    assert b.ready(b.units["N__a"]) and b.units["N__a"]["pick"] == [["a", "L0"]]


def test_s9_no_null_phase_without_success(tmp_path, monkeypatch):
    b, out = batch(tmp_path, monkeypatch, n_lay=3)
    for i in range(3):
        u = b.units[f"L__a__L{i}"]
        start(b, u)
        finish(b, out, u, "fail")
    assert b.units["T__a"]["state"] == "skipped" and b.units["N__a"]["state"] == "skipped"


def test_summary_reports(tmp_path, monkeypatch):
    b, out = batch(tmp_path, monkeypatch, n_lay=3)
    start(b, b.units["L__a__L0"])
    start(b, b.units["L__a__L1"])
    finish(b, out, b.units["L__a__L1"], "fail")
    finish(b, out, b.units["L__a__L0"], "success")
    r = b.probe_report()["a"]
    assert r["max_in_flight"] == 2 and r["gate"] == "open"
    assert [p["layout"] for p in r["probes"]] == ["L0", "L1"] and r["probes"][1]["parallel"]
    assert b.s9_report()["on"] and b.s9_report()["tasks"]["a"]["state"] == "queued"


# ---------------------------------------------------------------- s9_judge: null phase and its reuse
def _s9_ctx(tmp_path, monkeypatch, calls, oracle):
    out = tmp_path / "out"
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    card = out / "card.yaml"
    if not card.exists():
        card.write_text("id: K\nt_max: 120.0\n")
    (out / "contract.yaml").write_text("x: 1\n")
    man = [{"task_id": "T", "layout": f"L{i}", "template": "pick_place", "spec": str(card), "t_max_steps": 3600,
            "control_hz": 30.0} for i in range(2)]
    monkeypatch.setattr(s9_judge.genie_task, "load_manifest", lambda ctx: man)
    monkeypatch.setattr(s9_judge, "bmk_cli", lambda ctx, *a: {"ok": True, "out": ""})
    monkeypatch.setattr(s9_judge.sim_version, "describe", lambda raw, local: {})
    monkeypatch.setattr(s9_judge.sim_version, "short", lambda d: "simv1")

    def fake_nulls(ctx, e0, target, nulls, cfg, scale=None):
        calls.append(target["layout"])
        return {p: {"ok": True, "source": "sim", "failure_tags": ["never_grasped"]} for p in nulls}
    monkeypatch.setattr(s9_judge, "_null_results", fake_nulls)
    monkeypatch.setenv("BMKGEN_ORACLE", json.dumps(oracle))
    for i in range(2):          # both layouts ran s7 + s8 and succeeded unless a test overwrites them
        for sub, name, body in (("s7_physics", f"L{i}.json", {"ok": True}),
                                ("s8_oracle", f"L{i}_summary.json", {"ok": True, "duration_s": 40.0, "steps_used": 1200})):
            f = out / "artifacts" / sub / "T" / name
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(body))

    class Rev:
        def add(self, *a, **k):
            pass
    art = out / "artifacts"

    def path(*parts):
        p = art.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return SimpleNamespace(art=art, out=out, local=lambda p: p, log=lambda m: None, path=path, review=Rev(),
                           p=SimpleNamespace(path_map=[], raw={"oracle": {"null_policies": ["stand_still", "flail"]}})), card


def test_s9_null_phase_reused_by_final_run(tmp_path, monkeypatch):
    calls = []
    tok = {"s9_nulls_token": "batch1:T"}
    ctx, card = _s9_ctx(tmp_path, monkeypatch, calls, {"pick": [["T", "L0"]], "s9_phase": "nulls", **tok})
    r = s9_judge.run(ctx)
    assert r["phase"] == "nulls" and calls == ["L0"]
    assert not (ctx.art / "s9_judge" / "tasks" / "T.json").exists()              # the null phase writes no task report
    d = json.loads((ctx.art / "s9_judge" / "nulls" / "T.json").read_text())
    assert d["key"]["target"] == "L0" and d["key"]["policies"] == ["stand_still", "flail"]
    # final run over both layouts with the same token: nulls reused, same report as a full run
    ctx, _ = _s9_ctx(tmp_path, monkeypatch, calls, {"pick": [["T", "L0"], ["T", "L1"]], **tok})
    s9_judge.run(ctx)
    rep = json.loads((ctx.art / "s9_judge" / "tasks" / "T.json").read_text())
    assert calls == ["L0"] and rep["null_phase"]["reused"] and rep["null_policies"] == d["results"]
    # without the token (plain pipeline run), with another token or a changed card: the nulls run again
    for oracle, edit in (({}, None), ({"s9_nulls_token": "batch2:T"}, None), (tok, "id: K\nt_max: 121.0\n")):
        if edit:
            card.write_text(edit)
        ctx, _ = _s9_ctx(tmp_path, monkeypatch, calls, {"pick": [["T", "L0"], ["T", "L1"]], **oracle})
        s9_judge.run(ctx)
        rep = json.loads((ctx.art / "s9_judge" / "tasks" / "T.json").read_text())
        assert "null_phase" not in rep
    assert calls == ["L0", "L0", "L0", "L0"]


def test_null_phase_queued_before_layouts(tmp_path, monkeypatch):
    """a ready null phase goes ahead of the remaining (longer) layouts, behind first probes only"""
    b, out = batch(tmp_path, monkeypatch, n_lay=5, tasks=("a", "b"))
    start(b, b.units["L__a__L0"])
    finish(b, out, b.units["L__a__L0"], "success")
    q = [u["name"] for u in b.queue()]
    assert q[0] == "L__b__L0" and q[1] == "N__a"                    # probe of b first, then a's null phase
    assert b.units["N__a"]["expected_s"] < b.units["L__a__L1"]["expected_s"]   # although the layouts are longer


def test_no_close_with_probe_in_flight(tmp_path, monkeypatch):
    """a budget that drops while probes run (online feedback) closes the task only once nothing of it is in flight"""
    b, out = batch(tmp_path, monkeypatch, n_lay=4)
    for i in (0, 1):
        start(b, b.units[f"L__a__L{i}"])
    b.probe_max = 1                                                 # e.g. the feedback cut the budget meanwhile
    finish(b, out, b.units["L__a__L0"], "fail")
    assert b.task_gate("a")[0] == "probing" and b.units["L__a__L2"]["state"] == "queued"
    finish(b, out, b.units["L__a__L1"], "success")                  # the late success opens the task
    assert b.task_gate("a")[0] == "open" and b.ready(b.units["L__a__L2"])


# ---------------------------------------------------------------- s9 verdict after a late layout failure (11-30)
def test_s9_final_counts_layouts_failing_after_null_phase(tmp_path, monkeypatch):
    """the null phase runs after L0 succeeded; L1 fails later. The final run must judge both layouts: s9 not ok, the
    same verdict / oracle map as a plain run without the null phase"""
    calls = []
    tok = {"s9_nulls_token": "batch1:T"}
    ctx, _ = _s9_ctx(tmp_path, monkeypatch, calls, {"pick": [["T", "L0"]], "s9_phase": "nulls", **tok})
    s9_judge.run(ctx)
    (ctx.art / "s8_oracle" / "T" / "L1_summary.json").write_text(json.dumps({"ok": False, "duration_s": 90.0}))
    ctx, _ = _s9_ctx(tmp_path, monkeypatch, calls, {"pick": [["T", "L0"], ["T", "L1"]], **tok})
    s9_judge.run(ctx)
    early = json.loads((ctx.art / "s9_judge" / "tasks" / "T.json").read_text())
    assert early["null_phase"]["reused"] and set(early["oracle"]) == {"L0", "L1"} and not early["ok"]
    ctx, _ = _s9_ctx(tmp_path, monkeypatch, calls, {"pick": [["T", "L0"], ["T", "L1"]]})
    s9_judge.run(ctx)
    plain = json.loads((ctx.art / "s9_judge" / "tasks" / "T.json").read_text())
    for k in ("ok", "oracle", "null_policies", "t_max_s"):
        assert early[k] == plain[k], k


def test_s9_refuses_missing_summary_of_a_judged_layout(tmp_path, monkeypatch):
    """L1 ran s7 + s8 on another host and its summary never arrived: s9 must not judge from L0 alone"""
    import pytest
    calls = []
    ctx, _ = _s9_ctx(tmp_path, monkeypatch, calls, {"pick": [["T", "L0"], ["T", "L1"]]})
    (ctx.art / "s8_oracle" / "T" / "L1_summary.json").unlink()
    with pytest.raises(RuntimeError, match="L1"):
        s9_judge.run(ctx)
    (ctx.art / "s7_physics" / "T" / "L1.json").write_text(json.dumps({"ok": False}))   # s7 failed: no s8 is expected
    s9_judge.run(ctx)
    assert set(json.loads((ctx.art / "s9_judge" / "tasks" / "T.json").read_text())["oracle"]) == {"L0"}


def test_t_unit_gets_other_hosts_results_pushed(tmp_path, monkeypatch):
    """two hosts: L0 succeeds (host p), the null phase starts, L1..L3 fail on host m afterwards. Before T runs on host
    p, the s7/s8 results of all four layouts are pushed there"""
    b, out = batch(tmp_path, monkeypatch, n_lay=4)
    pushed = []

    def pool(host, ok=0):
        r = SimpleNamespace(rsync_up=lambda src, rels, dst: pushed.append((host, dst, sorted(rels))) or ok)
        return SimpleNamespace(host=host, p_out=f"/r/{host}", r=r, workers={f"w_{host}": {"slot": [2, 0], "unit": None}},
                               dispatch=lambda *a: True)
    b.pools = {"p": pool("p"), "m": pool("m")}
    b.hosts = ["p", "m"]
    start(b, b.units["L__a__L0"])
    finish(b, out, b.units["L__a__L0"], "success")
    n = b.units["N__a"]
    assert b.ready(n)
    start(b, n)
    for i in (1, 2, 3):
        start(b, b.units[f"L__a__L{i}"])
        finish(b, out, b.units[f"L__a__L{i}"], "fail")
    finish(b, out, n, None)
    t = b.units["T__a"]
    assert b.ready(t) and t["pick"] == [["a", f"L{i}"] for i in range(4)]
    assert b.dispatch(t, "w_p") and t["state"] == "running"
    (host, dst, rels), = pushed
    assert host == "p" and dst == "/r/p"
    for i in range(4):
        assert f"artifacts/s8_oracle/a/L{i}_summary.json" in rels and f"artifacts/s7_physics/a/L{i}.json" in rels
    # a failed push postpones T instead of judging from a partial set
    b.pools["m"] = pool("m", ok=23)
    t.update(state="queued", attempts=0)
    assert not b.dispatch(t, "w_m") and t["state"] == "queued" and t["attempts"] == 0
