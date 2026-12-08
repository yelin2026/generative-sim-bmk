"""layout.feas_prior (2026-12-08): learned feasibility gate before the plan check - the logistic model ranks
separable draws, the gate stays off until enough labelled passes, exploration seeds are never skipped, a skipped
draw is counted (feas_skip) without a label, plan-checked draws train the next gate"""
import numpy as np

from bmkgen import feas_prior as FP
from bmkgen.schema import Layout, Placement, TaskSpec
from bmkgen.stages import s5_layout as S5


def _data(n=400, n_pos=8, seed=0):
    """positives near x = 1 (with noise in an irrelevant feature), negatives spread over [-2, 2]"""
    r = np.random.default_rng(seed)
    F, Y = [], []
    for i in range(n):
        pos = i % (n // n_pos) == 0
        x = 1.0 + 0.1 * r.standard_normal() if pos else r.uniform(-2, 2)
        F.append({"x": x, "junk": r.standard_normal(), "x2": (x - 1.0) ** 2})
        Y.append(int(pos))
    return F, Y


def test_fit_ranks_positives_above_most_negatives():
    F, Y = _data()
    m = FP.fit(F, Y)
    s = m.score(F)
    y = np.asarray(Y)
    assert s[y == 1].min() > np.quantile(s[y == 0], 0.6)
    m2 = FP.Model.from_dict(m.to_dict())          # the gate travels to the workers as a dict
    assert np.allclose(m2.score(F), s)
    assert FP.fit(F, [0] * len(F)) is None and FP.fit(F[:3], [1, 0, 0], min_pos=2) is None


def test_missing_feature_takes_the_training_mean():
    F, Y = _data()
    m = FP.fit(F, Y)
    assert np.isfinite(m.score([{"x": 1.0}])[0])


def test_gate_waits_for_enough_labelled_passes():
    F, Y = _data(n_pos=8)
    assert FP.gate(F[:50], Y[:50]) is None                       # < feas_min_n labelled draws
    few = [y if i < 60 else 0 for i, y in enumerate(Y)]           # 2 passes
    assert sum(few) < 3 and FP.gate(F, few) is None
    g = FP.gate(F, Y, {"feas_q": 0.5, "feas_eps": 0.0, "feas_loo": 0})
    s = FP.Model.from_dict(g["model"]).score(F)
    assert abs((s < g["thr"]).mean() - 0.5) < 0.02                # threshold = q-quantile of the labelled scores
    assert g["n"] == len(Y) and g["n_pos"] == sum(Y)


def test_loo_lowers_the_quantile_when_unseen_passes_rank_low():
    F, Y = _data()
    g = FP.gate(F, Y, {"feas_q": 0.5, "feas_loo": 0.8})
    assert len(g["loo"]) == sum(Y) and g["q"] == 0.5             # separable: every held-out pass ranks high
    r = np.random.default_rng(3)
    Fr = [{"a": r.standard_normal(), "b": r.standard_normal()} for _ in F]   # features carry no signal
    gr = FP.gate(Fr, Y, {"feas_q": 0.5, "feas_loo": 0.5})
    assert gr["q"] < 0.5 and gr["q"] == 0.5 * min(gr["loo"])
    s = FP.Model.from_dict(gr["model"]).score(Fr)
    assert abs((s < gr["thr"]).mean() - gr["q"]) < 0.02


def test_explore_is_a_stable_seed_share():
    seeds = range(20000)
    share = np.mean([FP.explore(s, 0.15) for s in seeds])
    assert abs(share - 0.15) < 0.01
    assert [FP.explore(s, 0.15) for s in range(50)] == [FP.explore(s, 0.15) for s in range(50)]
    assert not any(FP.explore(s, 0.0) for s in range(1000))


def test_skip_respects_threshold_and_exploration():
    F, Y = _data()
    g = FP.gate(F, Y, {"feas_eps": 0.0})
    bad = {"x": -1.9, "junk": 0.0, "x2": 8.41}
    good = {"x": 1.0, "junk": 0.0, "x2": 0.0}
    assert FP.skip(g, bad, 1)[0] and not FP.skip(g, good, 1)[0]
    assert FP.skip(None, bad, 1) == (False, None)
    g["eps"] = 0.15
    expl = next(s for s in range(1000) if FP.explore(s, 0.15))
    assert FP.skip(g, bad, expl) == (False, None)                 # exploration draw: always plan-checked


# ---------------------------------------------------------------- s5 integration
class _W:
    def __init__(self, **cfg):
        self.cfg = {"plan_check": True, **cfg}

    def irm_map(self):
        return None


def _task():
    return TaskSpec(task_id="t0", template="put_in_container", name_zh="", instructions_zh=[], instructions_en=[],
                    bindings={}, skills=[], capabilities=[])


def _layout(x):
    return Layout("t0", "", (x, 0.0), 0.0, [Placement("/World/Objects/o", "o", (x, 0, 0.8), 0.0)], stance_xy=(x, 0.0),
                  params={"primary_xy": [x, 0.0]})


def _patch(monkeypatch, x, ok):
    class _Sampler:
        def __init__(self, w, t, rng):
            pass

        def sample(self):
            return _layout(x)

    calls = []
    monkeypatch.setattr(S5, "Sampler", _Sampler)
    monkeypatch.setattr(S5, "check_layout", lambda w, t, L: {c: {"ok": True} for c in S5.CHECK_ORDER})
    monkeypatch.setattr(S5, "plan_check", lambda w, t, L: calls.append(1) or {"ok": ok, "detail": {"kind": "" if ok else "carry"}})
    monkeypatch.setattr(FP, "features", lambda w, t, L: {"x": L.robot_xy[0], "x2": (L.robot_xy[0] - 1.0) ** 2})
    return calls


def _state():
    return {"task": _task(), "rng": np.random.default_rng(1), "acc": [], "rej": {}, "tries": 0, "done": False,
            "skip": {}, "seed_buf": [7]}


def test_draw_skips_low_scoring_layout_without_plan_check(monkeypatch):
    F, Y = _data()
    g = FP.gate([{"x": f["x"], "x2": f["x2"]} for f in F], Y, {"feas_eps": 0.0})
    calls = _patch(monkeypatch, -1.9, False)
    seed = next(s for s in range(1000) if not FP.explore(s, 0.15))
    d = S5._draw(_W(feas_prior=True), _task(), seed, None, None, feas=g)
    assert d.get("feas_skip") and not calls
    assert d["L"].checks["plan"]["detail"]["kind"] == "feas_skip"
    st = _state()
    S5._fold(_W(feas_prior=True), st, d)
    assert st["rej"] == {"feas_skip": 1} and st["tries"] == 1 and not st.get("feas")   # no label from a skip


def test_plan_checked_draw_is_labelled_for_the_next_gate(monkeypatch):
    calls = _patch(monkeypatch, 1.0, True)
    d = S5._draw(_W(feas_prior=True), _task(), 3, None, None, feas=None)
    assert calls == [1] and d["feat"]["x"] == 1.0
    st = _state()
    S5._fold(_W(feas_prior=True), st, d)
    assert len(st["acc"]) == 1 and st["feas"] == [({"x": 1.0, "x2": 0.0}, 1)]
    assert st["feas_new"][0]["ok"] is True
    d = S5._draw(_W(), _task(), 3, None, None)                    # feas_prior off: no features, no label
    assert "feat" not in d


def test_feas_of_refits_only_after_new_labels():
    w = _W(feas_prior=True, feas_min_n=20, feas_min_pos=3, feas_refit=10)
    F, Y = _data(n=200, n_pos=8)
    st = {"feas": list(zip(F[:100], Y[:100]))}
    g1 = S5._feas_of(w, st)
    assert g1 is not None and S5._feas_of(w, st) is g1
    st["feas"] += list(zip(F[100:105], Y[100:105]))
    assert S5._feas_of(w, st) is g1                               # < feas_refit new labels: same gate
    st["feas"] += list(zip(F[105:120], Y[105:120]))
    assert S5._feas_of(w, st) is not g1
    assert S5._feas_of(_W(), st) is None                          # feas_prior off
