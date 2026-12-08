"""layout.plan_mode_prior: accepted layouts' final yaw profiles start the next draws' legs, attempts capped"""
from types import SimpleNamespace

from bmkgen import genie_task, reach_check
from bmkgen.stages import s5_layout as S5


def _acc(replans):
    return SimpleNamespace(checks={"plan": {"ok": True, "detail": {"replans": replans}}})


def test_mode_prior_counts_final_profile_per_site():
    acc = [_acc([{"sites": ["src"], "to": ["turn_first", False]}, {"sites": ["dst"], "to": ["turn_first", False]},
                 {"sites": ["dst"], "to": ["follow", False]}]),
           _acc([{"sites": ["dst"], "to": ["follow", False]}]),
           _acc([])]
    p = S5._mode_prior(acc)
    assert p["n"] == 3
    assert p["sites"]["dst"] == [["follow", False], ["blend", False]]
    assert p["sites"]["src"][0] in (["blend", False], ["turn_first", False])
    assert len(p["sites"]["src"]) == 2
    assert S5._mode_prior([]) is None
    assert not p["confident"]                       # dst: follow 2/3 < 0.75
    assert S5._mode_prior(acc, share=0.6)["confident"]
    assert not S5._mode_prior(acc[:2], min_acc=3, share=0.5)["confident"]


def test_not_confident_prior_reorders_without_cap(monkeypatch):
    L, task, calls = _setup(monkeypatch, {"src": "turn_last", "dst": "blend"})
    prior = {"n": 1, "sites": {"src": [["follow", False]]}, "confident": False}
    r = S5.plan_check(_W(plan_prior_attempts=2), task, L, prior)
    assert [c[0] for c in calls] == ["follow", "blend", "turn_first", "turn_last"] and r["ok"]


class _W:
    def __init__(self, **cfg):
        self.cfg = {"plan_check": True, **cfg}
        self.meta = self.rc = self.card = None

    def metas(self):
        return None

    def planner(self):
        return None


def _setup(monkeypatch, good):
    """legs src / dst; a drive leg passes only with the yaw mode good[site]"""
    legs = [{"to": 1, "length": 2.0, "path": [], "yaw_mode": "blend"},
            {"to": 2, "length": 3.0, "path": [], "yaw_mode": "blend"}]
    L = SimpleNamespace(checks={"nav": {"detail": {"legs": legs}}}, params={})
    monkeypatch.setattr(genie_task, "layout_nav", lambda t, L: {"site_keys": ["src", "dst"]})
    monkeypatch.setattr(reach_check, "build_plans", lambda *a: {"L": {}})
    calls = []

    def host_check(card, plan, planner):
        calls.append([g["yaw_mode"] for g in legs])
        for k, g in zip(["src", "dst"], legs):
            if g["yaw_mode"] != good[k]:
                return {"ok": False, "kind": "drive", "site": k, "error": "close"}
        return {"ok": True}
    monkeypatch.setattr(reach_check, "host_check", host_check)
    monkeypatch.setattr(S5, "_floor_drive_check", lambda w, L, plan: None)
    monkeypatch.setattr(S5, "_wide_path", lambda w, L, lg: False)
    task = SimpleNamespace(requires_mobile=False)
    return L, task, calls


def test_without_prior_replans_walk_the_default_order(monkeypatch):
    L, task, calls = _setup(monkeypatch, {"src": "turn_first", "dst": "follow"})
    r = S5.plan_check(_W(), task, L)
    assert r["ok"] and len(calls) == 4 and not r["detail"]["prior"]


def test_prior_starts_legs_on_accepted_profile(monkeypatch):
    L, task, calls = _setup(monkeypatch, {"src": "turn_first", "dst": "follow"})
    prior = {"n": 2, "sites": {"src": [["turn_first", False]], "dst": [["follow", False], ["blend", False]]}}
    r = S5.plan_check(_W(plan_mode_prior=True), task, L, prior)
    assert r["ok"] and calls == [["turn_first", "follow"]] and r["detail"]["prior"]
    # the started profiles are recorded so the next prior counts them
    assert S5._mode_prior([SimpleNamespace(checks={"plan": r})])["sites"]["dst"] == [["follow", False]]


def test_prior_caps_attempts_and_falls_back_to_default_order(monkeypatch):
    L, task, calls = _setup(monkeypatch, {"src": "turn_last", "dst": "blend"})
    prior = {"n": 3, "sites": {"src": [["follow", False]]}, "confident": True}
    r = S5.plan_check(_W(plan_prior_attempts=3), task, L, prior)
    # follow (prior) -> blend -> turn_first: 3 attempts, turn_last never reached
    assert [c[0] for c in calls] == ["follow", "blend", "turn_first"] and not r["ok"]


def test_prior_off_by_default():
    st = {"acc": [_acc([])]}
    assert S5._prior_of(_W(), st) is None
    assert S5._prior_of(_W(plan_mode_prior=True), st)["n"] == 1
