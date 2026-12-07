"""s5 speed-ups (2026-12-06): verify reserve, early give-up of infeasible tasks, no plan check for a draw that
duplicates an accepted layout, the IRM bearing limit applied before the ranking"""
import math

import numpy as np

from bmkgen import irm, rules
from bmkgen.schema import Layout, Placement, TaskSpec
from bmkgen.stages import s5_layout as S5


class _W:
    def __init__(self, **cfg):
        self.cfg = {"plan_check": True, **cfg}

    def irm_map(self):
        return None


def _task(tid="t0"):
    return TaskSpec(task_id=tid, template="put_in_container", name_zh="", instructions_zh=[], instructions_en=[],
                    bindings={}, skills=[], capabilities=[])


def _state():
    return {"task": _task(), "rng": np.random.default_rng(1), "acc": [], "rej": {}, "tries": 0, "done": False, "skip": {}}


def test_want_layouts_adds_the_verify_reserve_only_with_verify():
    assert S5.want_layouts(_W()) == rules.LAYOUTS_PER_TASK
    assert S5.want_layouts(_W(verify_expand=True)) == rules.LAYOUTS_PER_TASK + S5.VERIFY_RESERVE
    assert S5.want_layouts(_W(verify_expand=True, verify_reserve=0)) == rules.LAYOUTS_PER_TASK


def test_infeasible_task_gives_up_early(monkeypatch):
    monkeypatch.setattr(S5, "_draw", lambda w, t, seed, skip, keys=None: {"kind": "sample", "key": "sample: no spot"})
    w = _W(n_try=2000)
    st = {"t0": _state()}
    S5._fill_parallel(w, st, ["t0"], 1, log=lambda m: None)
    assert st["t0"]["tries"] == 1000 and st["t0"]["done"]
    assert st["t0"]["rej"].get("gave_up_no_layout_after_1000") == 1
    st = {"t0": _state()}
    S5._fill_parallel(_W(n_try=2000, give_up_any=0), st, ["t0"], 1, log=lambda m: None)
    assert st["t0"]["tries"] == 2000                     # layout.give_up_any: 0 = never


def _layout(x):
    L = Layout("t0", "", (x, 0.0), 0.0, [Placement("/World/Objects/o", "o", (x, 0, 0.8), 0.0)], stance_xy=(x, 0.0),
               params={"primary_xy": [x, 0.0]})
    return L


def test_duplicate_of_accepted_layout_skips_the_plan_check(monkeypatch):
    class _Sampler:
        def __init__(self, w, t, rng):
            pass

        def sample(self):
            return _layout(0.50)

    calls = []
    monkeypatch.setattr(S5, "Sampler", _Sampler)
    monkeypatch.setattr(S5, "check_layout", lambda w, t, L: {c: {"ok": True} for c in S5.CHECK_ORDER})
    monkeypatch.setattr(S5, "plan_check", lambda w, t, L: calls.append(1) or {"ok": True, "detail": {}})
    d = S5._draw(_W(), _task(), 7, None, [S5._sim_key(_layout(0.52))])
    assert d.get("dup") and not calls                    # 2 cm from an accepted layout: no plan check
    d = S5._draw(_W(), _task(), 7, None, [S5._sim_key(_layout(1.20))])
    assert not d.get("dup") and calls == [1]
    st = _state()
    st["acc"], st["seed_buf"] = [_layout(0.52)], [7]
    S5._fold(_W(), st, {"kind": "ok", "L": _layout(0.50), "dup": True})
    assert st["rej"] == {"duplicate": 1} and len(st["acc"]) == 1


def test_bearing_mask():
    S = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, math.pi / 2], [0.0, 0.0, math.radians(50)], [0.0, 0.0, math.radians(-60)]])
    assert irm.bearing_mask(S, (1.0, 0.0), 55.0).tolist() == [True, False, True, False]


def test_voxel_dedupe_keeps_one_actual_point_per_voxel():
    from bmkgen import primitives as PR
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 1, (2000, 3))
    pts = np.concatenate([base, base + 1e-4, base + 2e-4])        # three overlapping copies of one surface
    out = PR.voxel_dedupe(pts, 0.005)
    assert len(out) <= 1.25 * len(base)                            # copies 0.1-0.2 mm apart: ~11 % straddle a voxel face
    assert all(any(np.allclose(p, q) for q in pts[:5]) for p in out[:1])   # kept points are input points
    from scipy.spatial import cKDTree
    d_full, _ = cKDTree(pts).query(base + 0.01)
    d_ded, _ = cKDTree(out).query(base + 0.01)
    assert np.max(d_ded - d_full) <= 0.005 * np.sqrt(3) + 1e-9
