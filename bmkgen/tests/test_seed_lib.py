"""layout.ik_seed_lib: seeding each grasp candidate's IK with the nearest configurations of the arm's FK library
(reach_check.lib_seeds) instead of 240 uniform random seeds - same verdict on a plannable and an unplannable plan,
an order of magnitude fewer IK rows, and the optional workspace gate only ever drops candidates."""
import numpy as np
import pytest

from bmkgen import reach_check
from bmkgen.tests.test_lazy_precheck import _plan
from bmkgen.tests.test_reach_check import INIT, card, needs_g2  # noqa: F401  (fixtures)


def _planner(card, **kw):
    return reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"], **kw)


@needs_g2
def test_seed_library_keeps_the_verdict_with_far_fewer_rows(card):
    plan = _plan([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    base = _planner(card)
    lib = _planner(card, seed_lib=96)
    r0 = reach_check.host_check(card, plan, base)
    r1 = reach_check.host_check(card, plan, lib)
    assert r0["ok"] == r1["ok"], (r0.get("error"), r1.get("error"))
    assert lib.seed_stats["rows"] < base.seed_stats["rows_random"] / 2
    assert lib.seed_stats["targets"] > 0


@needs_g2
def test_unreachable_grasp_still_fails(card):
    plan = _plan([[0.0, 0.0, 0.0]])
    plan["steps"][1]["xyz"] = [2.5, 0.0, 0.85]              # far outside the arm
    r = reach_check.host_check(card, plan, _planner(card, seed_lib=96))
    assert not r["ok"] and r["kind"] in ("ik", "approach", "posture")


@needs_g2
def test_lib_seeds_shapes_and_gate(card):
    pl = _planner(card, seed_lib=8)
    T = pl.T
    rng = np.random.default_rng(0)
    lo, hi = T.lo[T.arm_idx], T.hi[T.arm_idx]
    F = T.fk(T.full(rng.uniform(lo + 0.3, hi - 0.3, (5, 7))))   # 5 poses the arm certainly holds
    G, R = F[:, :3, 3], F[:, :3, :3]
    Q0, tid, reach, d0 = pl.lib_seeds("right", G, R, 8)
    assert Q0.shape == (40, T.ch.n) and tid.shape == (40,) and reach.all()
    assert np.array_equal(tid, np.repeat(np.arange(5), 8))
    pl.seed_gate = 1e-9                                          # gate everything out
    Q0, tid, reach, _ = pl.lib_seeds("right", G, R, 8)
    assert not reach.any() and len(Q0) == 0
    pl.seed_gate = 0.0                                           # 0 = off
    _, _, reach, _ = pl.lib_seeds("right", G, R, 8)
    assert reach.all()
