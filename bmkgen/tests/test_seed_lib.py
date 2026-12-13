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


@needs_g2
def test_branch_rows_are_k_per_candidate_whatever_the_caller_asks(card):
    """the branch rows of a candidate are the library's k, not the n_seeds the caller passes (cart / bimanual ask for
    their own seed count): every companion array of a row has to be built from the returned cid, never by repeating
    each candidate n_seeds times - that mismatch crashed the bimanual block"""
    from scipy.spatial.transform import Rotation
    pl = _planner(card, seed_lib=6)
    T = pl.T
    rng = np.random.default_rng(1)
    lo, hi = T.lo[T.arm_idx], T.hi[T.arm_idx]
    F = T.fk(T.full(rng.uniform(lo + 0.3, hi - 0.3, (4, 7))))
    cands = [(F[i, :3, 3], Rotation.from_matrix(F[i, :3, :3]), F[i, :3, 3] - [0.05, 0, 0]) for i in range(4)]
    for n_seeds in (120, 240):
        Qg, Qpre, alive, cid, G, R = pl.branches(T, cands, T.full(np.zeros((1, 7)))[0], n_seeds)
        assert len(cid) == 4 * 6 == len(G) == len(R) == len(Qg) == len(alive)
        assert np.array_equal(cid, np.repeat(np.arange(4), 6))
    pl.seed_rand = 5                                             # layout.ik_seed_rand: library seeds + random ones
    _, _, _, cid, G, _ = pl.branches(T, cands, T.full(np.zeros((1, 7)))[0], 120)
    assert len(cid) == 4 * (6 + 5) == len(G)


def test_ik_seed_lib_default_is_the_g2_only(monkeypatch):
    """unset: the library seeds are on for a G2 card and off for every other robot, where they only cost time"""
    from types import SimpleNamespace

    from bmkgen.stages import s5_layout as S5
    monkeypatch.delenv("BMKGEN_IK_SEED_LIB", raising=False)
    g2 = SimpleNamespace(cfg=dict(S5.PLAN_DEFAULTS), card=SimpleNamespace(root_prim="/genie"))
    other = SimpleNamespace(cfg=dict(S5.PLAN_DEFAULTS), card=SimpleNamespace(root_prim="/World/G1"))
    assert S5.World.ik_seed_lib(g2) == S5.IK_SEED_LIB_G2 == 96
    assert S5.World.ik_seed_lib(other) == 0
    other.cfg["ik_seed_lib"] = 64                      # a project turns it on for its own robot
    assert S5.World.ik_seed_lib(other) == 64
    g2.cfg["ik_seed_lib"] = 0                          # ... or off for a G2
    assert S5.World.ik_seed_lib(g2) == 0
    monkeypatch.setenv("BMKGEN_IK_SEED_LIB", "32")     # env wins over both
    assert S5.World.ik_seed_lib(g2) == 32 and S5.World.ik_seed_lib(other) == 32
