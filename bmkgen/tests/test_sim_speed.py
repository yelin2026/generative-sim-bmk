"""simulation speed-ups without Isaac: judge_replay static detection and judge fast-forward; sim_launch imports.
Verdict equality with full runs is checked on recorded episodes (judge_replay.replay_run), not here."""
import os
import sys
from pathlib import Path

import pytest

from bmkgen import judge_replay as JR
from bmkgen import sitecfg

BMK_REPO = os.environ.get("BMKGEN_BMK_ROOT") or sitecfg.path("bmk_repo")   # site paths.bmk_repo


def frame(t, step, obj=(0.0, 0.0, 0.8), base=(0.0, 0.0, 0.0), closed=False):
    return {"t": t, "step": step,
            "objects": {"Cola": {"pos": list(obj), "quat": [1, 0, 0, 0],
                                 "aabb": [[obj[0] - 0.03, obj[1] - 0.03, obj[2] - 0.06], [obj[0] + 0.03, obj[1] + 0.03, obj[2] + 0.06]]}},
            "grippers": {"right": {"closed": closed, "contacts": [], "grasp_type": None, "pos": [0.5, 0.0, 1.0]}},
            "robot": {"base": list(base)}}


def test_is_static():
    fr = [frame(0.05 * i, i) for i in range(30)]
    assert JR.is_static(fr)
    assert not JR.is_static(fr[:10])                                   # window not full yet
    moved = fr[:-1] + [frame(fr[-1]["t"], 29, obj=(0.01, 0, 0.8))]
    assert not JR.is_static(moved)                                     # 1 cm in the last second
    turned = fr[:-1] + [frame(fr[-1]["t"], 29, base=(0, 0, 2.0))]
    assert not JR.is_static(turned)                                    # base yaw 2 deg
    grip = fr[:-1] + [frame(fr[-1]["t"], 29, closed=True)]
    assert not JR.is_static(grip)
    old_motion = [frame(0.05 * i, i, obj=(0.1, 0, 0.8)) for i in range(5)] + [frame(0.05 * i, i) for i in range(5, 40)]
    assert JR.is_static(old_motion)                                    # only the last second counts


def test_steps_per_s():
    fr = [frame(0.05 * i, 3 * i) for i in range(200)]                  # 3 steps per 0.05 s = 60 / s
    assert JR.steps_per_s(fr) == pytest.approx(60.0)
    assert JR.steps_per_s(fr[:1]) == 30.0


class FakeJudge:
    """times out once the control-step clock passes t_max (what AtomJudge / CompositeJudge do on a static scene)"""

    def __init__(self, t_max=10.0, hz=30.0):
        self.t_max, self.hz, self.done, self.n, self.spec = t_max, hz, False, 0, {"judge_hz": 20}

    def step(self, s):
        self.n += 1
        if s.step / self.hz > self.t_max:
            self.done = True
        return self.done


@pytest.fixture
def bmk():
    if not Path(BMK_REPO, "bmk", "state.py").exists():
        pytest.skip("maxinsights_sim_self (bmk) not available")
    JR.bmk_path(BMK_REPO)


def test_static_extend_reaches_judge_end(bmk):
    j = FakeJudge(t_max=10.0)
    n = JR.static_extend(j, frame(5.0, 150), rate=30.0)
    assert j.done and j.n == n
    assert n == pytest.approx((10.0 - 5.0) * 20, abs=2)                # sim time at 20 Hz until step 300


def test_static_extend_uses_given_step(bmk):
    j = FakeJudge(t_max=1.0)
    calls = []
    orig = j.step
    j.step = lambda s: (_ for _ in ()).throw(AssertionError("wrapped step must not be called"))
    JR.static_extend(j, frame(0.0, 0), rate=30.0, step=lambda s: calls.append(1) or orig(s))
    assert j.done and calls


def test_sim_launch_imports_without_isaac():
    """the launcher module itself must import on the host (patches are applied only inside genie)"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import importlib
    m = importlib.import_module("bmkgen.sim_launch")
    assert callable(m.main) and callable(m.bmkgen_patches)
