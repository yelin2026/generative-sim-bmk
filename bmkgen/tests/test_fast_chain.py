"""primitives._fast_chain_class: bit for bit the transforms of genie's WaistChain (scipy) on random joint values,
including the leading-joint cache across calls that change only the tail."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R


class _Slow:
    """genie's WaistChain.transform, verbatim (geniesim_benchmark/utils/waist_kinematics.py)"""

    def __init__(self, joints):
        self._joints = joints

    @property
    def actuated_joint_names(self):
        return [j["name"] for j in self._joints if j["type"] != "fixed"]

    def transform(self, joint_positions):
        mat = np.eye(4)
        for joint in self._joints:
            mat = mat @ joint["origin"]
            kind = joint["type"]
            if kind == "fixed":
                continue
            value = float(joint_positions.get(joint["name"], 0.0))
            step = np.eye(4)
            if kind == "prismatic":
                step[:3, 3] = joint["axis"] * value
            else:
                step[:3, :3] = R.from_rotvec(joint["axis"] * value).as_matrix()
            mat = mat @ step
        return mat


def _chain(rng, n=12):
    js = []
    for i in range(n):
        o = np.eye(4)
        o[:3, :3] = R.from_euler("xyz", rng.uniform(-3, 3, 3)).as_matrix()
        o[:3, 3] = rng.uniform(-0.3, 0.3, 3)
        a = rng.normal(size=3)
        js.append({"name": f"j{i}", "type": ("fixed", "revolute", "prismatic", "continuous")[i % 4], "origin": o,
                   "axis": a / np.linalg.norm(a)})
    return js


def test_fast_chain_matches_genie():
    from bmkgen.primitives import _fast_chain_class, _rotvec_exact
    assert _rotvec_exact()                  # else the planner keeps genie's class (still correct, just slower)
    rng = np.random.default_rng(0)
    js = _chain(rng)
    slow, fast = _Slow(js), _fast_chain_class(_Slow)(js)
    names = slow.actuated_joint_names
    q = {n: v for n, v in zip(names, rng.uniform(-3, 3, len(names)))}
    worst = 0.0
    for k in range(400):
        if k % 3:                                   # change only the tail: exercises the leading-joint cache
            q[names[-1 - k % 3]] = float(rng.uniform(-3, 3))
        else:
            q = {n: float(v) for n, v in zip(names, rng.uniform(-3, 3, len(names)))}
        a, b = slow.transform(q), fast.transform(q)
        worst = max(worst, float(np.abs(a - b).max()))
        b[0, 0] = 99.0                                  # the result is the caller's: the cache must not change
    assert worst == 0.0, worst
    assert np.array_equal(fast.transform({}), slow.transform({}))
