"""bmkgen/sim_speed.py without Isaac: the transform-gated cache of the fast judge hook, and the replicated contact
report function still matching the bmk hook it replaces. Frame equality in real episodes: BMKGEN_FAST_HOOK=verify +
tools/profile/check_fast_hook.py (docs/USAGE.md 1.2)."""
import os

import pytest

from bmkgen import sim_speed as SS
from bmkgen import sitecfg

BMK_MIRROR = os.environ.get("BMKGEN_BMK_ROOT") or sitecfg.path("bmk_mirror")   # site paths.bmk_mirror


class X:
    """stand-in for UsdGeom.Xformable: GetLocalTransformation() returns the current value"""
    def __init__(self, v):
        self.v = v

    def GetLocalTransformation(self):
        return self.v


def test_gate_recomputes_only_on_transform_change():
    SS.C.reset()
    body = X((1.0, 2.0))
    SS.C.bodies["/World/Objects/Cola"] = [X("root"), body]
    calls = []

    def compute():
        calls.append(1)
        return [0.0, float(len(calls))]

    a = SS._gated(SS.C.aabb, "k", "/World/Objects/Cola", compute, False, "aabb")
    b = SS._gated(SS.C.aabb, "k", "/World/Objects/Cola", compute, False, "aabb")
    assert a == b == [0.0, 1.0] and len(calls) == 1          # unchanged transforms: cached value
    b.append(9)                                                # callers get copies
    assert SS._gated(SS.C.aabb, "k", "/World/Objects/Cola", compute, False, "aabb") == [0.0, 1.0]
    body.v = (1.0, 2.5)                                        # the body moved: recomputed
    assert SS._gated(SS.C.aabb, "k", "/World/Objects/Cola", compute, False, "aabb") == [0.0, 2.0]
    assert SS.C.stats["aabb"] == [2, 0] and SS.C.stats["aabb_miss"] == 2


def test_gate_verify_counts_mismatches_and_returns_original():
    SS.C.reset()
    SS.C.bodies["/r"] = [X(0)]
    vals = iter([[1.0], [1.0], [2.0]])
    f = lambda: next(vals)
    SS._gated(SS.C.pose, "p", "/r", f, True, "pose")
    assert SS._gated(SS.C.pose, "p", "/r", f, True, "pose") == [1.0]
    assert SS._gated(SS.C.pose, "p", "/r", f, True, "pose") == [2.0]   # original value returned, mismatch counted
    assert SS.C.stats["pose"] == [2, 1]


def test_settle_keys():
    assert SS.SETTLE_STALL_EPS > 0
    assert set(SS.SETTLE_KEYS.values()) == {"infer_settle_timeout", "infer_settle_eps", "infer_settle_stable_time"}


def test_contact_report_replica_matches_hook():
    path = os.path.join(BMK_MIRROR, "bmk", "adapters", "geniesim_hook.py")
    if not os.path.exists(path):
        pytest.skip("bmk mirror not found")
    assert SS._src_sha_file(path, "ContactCollector", "_on_report") == SS.ON_REPORT_SHA, \
        "geniesim_hook.ContactCollector._on_report changed: update sim_speed._on_report_factory and ON_REPORT_SHA"


def test_settle_replica_matches_genie():
    root = os.environ.get("BMKGEN_GENIE_SIM") or sitecfg.path("genie_sim")
    path = os.path.join(root, "source/geniesim_benchmark/src/geniesim_benchmark/benchmark/envs/pi_env.py")
    if not os.path.exists(path):
        pytest.skip("genie_sim source not found")
    assert SS._src_sha_file(path, "PiEnv", "_wait_robot_settled") == SS.SETTLE_SHA, \
        "genie PiEnv._wait_robot_settled changed: update sim_speed._settle_factory and SETTLE_SHA"
