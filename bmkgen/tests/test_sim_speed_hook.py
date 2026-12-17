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
    if "def _path(" in open(path).read():
        return                  # this hook caches the paths itself: nothing is replaced (sim_speed leaves it alone)
    assert SS._src_sha_file(path, "ContactCollector", "_on_report") == SS.ON_REPORT_SHA, \
        "geniesim_hook.ContactCollector._on_report changed: update sim_speed._on_report_factory and ON_REPORT_SHA"


def test_settle_replica_matches_genie():
    root = os.environ.get("BMKGEN_GENIE_SIM") or sitecfg.path("genie_sim")
    path = os.path.join(root, "source/geniesim_benchmark/src/geniesim_benchmark/benchmark/envs/pi_env.py")
    if not os.path.exists(path):
        pytest.skip("genie_sim source not found")
    assert SS._src_sha_file(path, "PiEnv", "_wait_robot_settled") == SS.SETTLE_SHA, \
        "genie PiEnv._wait_robot_settled changed: update sim_speed._settle_factory and SETTLE_SHA"


def test_contact_report_replica_behaves_like_hook(monkeypatch):
    """the cached replica and the hook's own _on_report give the same pairs / normals / peak on synthetic reports
    (FOUND with normals, PERSIST, LOST, a report without contact data); pxr stubbed"""
    import importlib
    import importlib.util
    import sys
    import types
    from types import SimpleNamespace as NS
    if not os.path.exists(os.path.join(BMK_MIRROR, "bmk", "adapters", "geniesim_hook.py")):
        pytest.skip("bmk mirror not found")
    pxr = types.ModuleType("pxr")
    pxr.PhysicsSchemaTools = NS(intToSdfPath=lambda i: f"/World/a{i}")
    monkeypatch.setitem(sys.modules, "pxr", pxr)
    for m in ("jsonschema",):        # imported at the hook module top, not used by _on_report
        if importlib.util.find_spec(m) is None:
            monkeypatch.setitem(sys.modules, m, types.ModuleType(m))
    monkeypatch.syspath_prepend(BMK_MIRROR)
    try:
        gh = importlib.import_module("bmk.adapters.geniesim_hook")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"geniesim_hook not importable here: {e}")
    if hasattr(gh.ContactCollector, "_path"):
        pytest.skip("the hook caches the paths itself: no replica in use (test_contact_report_sums_colliders)")
    import threading
    class V(tuple):            # carb.Float3: .x / .y / .z and [i] (the hook evaluates getattr(v, "x", v[0]))
        def __new__(cls, x, y, z):
            return super().__new__(cls, (x, y, z))
        x, y, z = (property(lambda s, i=i: s[i]) for i in range(3))
    data = [NS(impulse=V(1.0, 0.0, 0.0), normal=V(0.0, 0.0, 2.0)), NS(impulse=V(0.0, 3.0, 0.0), normal=V(1.0, 0.0, 0.0)),
            NS(impulse=V(0.5, 0.5, 0.5), normal=None)]
    reports = [
        [NS(actor0=2, actor1=1, type=0, contact_data_offset=0, num_contact_data=2),
         NS(actor0=3, actor1=4, type=0, contact_data_offset=2, num_contact_data=1)],
        [NS(actor0=1, actor1=2, type=2, contact_data_offset=1, num_contact_data=1),
         NS(actor0=3, actor1=4, type=2, contact_data_offset=0, num_contact_data=0)],
        [NS(actor0=3, actor1=4, type=1, contact_data_offset=0, num_contact_data=0)],
    ]
    fake = lambda: NS(lock=threading.Lock(), pairs={}, normals={}, peak={})  # noqa: E731
    a, b = fake(), fake()
    rep = SS._on_report_factory(verify=False)
    for r in reports:
        gh.ContactCollector._on_report(a, r, data)
        rep(b, r, data)
        assert (a.pairs, a.normals, a.peak) == (b.pairs, b.normals, b.peak)
    assert a.normals and a.peak


def test_contact_report_sums_colliders(monkeypatch):
    """evaluate_sim_bmk since 12-17: a pair of bodies touching with several colliders is the sum of them, and stays in contact
    until the last one is lost"""
    import sys
    import types
    from types import SimpleNamespace as NS
    pxr = types.ModuleType("pxr")
    pxr.PhysicsSchemaTools = NS(intToSdfPath=lambda i: f"/World/a{i}")
    monkeypatch.setitem(sys.modules, "pxr", pxr)
    gh = pytest.importorskip("bmk.adapters.geniesim_hook")
    if not hasattr(gh.ContactCollector, "_path"):
        pytest.skip("older hook")
    V = lambda x, y, z: NS(x=x, y=y, z=z)  # noqa: E731
    data = [NS(impulse=V(1.0, 0.0, 0.0), normal=V(0.0, 0.0, 2.0)), NS(impulse=V(0.0, 3.0, 0.0), normal=V(1.0, 0.0, 0.0))]
    h = lambda t, col, off, n: NS(actor0=2, actor1=1, type=t, collider0=col, collider1=9, contact_data_offset=off, num_contact_data=n)  # noqa: E731
    c, key = gh.ContactCollector(), ("/World/a1", "/World/a2")
    c._on_report([h(0, 5, 0, 1), h(0, 6, 1, 1)], data)
    assert c.pairs == {key: 4.0} and c.normals == {key: (-1.0, 0.0, -1.0)}
    c._on_report([h(1, 5, 0, 0)], data)
    assert c.pairs == {key: 3.0} and c.normals == {key: (-1.0, 0.0, 0.0)}
    c._on_report([h(1, 6, 0, 0)], data)
    assert c.pairs == {} and c.normals == {}
