"""s5 speed-up (2026-11-28): the speculative parallel draw scheduler gives the same task states for any worker count,
the seed buffer keeps later passes on the serial seed stream, the SceneCloud disk cache returns the same cloud, the
remote state encoding round-trips exactly, and the approach / midline rules."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from bmkgen import primitives as PR
from bmkgen import rules
from bmkgen.schema import Layout, Placement, TaskSpec
from bmkgen.stages import s5_layout as S5


class _W:
    """World stand-in: the scheduler only needs cfg and irm_map"""
    cfg = {"plan_check": True}

    def irm_map(self):
        return None


def _fake_draw(w, t, seed, skip, acc_keys=None):
    """deterministic in (task, seed): every outcome kind the fold distinguishes"""
    r = np.random.default_rng(seed)
    u = r.random()
    if u < 0.25:
        return {"kind": "sample", "key": "sample: no spot"}
    if u < 0.45:
        return {"kind": "bad", "bad": ["nav", "robust"] if r.random() < 0.5 else ["reach"]}
    if str(seed) in (skip or {}):
        return {"kind": "skip"}
    xy = [round(r.uniform(0, 1.2), 3), 0.0]
    L = Layout(t.task_id, "", (xy[0], 0.0), 0.0, [Placement("/World/Objects/o", "o", (xy[0], 0, 0.8), 0.0)],
               stance_xy=(xy[0], 0.0), params={"primary_xy": xy})
    L.seed = seed
    ok = r.random() < 0.6
    L.checks = {"plan": {"ok": ok, "detail": {"kind": "" if ok else "carry", "replans": [1] if r.random() < 0.2 else []}}}
    return {"kind": "ok", "L": L}


def _task(tid, template):
    return TaskSpec(task_id=tid, template=template, name_zh="", instructions_zh=[], instructions_en=[], bindings={},
                    skills=[], capabilities=[])


def _states(n=7):
    out = {}
    for i in range(n):
        t = _task(f"t{i}", "put_in_container" if i % 2 else "open_articulated")
        out[t.task_id] = {"task": t, "rng": np.random.default_rng(1000 + i), "acc": [], "rej": {}, "tries": 0,
                          "done": False, "skip": {}}
    return out


def _summary(states):
    return {tid: ([L.seed for L in st["acc"]], st["tries"], dict(sorted(st["rej"].items())), st["done"])
            for tid, st in states.items()}


def test_parallel_fill_same_for_any_worker_count(monkeypatch):
    monkeypatch.setattr(S5, "_draw", _fake_draw)
    res = []
    for workers in (1, 2, 5):
        st = _states()
        S5._fill_parallel(_W(), st, list(st), workers, log=lambda m: None)
        res.append(_summary(st))
    assert res[0] == res[1] == res[2]
    assert any(v[0] for v in res[0].values())


def test_seed_buffer_continues_serial_stream(monkeypatch):
    """a refill pass after removing a layout (verify_expand) draws the seeds a serial run would draw next"""
    monkeypatch.setattr(S5, "_draw", _fake_draw)
    out = []
    for workers in (1, 4):
        st = _states(3)
        S5._fill_parallel(_W(), st, list(st), workers, log=lambda m: None)
        for s in st.values():                      # verify rejects the first accepted layout of every task
            if s["acc"]:
                s["acc"].pop(0)
        S5._fill_parallel(_W(), st, list(st), workers, log=lambda m: None)
        out.append(_summary(st))
    assert out[0] == out[1]


def test_settled_marks_give_up():
    w = SimpleNamespace(cfg={"give_up_after": 3, "n_try_irm": 30}, irm_map=lambda: object())
    st = {"task": _task("a", "pick_place"), "acc": [], "rej": {}, "tries": 3, "done": False}
    assert S5._settled(w, st) and st["done"] and st["rej"] == {"gave_up_after_3": 1}


def test_remote_state_roundtrip_exact():
    from bmkgen import s5_remote
    st = _states(1)
    L = Layout("t0", "L0", (0.1, 0.2), 0.0, [Placement("/World/Objects/o", "o", (np.float64(1.0000001234567), 2, 3), 0.5)],
               params={"z": np.float64(0.6694700856868827), "a": np.arange(3.0), "n": np.int64(7)})
    st["t0"]["acc"] = [L]
    st["t0"]["seed_buf"] = [5, 6]
    st["t0"]["rng"].integers(1 << 30)
    enc = s5_remote.encode_states(st, ["t0"])
    import json
    back = s5_remote.decode_state(json.loads(json.dumps(enc))["t0"])
    assert back["acc"][0].params["z"] == 0.6694700856868827 and back["seed_buf"] == [5, 6]
    assert json.dumps(back["acc"][0].to_dict(), sort_keys=True) == json.dumps(L.to_dict(), sort_keys=True)
    assert back["rng"].integers(1 << 30) == st["t0"]["rng"].integers(1 << 30)
    assert s5_remote._remap("/a/b/c /a/bb", [["/a/b", "/x"], ["/a/b/c", "/y"]]) == "/y /a/bb"
    assert s5_remote._remap('{"p": "/a/b"}', [["/a/b", "/x"]]) == '{"p": "/x"}'


def test_scene_cloud_cache(tmp_path):
    pytest.importorskip("pxr")
    usd = tmp_path / "s.usda"
    usd.write_text('''#usda 1.0
(
    upAxis = "Z"
)
def Mesh "table" (prepend apiSchemas = ["PhysicsCollisionAPI"])
{
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    point3f[] points = [(0, 0, 0.7), (1, 0, 0.7), (1, 1, 0.7), (0, 1, 0.7)]
}
''')
    cache = tmp_path / "cache"
    a = PR.SceneCloud.cached(str(usd), str(cache))
    files = sorted(p.name for p in cache.glob("scene_*.pkl"))
    assert len(files) == 1
    b = PR.SceneCloud.cached(str(usd), str(cache))
    P = np.random.default_rng(0).uniform([-0.5, -0.5, 0.2], [1.5, 1.5, 1.2], (200, 3))
    assert np.array_equal(a.pts, b.pts) and np.array_equal(a.dist(P), b.dist(P)) and np.array_equal(a.dist_lb(P), b.dist_lb(P))
    assert a.key == b.key
    usd.write_text(usd.read_text().replace("0.7)", "0.8)"))
    assert PR.scene_key(str(usd), memo={}) != a.key


def _cloud(pts):
    from scipy.spatial import cKDTree
    sc = PR.SceneCloud.__new__(PR.SceneCloud)
    sc.pts = np.asarray(pts, float)
    sc.tree = cKDTree(sc.pts)
    sc.n_tri = 0
    return sc


def test_approach_clearance():
    """a table top at base_link z 0.70 (world 0.74): a wrist..gripper axis ending 1 cm above it is too close"""
    xs = np.arange(0.3, 1.0, 0.02)
    sc = _cloud([[x, y, 0.70 + PR.BASE_Z_M] for x in xs for y in np.arange(-0.5, 0.5, 0.02)])
    hi = np.array([[0.1, -0.2, 1.2], [0.2, -0.25, 1.0], [0.5, -0.1, 1.0], [0.55, -0.1, 0.95], [0.6, -0.1, 0.9]])
    low = hi.copy()
    low[2:, 2] = [0.80, 0.75, 0.71]
    assert PR.approach_clearance([hi], [0, 0, 0], scene=sc) > rules.APPROACH_AXIS_SCENE_CLEAR_M
    assert PR.approach_clearance([hi, low], [0, 0, 0], scene=sc) < rules.APPROACH_AXIS_SCENE_CLEAR_M


def test_irm_midline_penalty():
    from bmkgen import irm as I
    M = I.IRM.__new__(I.IRM)
    M.side = "right"
    assert not M.midline_penalty(I.Target(xyz=[1.0, 0.0, 0.8], kind="grasp"), np.array([[0.4, -0.3, 0.0]])).any() or rules.IRM_MIDLINE_W
    M.midline_w = 0.35
    tg = I.Target(xyz=[1.0, 0.0, 0.8], kind="grasp", frames=[((0, 0, -1), (1, 0, 0))])
    S = np.array([[0.4, 0.5, 0.0],            # target at base y -0.5: own side
                  [0.4, 0.0, 0.0],            # y 0: midline
                  [0.4, -0.3, 0.0]])          # y +0.3: across
    p = M.midline_penalty(tg, S)
    assert p[0] == 0.0 and math.isclose(p[1], 0.35 * min(1.0, 0.30 / rules.IRM_MIDLINE_RAMP_M)) and p[2] == 0.35
    M.side = "left"
    assert M.midline_penalty(tg, S)[2] == 0.0
    assert not M.midline_penalty(I.Target(xyz=[1, 0, 0.8], kind="place", classes_base=[0]), S).any()


def test_expand_plan_timeout(monkeypatch):
    """a genie expand that runs past PLAN_TIMEOUT_S counts as not plannable instead of holding the whole recheck"""
    import time
    from bmkgen import reach_check
    monkeypatch.setattr(reach_check, "PLAN_TIMEOUT_S", 1)
    monkeypatch.setattr(PR, "expand", lambda plan, log=None: time.sleep(5) or [])
    t0 = time.time()
    key, r = reach_check._expand_one(("k", {"steps": []}))
    assert key == "k" and not r["ok"] and "timeout" in r["error"] and time.time() - t0 < 3
    monkeypatch.setattr(PR, "expand", lambda plan, log=None: [1, 2])
    assert reach_check._expand_one(("k", {"steps": []}))[1]["ok"]
