"""s5 speed-ups and incremental repair: the branch-and-bound sweep returns exactly what the full distance query
returns, the lazy strict carry pass decides like the batched one, s5 keeps the layouts a repair round did not reject,
and the per-layout reuse keys of s6..s8."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bmkgen import primitives as PR
from bmkgen import sitecfg


def _cloud(pts):
    from scipy.spatial import cKDTree
    sc = PR.SceneCloud.__new__(PR.SceneCloud)
    sc.pts = np.asarray(pts, float)
    sc.tree = cKDTree(sc.pts)
    sc.n_tri = 0
    return sc


@pytest.fixture(scope="module")
def wall():
    """a wall at x = 1.0 (y -2..2, z 0..1.5) and a table top at z 0.75 in front of it, 2 cm samples"""
    ys, zs = np.arange(-2, 2, 0.02), np.arange(0.05, 1.5, 0.02)
    w = np.array([[1.0, y, z] for y in ys for z in zs])
    xs = np.arange(0.4, 0.95, 0.02)
    t = np.array([[x, y, 0.75] for x in xs for y in np.arange(-0.5, 0.5, 0.02)])
    return _cloud(np.concatenate([w, t]))


def test_sweep_bb_is_exact(wall, monkeypatch):
    rng = np.random.default_rng(0)
    for trial in range(30):
        pts = rng.uniform([-0.4, -0.4, 0.0], [0.7, 0.4, 1.3], (rng.integers(20, 300), 3))
        rad = rng.choice([0.0, 0.055], len(pts))
        poses = [[rng.uniform(-0.6, 0.3), rng.uniform(-0.5, 0.5), rng.uniform(-180, 180)] for _ in range(rng.integers(1, 40))]
        cap = rng.choice([0.04, 0.09, 0.3])
        monkeypatch.setattr(PR, "SWEEP_BB", False)
        a = PR.sweep_clearance(pts, rad, poses, scene=wall, cap=cap)
        monkeypatch.setattr(PR, "SWEEP_BB", True)
        b = PR.sweep_clearance(pts, rad, poses, scene=wall, cap=cap)
        assert a == b, (trial, a, b)


def test_base_to_world_many_matches(wall):
    P = np.random.default_rng(1).normal(size=(17, 3))
    poses = [[0.3, -1.2, 37.0], [1.0, 2.0, -170.0]]
    W = PR._base_to_world_many(poses, P)
    for k, p in enumerate(poses):
        assert np.array_equal(W[k], PR._base_to_world(p, P))


G2_URDF = Path(sitecfg.path("genie_sim")) / ("source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/"
                                             "G2_crsB_90D/G2_crsB_90D.urdf")   # site paths.genie_sim
needs_g2 = pytest.mark.skipif(not G2_URDF.exists(), reason="genie_sim G2 URDF not on this machine")


@needs_g2
def test_lazy_carry_decides_like_batched(wall):
    """K02 orange carried along a drive past the wall: lazy and batched strict passes agree (clear and not clear)"""
    from bmkgen import reach_check
    from bmkgen.tests.test_reach_check import INIT, _pick_place_plan
    from bmkgen import kin
    from bmkgen.schema import ArmChain, RobotCard
    from bmkgen.stages import s3_robot
    u = kin.URDF(G2_URDF)
    prof = s3_robot._g2_profile(None, u)
    c = RobotCard(robot_id="g2", usd="", urdf=str(G2_URDF))
    for a in prof["arms"]:
        c.arms.append(ArmChain(a["name"], a["base_link"], a["joints"], a["ee_link"], a["ee_offset"], a["tuck"]))
        c.reach[a["name"]] = {"ik": a["ik"]}
    card = RobotCard.from_dict(c.to_dict())
    for shift in (-2.6, -0.45):                      # far from the wall / hand next to it while driving
        sc = _cloud(wall.pts + [shift + 2.0, 0, 0])
        plan = _pick_place_plan((0.54, -0.10))
        plan["steps"][3]["path"] = [[0.0, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.0]]
        res = []
        for lazy in (False, True):
            hp = reach_check.HostPlanner(card, "right", INIT["body_state"], INIT["init_arm"], scene=sc, lazy_carry=lazy)
            r = reach_check.host_check(card, plan, hp)
            res.append((r["ok"], r.get("kind", "")))
        assert res[0] == res[1], (shift, res)


def test_s5_incremental_keeps_unrejected(tmp_path, monkeypatch):
    """a repair round (same input key) keeps L0 / L1 / L3, drops the rejected L2 once; the next round does not drop
    the replacement L2 again"""
    from bmkgen import repair
    from bmkgen.schema import Layout, Placement
    from bmkgen.stages import s5_layout as S5
    out = tmp_path / "s5_layout"
    for n in ("L0", "L1", "L2", "L3"):
        Layout("t1", n, (0, 0), 0, [Placement("/World/Objects/o", "orange", (1, 2, 3), 0)]).save(out / "t1" / f"{n}.json")
    (out / "summary.json").write_text(json.dumps({"input_key": "k", "tasks": {"t1": {"tries": 9, "rejected": {"plan": 4}}}}))
    (out / "kept_tasks.json").write_text(json.dumps({"kept": ["t1"]}))
    rej = {"t1": {"L2": {"stage": "s8_oracle", "kind": "plan_error", "round": 1}}}
    monkeypatch.setattr(repair, "rejected_layouts", lambda ctx: rej)
    ctx = SimpleNamespace(art=tmp_path)
    assert S5._previous(ctx, out, "other") is None                       # inputs changed: full resample
    prev = S5._previous(ctx, out, "k")
    assert [L.name for L in prev["tasks"]["t1"]["layouts"]] == ["L0", "L1", "L3"] and prev["n_rejected"] == 1
    assert not (out / "t1" / "L2.json").exists() and prev["tasks"]["t1"]["tries"] == 9
    Layout("t1", "L2", (5, 5), 0, []).save(out / "t1" / "L2.json")        # the replacement
    (out / "summary.json").write_text(json.dumps({"input_key": "k", "applied_rejections": prev["applied"],
                                                  "tasks": {"t1": {"tries": 12}}}))
    prev2 = S5._previous(ctx, out, "k")
    assert [L.name for L in prev2["tasks"]["t1"]["layouts"]] == ["L0", "L1", "L2", "L3"] and prev2["n_rejected"] == 0


def test_reuse_helpers(tmp_path):
    from bmkgen.pipeline import content_hash
    from bmkgen.stages.s8_oracle import reusable
    assert content_hash("a", {"x": 1}) == content_hash("a", {"x": 1}) != content_hash("a", {"x": 2})
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"ok": True, "reuse_key": "abc"}))
    assert reusable(f, "abc")["ok"] and reusable(f, "abd") is None and reusable(tmp_path / "no.json", "abc") is None


def test_s4_irm_prefilter_rules(monkeypatch):
    """IRMProbe.check: grasp on src, place on dst, one stance for both when not mobile; templates without an object
    stay; counts per template"""
    from bmkgen.stages import s4_tasks as S4
    surf = [SimpleNamespace(name=n) for n in ("a", "b", "c")]
    scene = SimpleNamespace(surfaces=surf)
    pr = S4.IRMProbe.__new__(S4.IRMProbe)
    pr.site = lambda s, o, kind: not (s.name == "c" and kind == "grasp") and not (s.name == "b" and kind == "place" and o == "x")
    pr.both = lambda s, d, o: s.name != "a"
    pp = lambda src, dst, obj="o", mobile=True: {"template": "pick_place", "mobile": mobile, "bindings": {"obj": obj, "src": src, "dst": dst}}
    assert pr.check(pp("a", "b"), scene) == ""
    assert "grasp" in pr.check(pp("c", "b"), scene)
    assert "place" in pr.check(pp("a", "b", "x"), scene)
    assert "single" in pr.check(pp("a", "b", mobile=False), scene)
    assert pr.check({"template": "open_articulated", "mobile": False, "bindings": {"art": "mw"}}, scene) == ""
    monkeypatch.setattr(S4, "IRMProbe", lambda ctx: SimpleNamespace(ok=lambda: True, check=lambda c, sc: "" if c["mobile"] else "no"))
    cands = [pp("a", "b"), pp("a", "b", mobile=False), {"template": "open_articulated", "mobile": False, "bindings": {}}]
    ctx = SimpleNamespace(log=lambda m: None)
    assert S4.irm_prefilter(ctx, cands, scene) == {"pick_place": 1, "open_articulated": 1}
    assert cands[1]["irm"] == "no" and "irm" not in cands[0]
