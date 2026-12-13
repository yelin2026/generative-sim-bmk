"""plan_check: the four 12-12 pour bugs, each as the plan the broken code really produced. Every one of them cost a
30-60 min acceptance round to find; none of them needs a simulator to decide."""
from __future__ import annotations

import pytest

from bmkgen import fluid, plan_check as P
from bmkgen.schema import AssetMeta

MUG = AssetMeta("cup", "x", "/assets/cup.usda", size_m=(0.14, 0.104, 0.10))
BOWL = AssetMeta("target", "x", "/assets/target.usda", size_m=(0.216, 0.216, 0.114))
ASSETS = {"cup": MUG, "target": BOWL}
# the bowl and the mug as fluid.cavity measured them in LIQ-2
CAV_BOWL = {"r_in": 0.0845, "r_ring": 0.09, "r_out": 0.1361, "floor": -0.0259, "mouth": 0.0661, "top": 0.0661,
            "c": [0.0, 0.0002], "lo": [-0.108, -0.108, -0.057], "hi": [0.108, 0.108, 0.0661]}
CAV_MUG = {"r_in": 0.035, "r_ring": 0.044, "r_out": 0.0676, "floor": -0.04, "mouth": 0.0455, "top": 0.0561,
           "c": [0.0005, -0.005], "lo": [-0.07, -0.052, -0.05], "hi": [0.07, 0.052, 0.0561]}


def _step(**kw) -> dict:
    s = {"op": "pour", "obj": "cup", "container": "target", "lip_local": [0.0442, -0.0089, 0.0561],
         "pre_back": 0.1486, "clear": 0.07, "pre_up": 0.0, "src_h": 0.1061, "tilt_deg": 135.0, "mode": "body"}
    s.update(kw)
    return s


def _entry(**geo) -> dict:
    g = {"src": "Cup", "dst": "Target", "count": 14863,
         "src_env": {"c": [0.0005, -0.005], "r": 0.0483, "z0": -0.05, "z1": 0.1011},
         "dst_cav": {"c": [0.0, 0.0002], "r": 0.0845, "z0": -0.0459, "z1": 0.0761}}
    g.update(geo)
    return {"task_id": "pour__cup__target__S12", "layout": "L0", "bindings": {"geo": {"fluid": g}},
            "objects": [{"name": "Cup", "asset_id": "cup"}, {"name": "Target", "asset_id": "target"}]}


@pytest.fixture(autouse=True)
def _cavities(monkeypatch):
    monkeypatch.setattr(fluid, "cavity", lambda usd: dict(CAV_MUG) if "cup" in usd or usd.endswith("mug.usda") else dict(CAV_BOWL))
    monkeypatch.setattr(fluid, "pour_feasible", lambda *a, **k: {"level": "ok", "why": "", "grip_w": 0.088,
                                                                "rim_r": 0.035, "mouth_r": 0.0845, "ratio": 2.4})


def _keys(issues, level=None):
    return [i.key for i in issues if level is None or i.level == level]


def test_a_sound_pour_plan_raises_nothing():
    assert P.check_entry(_entry(), {"steps": [_step()]}, ASSETS) == []


def test_the_standoff_that_parked_the_mug_on_the_bowl():
    """12-12 bug 2+3: _r_out read the bowl's CAVITY (9.6 cm, shell 10.8) and the standoff was measured to the mug's
    lip while its handle reached 2.5 cm further, so pre_back came out 11.1 cm where 16.1 was needed. states.jsonl
    shows contacts ['Cup','Target'] from t=27.8 s at up to 98 N, with the water still in the cup."""
    out = P.check_entry(_entry(), {"steps": [_step(pre_back=0.1111)]}, ASSETS)
    assert "pour.standoff" in _keys(out, "fail")
    f = next(i for i in out if i.key == "pour.standoff").facts
    assert f["margin_m"] == pytest.approx(-0.0218, abs=1e-3)
    # and a plan that only just clears is a warning, not a stop
    assert _keys(P.check_entry(_entry(), {"steps": [_step(pre_back=0.137)]}, ASSETS), "warn") == ["pour.standoff"]


def test_a_plan_without_the_source_height_cannot_clear_the_rim():
    """12-12 bug 4: the executor moved in at the pre-pour height, where the source hangs beside the receiver with its
    body below the rim, and clipped it 7 s before the pour. It needs src_h to know how far to rise."""
    st = _step()
    del st["src_h"]
    assert "pour.approach" in _keys(P.check_entry(_entry(), {"steps": [st]}, ASSETS), "warn")


def test_water_resting_in_the_bowl_must_not_read_as_spilled():
    """12-12 bug 1: resting PBD particle centres sink a few mm under the mesh floor, so a judging cylinder that
    starts at the measured floor counts water IN the receiver as spilled. All three layouts failed on it."""
    bad = dict(_entry()["bindings"]["geo"]["fluid"]["dst_cav"], z0=CAV_BOWL["floor"] - 0.003)
    out = P.check_entry(_entry(dst_cav=bad), {"steps": [_step()]}, ASSETS)
    assert "fluid.judge_floor" in _keys(out, "fail")
    low = dict(bad, z1=0.05)
    assert "fluid.judge_rim" in _keys(P.check_entry(_entry(dst_cav=low), {"steps": [_step()]}, ASSETS), "fail")


def test_the_stream_has_to_land_inside_the_mouth():
    out = P.check_entry(_entry(), {"steps": [_step(lip_back=0.09)]}, ASSETS)
    assert "pour.landing" in _keys(out, "fail")
    assert _keys(P.check_entry(_entry(), {"steps": [_step(lip_back=0.07)]}, ASSETS), "warn") == ["pour.landing"]


def test_a_source_that_holds_more_than_the_receiver_cannot_be_poured(monkeypatch):
    monkeypatch.setattr(fluid, "cavity", lambda usd: dict(CAV_BOWL) if "cup" in usd else dict(CAV_MUG))
    assert "fluid.capacity" in _keys(P.check_entry(_entry(), {"steps": [_step()]}, ASSETS), "fail")


def test_objects_named_by_their_prim_still_resolve():
    e = _entry()
    out = P.check_entry(e, {"steps": [_step(obj="Cup", container="Target", pre_back=0.1111)]}, ASSETS)
    assert "pour.standoff" in _keys(out, "fail")


def test_accept_reads_back_the_layouts_it_must_not_dispatch(tmp_path):
    """accept.keep drops these before the batch: an episode cannot tell us anything the arithmetic already did"""
    import json
    (tmp_path / "plan_check.json").write_text(json.dumps(
        {"t__a/L0": {"level": "fail", "issues": []}, "t__a/L1": {"level": "warn", "issues": []}}))
    assert P.failed(tmp_path) == {("t__a", "L0")}
    assert P.failed(tmp_path / "nowhere") == set()


def test_a_wide_source_pouring_from_a_low_lip_rides_the_rim():
    """12-12 LIQ-2 L0, the one the first three checks did NOT catch: standoff sound, approach sound, and the mug
    still rode the bowl's rim from t=21.5 s through the whole pour because its body overhangs the shell once the
    lip is over the mouth. Pure arithmetic: 7.0 + 4.5 > 9.1, and 2 cm of lip clearance against 6.1 cm of tilted mug."""
    bowl = AssetMeta("target", "x", "/assets/target.usda", size_m=(0.182, 0.182, 0.10))
    out = P.check_entry(_entry(), {"steps": [_step(clear=0.02)]}, {"cup": MUG, "target": bowl})
    assert "pour.body_rides_rim" in _keys(out, "fail")
    assert P.check_entry(_entry(), {"steps": [_step(clear=0.07)]}, {"cup": MUG, "target": bowl}) == []
