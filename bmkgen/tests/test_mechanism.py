"""The mechanism gate, checked against the only three cases this repo has ground truth for.

towel and cloth_in were accepted 3/3 and are instances of families that exist; pants was open for two
days and turned out to be a new mechanism wearing the fold family's name. A gate that cannot tell those
three apart is not worth running, so that is what these tests check.
"""
import json
import os
from pathlib import Path

import pytest

from bmkgen import mechanism as M

REAL = Path("/home/yelin/codes/genie_sim_assets/bmkgen_out/20261210_dfm_table")
real_only = pytest.mark.skipif(not REAL.exists(), reason="the 12-10 dfm_table output dir is not on this machine")


# ----------------------------------------------------------------- registry
def test_registry_derives_from_the_real_tables():
    reg = M.families()
    assert len(reg) > 30, "every judge card is a family"
    for card in ("cloth_fold", "cloth_in", "put", "pour", "pick_place"):
        assert card in reg
    f = reg["cloth_fold"]
    assert "dfm_cloth_fold" in f["templates"] and "cloth_flat" in f["samplers"]
    assert f["motion"] and f["predicate"] and f["zone"] and f["knobs"] and f["gate"], \
        "the fold family is the one family all five slots are filled for"


def test_a_family_without_knobs_is_immature_not_new():
    r = M.classify("pour", "fluid", "jug")
    assert r["verdict"] == "immature_family" and r["missing"] == ["knobs"]
    assert not r["confident"], "a missing knob is a warning, never a veto"


# ------------------------------------------------- trigger 1: before a sim
def test_a_card_that_holds_two_kinds_of_physics_vetoes_neither():
    """card "put" carries dfm_soft_in_bowl and dfm_towel_in_basket next to the rigid templates. Declaring
    it rigid-only made the gate veto two templates that work -- caught before the merge, 12-13."""
    reg = M.families()
    assert {"rigid", "deformable"} <= reg["put"]["physics"]
    for ph in ("rigid", "deformable"):
        r = M.classify("put", ph, "towel")
        assert r["verdict"] == "covered" and not r["confident"], ph


def test_unknown_card_is_a_new_mechanism():
    r = M.classify("fold_shirt_on_hanger", "deformable", "shirt")
    assert r["verdict"] == "new_mechanism" and r["confident"]
    assert set(r["missing"]) == set(M.SLOTS)


def test_towel_is_covered_pants_is_not():
    # "unchecked" where tools/cloth_fold_check.py is not installed yet: the family is complete but its
    # springback assumption has no verdict for this asset. Either way it is not a new mechanism.
    assert M.classify("cloth_fold", "deformable", "towel")["verdict"] in ("covered", "unchecked")
    r = M.classify("cloth_fold", "deformable", "pants")
    assert r["verdict"] == "new_mechanism" and "motion" in r["missing"]
    # a warning, not a veto: measured 12-13, 5 trials each under an identical ideal carry, pants held
    # 4/5 and a towel of the same size 3/5. Topology widens the spread, it does not predict failure.
    assert not r["confident"]


def test_the_topology_check_says_where_its_answer_came_from():
    import bmkgen.cloth as _cloth
    assert M.cloth_topology("towel")[0] is True
    ok, why, src = M.cloth_topology("pants")
    assert ok is False and why
    # the builder is the stronger source and is used wherever it exists; without cloth.pants_grid the
    # name is all there is, and a name in that list is still a positive identification
    assert src == ("builder" if hasattr(_cloth, "pants_grid") else "keyword")
    assert M.cloth_topology("衬衣")[0] is False, "a name we know, but only by name"
    assert M.cloth_topology("gurtpanel")[::2] == (True, "keyword"), "an unknown name must not veto"


def test_physics_comes_from_the_capability_tags():
    assert M.task_physics({"capabilities": ["DFM", "BIM"]}) == "deformable"
    assert M.task_physics({"capabilities": ["LIQ"]}) == "fluid"
    assert M.task_physics({"capabilities": ["DEX", "SPA"]}) == "rigid"


# -------------------------------------------------- trigger 2: after a run
@real_only
def test_the_gate_passes_the_two_that_worked_and_stops_the_one_that_did_not():
    assert M.gate(REAL / "dt_towel")["veto"] == []
    assert M.gate(REAL / "dt_cloth_in")["veto"] == []
    # pants warns by default and is stopped only under strict, by the signal that actually separates it
    # from the two that worked: 3 layouts out of 3000 draws, against 6 and 4.
    g = M.gate(REAL / "dt_pants")
    assert g["veto"] == [] and g["warn"] == ["bmk2_fold_pants"]
    assert M.gate(REAL / "dt_pants", strict=True)["veto"] == ["bmk2_fold_pants"]


@real_only
def test_audit_indicts_the_motion_slot_on_pants_only():
    for name in ("dt_towel", "dt_cloth_in"):
        r = M.audit(REAL / name)
        assert not r["new_mechanism_suspected"], name
    r = M.audit(REAL / "dt_pants")
    assert r["new_mechanism_suspected"] and r["slots_indicted"] == ["motion"]
    kinds = {s["signal"] for s in r["signals"]}
    assert {"layout_brute_force", "same_cause_on_failures"} <= kinds


@real_only
def test_brute_force_is_the_yield_not_the_count():
    """pants accepted 3 layouts, same as towel and cloth_in. The difference is 3000 draws against 6 and 4,
    and that number was on screen for two days before anyone read it as a verdict."""
    art = REAL / "dt_pants" / "artifacts"
    s = M.s5_signal(art, "bmk2_fold_pants", want=3)
    assert s["signal"] == "layout_brute_force" and s["accepted"] >= 3
    assert s["yield"] < M.YIELD_MIN and s["systematic"]
    assert M.s5_signal(REAL / "dt_towel" / "artifacts", "bmk1_fold_towel", want=3) is None


# ---------------------------------------------------------------- ledger
def test_ledger_measures_whether_a_family_gets_cheaper(tmp_path, monkeypatch):
    led = tmp_path / "ledger.jsonl"
    monkeypatch.setenv("BMKGEN_MECH_LEDGER", str(led))
    out = tmp_path / "out"
    out.mkdir()
    M.record(out, "cloth_fold", "bmk_a", 54000, accepted=True)       # 15 h, the towel
    assert M.maturity(out, "cloth_fold") is None, "one instance says nothing"
    M.record(out, "cloth_fold", "bmk_b", 13300, accepted=True)       # 3.7 h, cloth_in
    m = M.maturity(out, "cloth_fold")
    assert m["instances"] == 2 and m["cheapening"] and m["ratio"] > M.CHEAPEN
    M.record(out, "cloth_fold", "bmk_c", 50000, accepted=True)
    m = M.maturity(out, "cloth_fold")
    assert not m["cheapening"] and "not factored" in m["note"]
    assert len(led.read_text().strip().splitlines()) == 3


def test_a_broken_gate_never_stops_an_acceptance(tmp_path):
    """the gate is a diagnosis; it must answer on an empty directory rather than raise"""
    g = M.gate(tmp_path)
    assert g["veto"] == [] and g["verdict"] == "go"
    assert M.audit(tmp_path)["signals"] == []
