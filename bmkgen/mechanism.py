"""Mechanism axis: does this requirement need a NEW mechanism, or is it one more instance of a family we have?

A family is one mechanism, and it is finished only when all five slots are filled:

  motion     the oracle primitive that produces the steps                 bmkgen/primitives.py
  predicate  the judge card that decides success                          s4 card builders / bmkgen/bmk_ext.py
  zone       the s5 sampler that places the objects and the stance        bmkgen/stages/s5_layout.py
  knobs      the layout knobs, with bounds, so the sweep can search them  bmkgen/s5_doctor.py LAYOUT_KNOBS
  gate       the seconds-long check for the family's characteristic failure

Instance 2 of a filled family costs minutes; instance 1 of a new mechanism costs a day or two. Measured
on this repo 12-10..12-13: towel 15 h -> cloth_in 3.7 h as the deformable slots filled in, while pants
stayed open for two days -- not because it was a new asset but because it broke an assumption the fold
family holds ("a released corner stays where you put it"). A new mechanism wearing a familiar template's
name is the expensive case, and it is what this module exists to catch.

Two triggers, one before the sim time is spent and one after:

  classify()  which of the five slots this requirement lands on empty, and which family assumption it
              has no verdict for. An empty motion or predicate slot means a new mechanism: say so on
              day 0 instead of finding out on day 2.
  audit()     after a run, which slot the evidence says was actually missing: a starved s5 with one
              dominant rejection reason, a reference solution that fails the same way on every layout
              (systematic, not flaky), gates that all passed while acceptance failed, or a family whose
              Nth instance did not get cheaper.

Neither trigger guesses: classify reads the registries, audit reads the artifacts a run already writes.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SLOTS = ("motion", "predicate", "zone", "knobs", "gate")
PHYSICS = ("rigid", "articulated", "deformable", "fluid", "granular", "none")

# ---------------------------------------------------------------- gates ---
# The seconds-long checks. Each names the invariant it decides, so a family without one is a family
# whose characteristic failure is still only found by a 10-minute acceptance run.
GATES = {
    "asset_fit": {
        "module": "bmkgen/asset_fit.py",
        "invariant": "this object, on this surface, is inside the robot's reach-and-grip envelope",
        "cost": "seconds",
        "note": "found the real cause of BMK-3 (basket rim height) after a day of layout retries",
    },
    "pour_check": {
        "module": "tools/pour_check.py",
        "invariant": "the source rim is narrower than the receiver mouth, and the pre-pour pose clears both",
        "cost": "seconds",
    },
    "cloth_fold_check": {
        "module": "tools/cloth_fold_check.py",
        "invariant": "a corner released over the fold line stays there (springback below the goal distance)",
        "cost": "minutes (headless FEM, no robot, no rendering)",
    },
    "cloth_topology": {
        "module": "bmkgen/mechanism.py:cloth_topology",
        "invariant": "the sheet is one rectangle, not several panels joined by a free span (crotch, sleeves)",
        "cost": "instant (code)",
    },
    "plan_check": {
        "module": "bmkgen/stages/s5_layout.py plan_check",
        "invariant": "the waypoints the primitive asks for are reachable from the sampled stance",
        "cost": "seconds",
    },
}

# ------------------------------------------------------------- families ---
# Everything derivable is derived below from TEMPLATES / CAP_TEMPLATES / LAYOUT_KNOBS. This table holds
# only what those cannot say: the physics the family assumes, the gates that guard it, and the
# assumptions its primitive relies on. An assumption with check=None is a known blind spot: it is the
# thing that will cost a round trip the first time an asset violates it.
FAMILY_META: Dict[str, dict] = {
    "pick_place": {
        "physics": {"rigid"}, "gates": ["asset_fit", "plan_check"],
        "assumptions": [("graspable", "the gripper closes on the object somewhere", "asset_fit")],
    },
    "put": {
        "physics": {"rigid"}, "gates": ["asset_fit", "plan_check"],
        "assumptions": [("container_mouth", "the container mouth is wider than the object and its rim is reachable", "asset_fit")],
    },
    "put_in_container": {"physics": {"rigid"}, "gates": ["asset_fit", "plan_check"], "assumptions": []},
    "place_on": {"physics": {"rigid"}, "gates": ["asset_fit", "plan_check"], "assumptions": []},
    "stack": {
        "physics": {"rigid"}, "gates": ["asset_fit", "plan_check"],
        "assumptions": [("stable_base", "the lower object's top face carries the upper one without toppling", None)],
    },
    "pick": {"physics": {"rigid"}, "gates": ["asset_fit", "plan_check"], "assumptions": []},
    "upright": {
        "physics": {"rigid"}, "gates": ["asset_fit"],
        "assumptions": [("tip_up", "the object can be righted by one gripper without a second contact", None)],
    },
    "open_articulated": {
        "physics": {"articulated"}, "gates": ["plan_check"],
        "assumptions": [("handle_band", "the handle sits in the x/y band the arm can pull through", "plan_check")],
    },
    "open_then_pick": {"physics": {"articulated", "rigid"}, "gates": ["plan_check", "asset_fit"], "assumptions": []},
    "pull_front": {"physics": {"articulated"}, "gates": ["plan_check"], "assumptions": []},
    "pour": {
        "physics": {"fluid"}, "gates": ["pour_check", "asset_fit"],
        "assumptions": [("rim_ratio", "the source rim is narrower than the receiver mouth", "pour_check"),
                        ("no_spout", "no spouted jug: G2 cannot aim one", "pour_check")],
    },
    "cloth_fold": {
        "physics": {"deformable"}, "gates": ["cloth_fold_check", "cloth_topology"],
        "assumptions": [("released_corner_stays", "a corner released over the fold line stays there", "cloth_fold_check"),
                        ("single_sheet", "one rectangular sheet, no panels joined by a free span", "cloth_topology")],
    },
    "cloth_in": {
        "physics": {"deformable"}, "gates": ["asset_fit"],
        "assumptions": [("rim_height", "the container rim is low enough to drop the cloth over", "asset_fit")],
    },
    "cloth_cover": {"physics": {"deformable"}, "gates": ["asset_fit"], "assumptions": []},
    "push": {
        "physics": {"rigid"}, "gates": ["plan_check"],
        "assumptions": [("push_band", "the object starts inside the band the hand can sweep", "plan_check"),
                        ("scale_baked", "the asset's scale is baked into its geometry", None)],
    },
    "push_contact": {"physics": {"rigid"}, "gates": ["plan_check"], "assumptions": []},
    "bimanual": {
        "physics": {"rigid"}, "gates": ["plan_check"],
        "assumptions": [("two_arm_span", "both grasp sites are inside one stance's two-arm envelope", "plan_check")],
    },
    "cart": {"physics": {"articulated"}, "gates": ["plan_check"], "assumptions": []},
    "cart_grip": {"physics": {"articulated"}, "gates": ["plan_check"], "assumptions": []},
    "frc_tighten": {
        "physics": {"articulated"}, "gates": [],
        "assumptions": [("joint_degrees", "the joint target is in degrees and the tip reaches the needed depth", None)],
    },
    "frc_unscrew": {"physics": {"articulated"}, "gates": [], "assumptions": []},
    "frc_screw": {"physics": {"articulated"}, "gates": [], "assumptions": []},
    "handover": {
        "physics": {"rigid"}, "gates": ["plan_check"],
        "assumptions": [("receiver_palm", "the receiver's palm is posed inside the robot's reach", None)],
    },
    "carry": {"physics": {"rigid"}, "gates": ["plan_check"], "assumptions": []},
    "carry_nav": {"physics": {"rigid"}, "gates": ["plan_check"], "assumptions": []},
    "goto": {"physics": {"none"}, "gates": [], "assumptions": []},
    "goto_point": {"physics": {"none"}, "gates": [], "assumptions": []},
    "align": {"physics": {"none"}, "gates": [], "assumptions": []},
}

# layout knob -> the family card it belongs to, by name prefix (the sweep can only search registered knobs)
KNOB_PREFIX = {
    "cloth_fold_": "cloth_fold", "cloth_": "cloth_in", "cont_": "put", "place_": "place_on",
    "shelf_": "pick_place", "door_handle_": "open_articulated", "irm_": "pick_place",
}


CAP_PHYSICS_MAP = {"DFM": "deformable", "LIQ": "fluid", "FLU": "fluid", "ART": "articulated"}


def _caps_physics(cap: str) -> str:
    """the physics one capability tag implies, or "" when it implies nothing (DEX, SPA, PLN, MOB...)"""
    return CAP_PHYSICS_MAP.get(cap, "")


class Family(dict):
    """one mechanism: its cards, samplers, primitives, knobs, gates and assumptions, with the empty slots named"""

    @property
    def missing(self) -> List[str]:
        return [s for s in SLOTS if not self.get(s)]


# ------------------------------------------------------- the registry -----
def _tables():
    from . import cap_tasks, templates
    return templates.TEMPLATES, cap_tasks.CAP_TEMPLATES


def _knobs():
    from .s5_doctor import LAYOUT_KNOBS
    return LAYOUT_KNOBS


def _src(rel: str) -> str:
    return (Path(__file__).resolve().parents[1] / rel).read_text(errors="replace")


def _samplers_present() -> set:
    """the zone rules that exist: cap_tasks dispatches on globals()["_s_" + sampler], and a robot plugin
    may override one (robots/g1_layouts.SAMPLERS)"""
    from . import cap_tasks
    return {n[3:] for n in dir(cap_tasks) if n.startswith("_s_")}


def families() -> Dict[str, Family]:
    """the registry, derived: a family is a judge card plus every template, sampler and knob that feeds it"""
    tpl, cap = _tables()
    samplers_ok = _samplers_present()
    out: Dict[str, Family] = {}
    for name, v in list(tpl.items()) + list(cap.items()):
        card = v.get("card")
        if not card:
            continue
        f = out.setdefault(card, Family(card=card, templates=[], samplers=[], caps=set()))
        f["templates"].append(name)
        if v.get("sampler"):
            f["samplers"].append(v["sampler"])
        f["caps"] |= set(v.get("caps") or [])
    kn = _knobs()
    for card, f in out.items():
        meta = FAMILY_META.get(card, {})
        f["samplers"] = sorted(set(f["samplers"]))
        # the physics a family runs on is declared AND observed: several cards carry templates of more
        # than one kind (card "put" holds dfm_soft_in_bowl and dfm_towel_in_basket next to the rigid
        # ones), and declaring only "rigid" there would make the gate veto templates that work.
        seen = {_caps_physics(c) for c in f["caps"]}
        f["physics"] = (set(meta.get("physics") or ())) | {x for x in seen if x}
        f["physics_declared"] = set(meta.get("physics") or ())
        f["gates"] = [g for g in (meta.get("gates") or []) if _gate_present(g)]
        f["gates_declared"] = list(meta.get("gates") or [])
        f["assumptions"] = [{"id": a, "text": t, "check": c} for a, t, c in (meta.get("assumptions") or [])]
        pres = sorted(KNOB_PREFIX, key=len, reverse=True)        # longest prefix wins: cloth_fold_ before cloth_
        f["knobs"] = sorted(k for k in kn if isinstance(kn.get(k), dict)
                            and KNOB_PREFIX.get(next((p for p in pres if k.startswith(p)), "")) == card)
        # the five slots
        f["predicate"] = bool(card)
        f["zone"] = bool(set(f["samplers"]) & samplers_ok) or not f["samplers"]
        f["motion"] = bool(f["templates"])          # a template only exists once its primitive does
        f["knobs_ok"] = bool(f["knobs"])
        f["gate"] = bool(f["gates"])
        f["known"] = card in FAMILY_META
    return out


def _gate_present(gate: str) -> bool:
    g = GATES.get(gate)
    if not g:
        return False
    rel = g["module"].split(":")[0].split(" ")[0]
    return (Path(__file__).resolve().parents[1] / rel).exists()


def cloth_topology(shape: str) -> Tuple[bool, str, str]:
    """the single_sheet assumption, as code.

    First source is the cloth spec itself (bmkgen/cloth.py DEFAULTS["shape"]): "rect" builds a rectangular
    grid, anything else builds its own (pants_grid joins two legs at the crotch), and a non-rectangular
    grid is exactly what the fold primitive's "the released corner stays" assumption does not survive.
    When the requirement is still only words and no asset is bound yet, fall back to the names we know;
    that fallback is a keyword list, so it can only catch what it has seen -- an unknown garment name
    comes back "single sheet" and the FEM gate (cloth_fold_check) is what actually settles it."""
    sh = (shape or "").strip().lower()
    try:                                    # code-grounded: a shape with its own grid builder is not the
        from . import cloth                 # rectangle the fold primitive assumes (cloth.pants_grid joins legs)
        if sh == "rect" or sh == "towel":
            return True, "one rectangular sheet (cloth.grid)", "builder"
        if hasattr(cloth, sh + "_grid"):
            return False, f"cloth.{sh}_grid builds joined panels, not one rectangle", "builder"
    except Exception:  # noqa: BLE001 - the registry must answer even where bmkgen.cloth cannot import
        pass
    multi = {"pants": "two legs joined at the crotch: the far leg is a free span",
             "trouser": "two legs joined at the crotch", "jeans": "two legs joined at the crotch",
             "shirt": "sleeves hang off the body panel", "hoodie": "sleeves and a hood hang off the body panel",
             "jacket": "sleeves hang off the body panel", "裤": "two legs joined at the crotch",
             "衣": "sleeves hang off the body panel"}
    for k, why in multi.items():
        if k in sh:
            return False, why, "keyword"
    return True, "no multi-panel name matched (a keyword fallback: the FEM gate decides)", "keyword"


# ------------------------------------------------- trigger 1: classify ----
def classify(card: str, physics: str = "rigid", shape: str = "", assets: Optional[List[str]] = None) -> dict:
    """BEFORE any sim: is this requirement one more instance of a family, or a new mechanism?

    verdict  new_mechanism   a slot the sim cannot fill for us is empty (motion / predicate / zone):
                             budget a day or two and build the family, do not start layouts
             immature_family the mechanism exists but its knobs or its gate do not: expect retries,
                             and fill the slot first if more instances are coming
             unchecked       the family holds an assumption this asset has no verdict for: run the
                             gate (seconds) before spending an acceptance run (ten minutes)
             covered         every slot filled and every assumption has a check
    """
    reg = families()
    f = reg.get(card)
    if f is None:
        return {"verdict": "new_mechanism", "card": card, "missing": list(SLOTS), "family": None,
                "confident": True, "evidence": ["the card does not exist"],
                "why": [f"no judge card '{card}': the predicate, the primitive and the zone rule all have to be written"],
                "budget": "1-2 days"}
    why, missing, sure = [], [], []
    if not f["motion"]:
        missing.append("motion"); why.append("no template feeds this card: the oracle primitive does not exist")
    if not f["zone"]:
        missing.append("zone"); why.append(f"s5 has no sampler for {f['samplers']}: nothing places the objects")
    if f["physics"] and physics not in f["physics"]:
        missing.append("motion"); sure.append("physics mismatch")
        why.append(f"physics mismatch: the family assumes {sorted(f['physics'])}, this requirement is {physics!r} "
                   f"-- a familiar card over different physics is a new mechanism, not a new instance")
    if not f["knobs_ok"]:
        missing.append("knobs"); why.append("no layout knobs registered with bounds: s5_doctor --sweep cannot search")
    if not f["gate"]:
        missing.append("gate")
        want = [g for g in f["gates_declared"] if not _gate_present(g)]
        why.append("no gate for this family's characteristic failure"
                   + (f" ({', '.join(want)} declared but missing)" if want else ": its failure mode is still unnamed"))
    unchecked = []
    for a in f["assumptions"]:
        if a["check"] is None:
            unchecked.append(dict(a, reason="no check exists -- a blind spot"))
        elif not _gate_present(a["check"]):
            unchecked.append(dict(a, reason=f"check {a['check']} is not installed"))
        elif a["check"] == "cloth_topology":
            ok, note, src = cloth_topology(shape or " ".join(assets or []))
            if not ok:
                unchecked.append(dict(a, reason=f"violated: {note}", source=src))
                missing.append("motion")
                if src == "builder":
                    sure.append(f"assumption {a['id']} violated, from the cloth builder itself")
                why.append(f"assumption '{a['id']}' is violated by this asset ({note}): the family's primitive "
                           f"does not cover it -- treat as a new mechanism, not a third layout")
    verdict = ("new_mechanism" if {"motion", "predicate", "zone"} & set(missing)
               else "immature_family" if missing
               else "unchecked" if unchecked else "covered")
    return {"verdict": verdict, "card": card, "family": card, "missing": sorted(set(missing)), "why": why,
            "confident": bool(sure), "evidence": sure,
            "unchecked_assumptions": unchecked, "gates": f["gates"], "knobs": f["knobs"],
            "budget": {"new_mechanism": "1-2 days", "immature_family": "hours, with retries",
                       "unchecked": "minutes, after the gate", "covered": "minutes"}[verdict]}


# ---------------------------------------------------- trigger 2: audit ----
# s5 rejection reason -> the slot it indicts. Measured shapes from dt_pants 12-13:
#   {"sample: no spot: pants": 1231, "plan:ik": 1360, "reach": 327, "duplicate": 81}
REJ_SLOT = [
    ("sample: no spot", "zone", "the sampler never found a spot: the zone rule does not fit this scene"),
    ("clearance", "zone", "the spots it found collide: the zone rule is too wide for this scene"),
    ("judge_t0", "predicate", "the goal is already true at t0: the predicate does not separate start from success"),
    ("plan:ik", "motion", "the waypoints the primitive asks for are out of reach from the stances it samples"),
    ("any:reach", "motion", "no arm reaches the primitive's waypoints"),
    ("reach", "motion", "no arm reaches the primitive's waypoints"),
    ("plan", "motion", "the plan check rejects the primitive's steps"),
]
DOMINANT = 0.55      # one reason this share of all rejections = a single cause, not bad luck
CHEAPEN = 3.0        # the Nth instance of a family should cost at most 1/CHEAPEN of the first
YIELD_MIN = 0.02     # accepted / tries below this = the zone rule does not fit, even when it did find layouts.
                     # Measured 12-13: towel 3/6 = 50 %, cloth_in 3/4 = 75 %, pants 3/3000 = 0.1 %. The pants
                     # number was on screen for two days and nobody read it as a verdict; it is one.


def _load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def s5_signal(art: Path, tid: str, want: int = 3) -> Optional[dict]:
    """s5 that is starved, or that only got there by brute force -> the slot that is actually missing.

    Two ways to fail, and the second one is the quiet one: accepting 3 layouts out of 3000 draws is not
    the same mechanism as accepting 3 out of 6, it only looks the same in the summary line."""
    s = _load(art / "s5_layout" / "summary.json") or {}
    tv = (s.get("tasks") or {}).get(tid)
    if not tv:
        return None
    acc, tries = int(tv.get("accepted") or 0), int(tv.get("tries") or 0)
    rej = dict(tv.get("rejected") or {})
    yld = (acc / tries) if tries else 0.0
    starved, brute = acc < want, (acc >= want and tries and yld < YIELD_MIN)
    if not (starved or brute):
        return None
    rej.pop("duplicate", None)                       # diversity, not feasibility
    if "plan:ik" in rej:
        rej.pop("plan", None)                        # plan is the sum of its plan:* parts
    total = sum(rej.values()) or 1
    top, n = max(rej.items(), key=lambda kv: kv[1], default=("", 0))
    share = n / total
    slot, note = "unknown", ""
    for pat, sl, text in REJ_SLOT:
        if top.startswith(pat):
            slot, note = sl, text
            break
    sig = {"signal": "layout_starved" if starved else "layout_brute_force", "task": tid,
           "accepted": acc, "wanted": want, "tries": tries, "yield": round(yld, 4),
           "top_reason": top, "share": round(share, 2), "slot": slot,
           # brute force is its own evidence: a 0.1 % yield needs no dominant reason to be a verdict
           "systematic": bool(brute) or share >= DOMINANT,
           "rejected": rej,
           "note": (note if starved else
                    "%d layouts, but %d draws to find them (%.2f %% yield, healthy families run 50-75 %%): the zone "
                    "rule does not describe where this task is feasible -- the sweep is searching the wrong box, "
                    "and whatever it finds will be a corner, not a region" % (acc, tries, 100 * yld))}
    d = art / "s5_doctor" / tid
    for f in sorted(d.rglob("*.json")) if d.exists() else []:
        j = _load(f)
        if not isinstance(j, dict):
            continue
        fails = ((j.get("diag") or {}).get("failures") or [])
        if fails:
            sig["doctor_top"] = {"message": fails[0].get("message"), "n": fails[0].get("n"),
                                 "example": fails[0].get("example")}
            break
    return sig


def _cause(r: dict) -> str:
    """one failure's cause, as the summary records it: end reason plus the checkpoint that broke first"""
    tags = [t for t in (r.get("failure_tags") or []) if t != "timeout"]
    return (r.get("end_reason") or "?") + ("|" + ",".join(sorted(tags)) if tags else "")


def oracle_signal(art: Path, tid: str) -> Optional[dict]:
    """the reference solution failing the SAME way on every layout it fails is the primitive, not the layout.

    Flaky is the opposite finding and must not be confused with it: a layout whose repeats disagree
    (dfm2 went 1/3 on one layout, 12-12) is noise, and the fix is repeats, not a new mechanism.

    Partial is the common case and the one worth catching: pants 12-13 passed L0 and failed L1 and L2 with
    the identical cause (timeout|first_fail:done). Three layouts, one mechanism that works in a corner of
    the zone -- more sampling buys nothing, because the next layout will sit outside the corner too."""
    d = art / "s8_oracle" / tid
    if not d.exists():
        return None
    per = {}
    for f in sorted(d.glob("*_summary.json")):
        s = _load(f) or {}
        runs = s.get("runs") or []
        if not runs:
            continue
        per[s.get("layout") or f.stem] = {"ok": [bool(r.get("success")) for r in runs],
                                          "causes": sorted({_cause(r) for r in runs if not r.get("success")})}
    if not per:
        return None
    passed = [k for k, v in per.items() if all(v["ok"])]
    failed = [k for k, v in per.items() if not all(v["ok"])]
    if not failed:
        return None
    flaky = [k for k in failed if any(per[k]["ok"]) and not all(per[k]["ok"])]
    causes = [tuple(per[k]["causes"]) for k in failed]
    same = len(set(causes)) == 1 and len(failed) >= 2 and causes[0]
    cause = causes[0][0] if same else ""
    slot = "predicate" if cause.startswith("success") else "motion"
    kind = ("same_cause_every_layout" if same and not passed else
            "same_cause_on_failures" if same else "layouts_fail")
    note = ("every layout fails the same way -- the primitive, or an assumption behind it, is wrong; "
            "resampling layouts cannot fix it" if same and not passed else
            "%d of %d layouts pass; the %d that fail all fail the same way (%s). The mechanism works in a "
            "corner of the zone, not across it: widen the primitive or narrow the family's claim, do not "
            "sample more layouts" % (len(passed), len(per), len(failed), cause) if same else
            "layouts fail for different reasons: look at them one by one, this is not a mechanism verdict")
    if flaky:
        note = ("layouts disagree with themselves (%s): flaky reference, raise repeats before concluding "
                "anything about the mechanism" % ",".join(flaky))
    return {"signal": kind, "task": tid, "layouts": len(per), "passed": passed, "failed": failed,
            "flaky": flaky, "cause": cause, "slot": slot,
            "systematic": bool(same) and not flaky, "note": note}


def ledger_path(out: Path) -> Path:
    env = os.environ.get("BMKGEN_MECH_LEDGER")
    return Path(env) if env else Path(out).resolve().parents[1] / "mechanism_ledger.jsonl"


def record(out: Path, card: str, task: str, wall_s: float, accepted: bool, **extra) -> Path:
    """one row per acceptance attempt: the only way to see whether a family is getting cheaper"""
    p = ledger_path(out)
    row = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "card": card, "task": task, "project": Path(out).name,
           "wall_s": round(float(wall_s), 1), "accepted": bool(accepted), **extra}
    with open(p, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return p


def maturity(out: Path, card: str) -> Optional[dict]:
    """family maturity, measured: instance N should cost at most 1/3 of instance 1. If it does not,
    the family was not factored -- something in instance 1 is still hard-wired to instance 1."""
    p = ledger_path(out)
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    done = [r for r in rows if r.get("card") == card and r.get("accepted")]
    if len(done) < 2:
        return None
    by_task: Dict[str, float] = {}
    for r in done:                                    # wall clock of each distinct BMK, first acceptance
        by_task.setdefault(r["task"], float(r["wall_s"]))
    walls = list(by_task.values())
    first, last = walls[0], walls[-1]
    return {"signal": "family_maturity", "card": card, "instances": len(walls),
            "first_s": round(first, 1), "latest_s": round(last, 1),
            "ratio": round(first / last, 2) if last else None,
            "cheapening": last <= first / CHEAPEN,
            "note": ("instance %d still costs %.0f%% of instance 1: the family was not factored, "
                     "something in it is still written for the first BMK" % (len(walls), 100.0 * last / first)
                     if first and last > first / CHEAPEN else "the family is getting cheaper as it should")}


def audit(out: str | Path, want: int = 3) -> dict:
    """AFTER a run: every trigger that fired, with the artifact evidence behind it"""
    out = Path(out)
    art = out / "artifacts"
    tasks = _load(art / "s4_tasks" / "tasks.json") or []
    reg = families()
    sigs, per_task = [], {}
    for t in tasks:
        tid = t.get("task_id")
        tpl = t.get("template") or ""
        card = next((c for c, f in reg.items() if tpl in f["templates"]), tpl)
        got = [s for s in (s5_signal(art, tid, want), oracle_signal(art, tid)) if s]
        m = maturity(out, card)
        if m and not m["cheapening"]:
            got.append(m)
        for s in got:
            s["card"] = card
        sigs += got
        per_task[tid] = {"template": tpl, "card": card, "signals": [s["signal"] for s in got]}
    fired = [s for s in sigs if s.get("systematic") or s.get("signal") == "family_maturity"]
    slots = sorted({s["slot"] for s in fired if s.get("slot")})
    hard = set(slots) & {"motion", "predicate"}
    return {"out": str(out), "tasks": per_task, "signals": sigs,
            "new_mechanism_suspected": bool(hard),
            "slots_indicted": slots,
            "verdict": ("new mechanism: the evidence points at %s, which no amount of resampling fixes"
                        % ", ".join(sorted(hard)) if hard else
                        "family gap: %s" % ", ".join(slots) if slots else
                        "no mechanism trigger fired")}


# -------------------------------------------------------------- report ----
def report_md(res: dict, kind: str) -> str:
    L = [f"# mechanism {kind}", ""]
    if kind == "classify":
        L += [f"**verdict: {res['verdict']}**  (budget: {res['budget']})", "",
              f"card `{res['card']}`, missing slots: {', '.join(res['missing']) or 'none'}", ""]
        for w in res["why"]:
            L.append(f"- {w}")
        if res.get("unchecked_assumptions"):
            L += ["", "## assumptions with no verdict", ""]
            for a in res["unchecked_assumptions"]:
                L.append(f"- `{a['id']}` {a['text']} — {a['reason']}")
        if res.get("gates"):
            L += ["", "## gates to run first (seconds, not an acceptance run)", ""]
            for g in res["gates"]:
                L.append(f"- `{g}` — {GATES[g]['invariant']} ({GATES[g]['cost']})")
    elif kind == "gate":
        L += [f"**{res['verdict']}**", "",
              f"veto: {', '.join(res['veto']) or 'none'} | warn: {', '.join(res['warn']) or 'none'} "
              f"| clear: {', '.join(res.get('ok') or []) or 'none'}", ""]
        for r in res["tasks"]:
            if r["verdict"] == "covered":
                continue
            L += [f"## {r['task']}  ({r['template']}) -> {r['verdict']}"
                  + ("  **confident**" if r.get("confident") else ""), ""]
            for w in r["why"]:
                L.append(f"- {w}")
            for a in r.get("unchecked_assumptions") or []:
                L.append(f"- assumption `{a['id']}`: {a['text']} — {a['reason']}")
            L.append("")
    else:
        L += [f"**{res['verdict']}**", ""]
        for s in res["signals"]:
            head = f"## {s['signal']}  ({s.get('task', '')})"
            L += [head, ""]
            for k in ("slot", "top_reason", "share", "accepted", "wanted", "cause", "layouts", "flaky",
                      "ratio", "instances", "systematic"):
                if k in s:
                    L.append(f"- {k}: `{s[k]}`")
            if s.get("doctor_top"):
                L.append(f"- doctor: {s['doctor_top']['message']} (x{s['doctor_top']['n']})")
            L += ["", f"> {s.get('note', '')}", ""]
    return "\n".join(L) + "\n"


def write(out: Path, res: dict, kind: str) -> Path:
    d = Path(out) / "artifacts" / "mechanism"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{kind}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    p = d / f"{kind}.md"
    p.write_text(report_md(res, kind))
    return p


# ------------------------------------------------- the gate the ring uses --
CAP_PHYSICS = [("DFM", "deformable"), ("LIQ", "fluid"), ("FLU", "fluid"), ("ART", "articulated"),
               ("NAV", "none"), ("MOB", "none")]


def task_physics(task: dict) -> str:
    """the physics a task actually runs on, from its capability tags; rigid is the default and the
    overwhelming majority, so only the tags that mean something else are listed"""
    caps = set(task.get("capabilities") or [])
    for tag, ph in CAP_PHYSICS:
        if tag in caps:
            return ph
    return "rigid"


def classify_task(art: Path, task: dict) -> dict:
    """classify() for a task s4 has already written: card from its template, physics from its capability
    tags, shape from the object it binds"""
    reg = families()
    tpl = task.get("template") or ""
    card = next((c for c, f in reg.items() if tpl in f["templates"]), tpl)
    shape = str((task.get("bindings") or {}).get("obj") or "")
    r = classify(card, task_physics(task), shape)
    r["task"] = task.get("task_id")
    r["template"] = tpl
    return r


def gate(out: str | Path, want: int = 3, strict: bool = False) -> dict:
    """the ring's cheap veto: run it after s4/s5 and before any simulator time.

    It refuses only on evidence it is sure of -- a judge card that does not exist, an assumption the
    cloth spec itself contradicts, or an s5 that needed brute force to find its layouts. Everything else
    (a missing gate, missing knobs, a keyword guess) is a warning, because a false veto here costs the
    user a run they were right to want, and this repo is shared with sessions whose tasks are not mine."""
    out = Path(out)
    art = out / "artifacts"
    tasks = _load(art / "s4_tasks" / "tasks.json") or []
    veto, warn, ok, rows = [], [], [], []
    for t in tasks:
        r = classify_task(art, t)
        tid = r["task"]
        hard = r["verdict"] == "new_mechanism" and r.get("confident")
        s5 = s5_signal(art, tid, want)
        if s5 and s5["signal"] == "layout_brute_force":
            # a warning by default, a veto only under --mech-gate strict: a 2 % yield is strong evidence,
            # but other people's hard store tasks live down there too, and a false veto costs them a run
            # they were right to want
            hard = hard or strict
            r = dict(r, why=r["why"] + [s5["note"]], s5=s5, brute_force=True)
        elif s5:
            r = dict(r, s5=s5)
        rows.append(r)
        (veto if hard else warn if r["verdict"] != "covered" else ok).append(tid)
    return {"veto": veto, "warn": [w for w in warn if w not in veto], "ok": ok, "tasks": rows,
            "verdict": ("stop: %s need a new mechanism, not a simulator" % ", ".join(veto) if veto else
                        "go, with warnings: %s" % ", ".join(warn) if warn else "go")}


# --------------------------------------------------------- the prose half --
NOTES = Path(__file__).resolve().parent / "data" / "field_notes.md"


def field_notes(section: str = "") -> str:
    """Measured lessons that are not (yet) a gate, for the doctors' prompts.

    A lesson here costs a round trip every time the model has to apply it; a lesson in a gate costs
    nothing. So this file is a staging area, not an archive: when an entry becomes checkable in code,
    it moves into a gate and leaves. `section` keeps only the ## blocks whose heading contains it."""
    try:
        txt = NOTES.read_text(encoding="utf-8")
    except OSError:
        return ""
    if not section:
        return txt
    out, keep = [], False
    for line in txt.splitlines():
        if line.startswith("## "):
            keep = section.lower() in line.lower()
        if keep:
            out.append(line)
    return "\n".join(out)
