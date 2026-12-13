"""What building these benchmarks has taught us, written down so the next one does not re-learn it.

Two layers. "any" rules are about how to find a working design at all, and hold for any task family; "hinge"
rules are about doors. Every rule carries the run that produced it - add one only with its measurement, because
a rule nobody measured is a guess that will outlive the person who guessed it.

Used three ways: as defaults where a rule has no downside, as the prior the planning agent is given
(bmkgen/hinge_agent.py), and as the explanations the checks print. `bmkgen playbook [--family hinge]`.
"""
from __future__ import annotations

from typing import List, Optional

RULES: List[dict] = [
    # ---------------------------------------------------------------- method: any task family
    {"family": "any", "id": "check_before_simulating",
     "when": "a new asset or a new layout",
     "do": "answer with geometry first (bmkgen door-check / layout-check / probe), simulate second",
     "why": "a simulation round is about ten minutes, these are seconds",
     "seen": "12-10/11 three dead ends - no handle, cavity too low, no feasible stance - each cost sim rounds and "
             "each is a one-line answer from a check"},
    {"family": "any", "id": "sweep_what_is_enumerable",
     "when": "a parameter has few values and a cheap test",
     "do": "scan them all; never write a rule for it and never ask a model to guess",
     "why": "a scan is exhaustive and always right",
     "seen": "12-11 an arm rule written from the microwave was wrong on the fridge; the arm x angle scan takes "
             "seconds and settled both"},
    {"family": "any", "id": "escalate_out_of_knobs",
     "when": "a simulation failure whose cause is outside the knobs at hand",
     "do": "stop and hand it up with the evidence, do not spend more rounds",
     "why": "retuning the wrong knob cannot succeed, however many rounds it gets",
     "seen": "12-11 the repair agent spent nine rounds of ten minutes on grasp knobs while the door was never "
             "opening at all"},
    {"family": "any", "id": "discriminating_test",
     "when": "two hypotheses explain the same failure",
     "do": "change one judged threshold or one setting so the outcomes differ, and run that",
     "why": "it ends the argument in one round instead of several",
     "seen": "12-12 lowering the judged open angle to 5 deg proved the fridge door never moved at all; unpinning "
             "proved the gripper never held the bar, because a held bar would have dragged the body"},
    {"family": "any", "id": "log_the_state_you_blame",
     "when": "you are about to blame a step for changing the world",
     "do": "log the quantity on EVERY waypoint, drives included, before you draw the conclusion",
     "why": "a quantity logged only on the steps you suspect will always incriminate one of them",
     "seen": "12-12 the door's angle was recorded on arm waypoints only, so three rounds blamed the fold back to "
             "home; logging it on drives too showed the door was already at its stop when that fold began - the "
             "drive before it, carried out with the arm still stretched over the table, had swept it"},
    {"family": "any", "id": "a_position_lead_is_the_force",
     "when": "a closed loop paces a position-controlled arm against something it must move",
     "do": "size the lead by the force needed, not by what looks safe; it is the only force knob there is",
     "why": "the controller pushes in proportion to the tracking error you allow it",
     "seen": "12-12 a 3 deg lead (1.8 cm at the handle radius) left the fingertips resting on the door: a whole "
             "sweep moved it 0.4 deg, against a hinge that needs 1.5 N.m to break away"},
    {"family": "any", "id": "offsets_are_angles_too",
     "when": "pacing along an arc whose points are offset off the surface they push",
     "do": "convert the offset into an angle about the pivot and subtract it before measuring the lead",
     "why": "the offset already spends part of the lead",
     "seen": "12-12 the fingertips ride 4.95 cm clear of the leaf, which is 8.3 deg at the handle radius; an 8 deg "
             "lead added to the arc angle cancelled against it and the hand stopped 0.3 deg off the door"},
    {"family": "any", "id": "measure_each_half",
     "when": "a compound action (open and shut, pick and place)",
     "do": "time and test the halves separately - they can want opposite strategies",
     "why": "one strategy for both is a coincidence, not a design",
     "seen": "12-12 a handle arc opens in 20 s but fights you shut; a fingertip push shuts cleanly but takes "
             "308 s to open"},
    {"family": "any", "id": "read_the_metric",
     "when": "a diagnosis quotes a number",
     "do": "check what it measures before acting on it",
     "why": "a plausible number pointed at the wrong cause costs a day",
     "seen": "12-11 'the body moved 0.12 m' was the bounding box of the opening door, not the body sliding"},
    {"family": "any", "id": "ship_the_code_you_ran",
     "when": "running on a simulation host",
     "do": "the batch snapshots git HEAD; uncommitted work needs BMKGEN_SNAPSHOT_PATCHES, or commit it",
     "why": "otherwise the host silently runs the old code",
     "seen": "12-10 the first accept ran without the new primitive and failed on it"},
    {"family": "any", "id": "stale_control_sockets",
     "when": "devbox workers sit in 'starting' and ssh hangs",
     "do": "move ~/.ssh/cm-dev@<ip>-22 aside (do not kill it - other sessions share it) and retry",
     "why": "a dead multiplexed master blocks every new session",
     "seen": "12-10 three acceptances sat an hour with no run dirs on the host"},
    {"family": "any", "id": "count_do_not_guess_thresholds",
     "when": "deciding when a tool or an agent is worth running",
     "do": "log per BMK: first round passed, rounds used, the margins the offline checks gave, which grasp; set "
           "the threshold from those rows (bmkgen probe stats)",
     "why": "difficulty guessed up front is wrong in both directions",
     "seen": "12-11 radial clearance separated successes (1.2-3.8 cm) from failures (0.15-0.34 cm); rim thickness "
             "had no signal at all"},

    # ---------------------------------------------------------------- hinged doors
    {"family": "hinge", "id": "pin_the_body",
     "when": "any hinged container",
     "do": "pin it (bind.fix_art, on by default; bind.fix_kg raises the root mass, 1200 kg by default)",
     "why": "a door cannot be worked at all if operating it pushes the body away",
     "seen": "12-10 the door push shoved a 12.9 kg microwave 0.21 m; 12-12 shutting it still shoved it 0.15 m at "
             "a 200 kg pin"},
    {"family": "hinge", "id": "open_by_handle_shut_by_push",
     "when": "the door has a pull bar (door-check: grip_d > 0)",
     "do": "open with one handle arc, shut with a fingertip push (push_open false + close_push true, the default)",
     "why": "that is how a person works a microwave - pull it open, push it shut",
     "seen": "12-12 the arc opened in 20 s and never failed; a push open took 308 s; re-grasping the handle on "
             "the OPEN door to shut it fought the door (tracking error 0.39) and spent the episode"},
    {"family": "hinge", "id": "no_bar_no_task",
     "when": "door-check reports grip_d 0",
     "do": "drop the asset, do not tune anything",
     "why": "a parallel gripper has nothing to hold on a flat panel",
     "seen": "12-11/12 the mini fridge never moved its door; unpinned, the compact fridge's body was not dragged "
             "either, so its bar was never held"},
    {"family": "hinge", "id": "rigid_arc_limit",
     "when": "choosing the opening angle",
     "do": "scan arms x angles (layout-check) and take the largest angle that has stances; about 60 deg is the "
           "ceiling on the G2",
     "why": "a rigid arc past that leaves the wrist no solution",
     "seen": "12-11/12 85 and 70 deg had an empty card on both fridges and the microwave; 45 deg gave 4-11"},
    {"family": "hinge", "id": "measure_the_arm",
     "when": "choosing which arm works the door",
     "do": "scan both - never derive it from which side the hinge is on",
     "why": "the right answer flips between assets",
     "seen": "12-11 the microwave wanted the arm opposite the hinge, the fridge the one on the hinge side"},
    {"family": "hinge", "id": "item_beyond_the_hinge",
     "when": "placing the item on the surface",
     "do": "past the hinge, outside the door's swept circle, within reach of the loading stance",
     "why": "the door sweeps the whole quadrant in front of its free edge",
     "seen": "12-12 on the cupboard 22 stances opened the door and reached the goal, none reached the item until "
             "it moved beyond the hinge"},
    {"family": "hinge", "id": "goal_near_the_mouth",
     "when": "choosing where inside the cavity the item goes",
     "do": "just inside the mouth, not the middle of the cavity",
     "why": "the middle of a deep cavity is outside the arm's reach band",
     "seen": "12-11 a goal 0.77 m from the robot against a 0.70 m band"},
    {"family": "hinge", "id": "tuck_before_you_drive",
     "when": "the robot drives anywhere while a door it opened is still open",
     "do": "fold the arm in first, and check that fold against the leaf",
     "why": "an arm carried out over the work surface sweeps a far bigger volume than the base does",
     "seen": "12-12 driving from the load stance back to the door with the arm still stretched out swept the "
             "microwave door from 41 deg to its 105 deg stop; folding first left it at 35.6 deg and the close "
             "then worked"},
    {"family": "hinge", "id": "a_door_at_its_stop_is_out_of_reach",
     "when": "anything may knock the open leaf further open",
     "do": "treat the leaf as a keep-out wedge over [0, planned angle] for every arm route while it is open",
     "why": "the arm can reach the door over a narrow band of angles; past it the task is simply unfinishable",
     "seen": "12-12 this microwave's reach scan had 4 stances at 45 deg and none at 60, 70 or 85; once the door "
             "reached its 105 deg stop the closing step had nothing it could touch, five rounds running"},
    {"family": "hinge", "id": "the_door_is_not_where_you_planned",
     "when": "any step after the open that depends on the door's angle",
     "do": "read the joint at run time; plan the arc from the limit side and pace it against the reading",
     "why": "a rigid handle arc slips, and by a different amount every run",
     "seen": "12-12 the same plan opened this door to 30.8, 35.6, 37.9, 39.6, 40.9, 42.2 and 43.6 deg; the judged "
             "open angle has to sit under the lowest of those, and the closing sweep has to find the leaf itself"},
    {"family": "hinge", "id": "two_stances",
     "when": "no single stance both swings the door and reaches the cavity",
     "do": "let the robot step: open from the door stance, load from a second one",
     "why": "the standoff an arc needs and the reach a cavity needs do not overlap on a 1.0 x 0.6 m table",
     "seen": "12-11 every single-stance layout failed on one or the other, on the microwave and both fridges"},
    {"family": "hinge", "id": "top_grasp_fits",
     "when": "the cavity is low",
     "do": "take a short item from above (side_grasp false); a level side grasp only as a last resort",
     "why": "a level side grasp shoves a free-standing item over before the fingers close",
     "seen": "12-11 a 13.5 cm bottle moved 0.26 m at the grip in a 0.19 m cavity; a 6.2 cm cup goes in from above"},
    {"family": "hinge", "id": "long_episode",
     "when": "two stances plus a closing move",
     "do": "give the task at least 660 s",
     "why": "the robot walks the gap twice and works the door twice",
     "seen": "12-12 the close began at 420 s and the episode ended on top of it, every earlier checkpoint met"},
    {"family": "hinge", "id": "watch_the_right_joint",
     "when": "the asset has more than one door",
     "do": "check that the judged joint ($art.door = the first movable joint in USD order) is the one worked",
     "why": "the judge will happily watch a door nobody touches",
     "seen": "12-12 the compact fridge has a fridge and a freezer door; USD order put the right one first, but "
             "nothing guaranteed it"},
    {"family": "hinge", "id": "asset_can_be_unstable",
     "when": "physics fails before the task even starts",
     "do": "look for NaN joints in s7 and tiny colliders in the asset before blaming the design",
     "why": "millimetre-scale collision parts blow articulations up",
     "seen": "12-12 the oak cupboard went NaN pinned and unpinned alike; its colliders include 3-5 mm shelf pins, "
             "hanger hooks and wall bearings"},
    {"family": "hinge", "id": "hinge_stiffness_is_calibrated",
     "when": "tempted to soften a hinge so the door opens more easily",
     "do": "do not - s1b calibrated it, and 'too light' is one of its tests",
     "why": "a sealed fridge door that opens at 4 N is wrong, and the grasp is what has to change",
     "seen": "12-12 lowering the fridge hinge to 1.5 N*m failed the door-force test; it needs 8 N at the handle"},
    {"family": "hinge", "id": "origin_is_not_the_centre",
     "when": "placing a container on a surface",
     "do": "read lo/hi from the asset - the origin can be at its back face - and keep 4-6 cm from the edge plus a "
           "6 cm gap to the item",
     "why": "an overhang fails the placement check with no useful message",
     "seen": "12-12 the cupboard hung over the table edge twice before its origin was read"},

    # ---------------------------------------------------------------- 12-13: a day lost to silent failures
    {"family": "any", "id": "failure_carries_numbers",
     "when": "a check rejects a layout, a stance or a placement",
     "do": "report the value it reached, the threshold it needed and where, not the name of the bucket",
     "why": "a bucket name cannot tell 'two centimetres short' from 'standing inside the table', and those "
            "need opposite fixes, so every diagnosis becomes a guess-and-rerun loop",
     "seen": "12-13 [('clearance', 80)] cost four open_deg probes and a push_open probe, hours, all negative; "
             "printing 'best -0.237 m at (-0.77,-3.54,+90 deg)' settled it in a minute, and the cupboard then "
             "went 0/60 to 1/1 in four one-shot steps"},
    {"family": "hinge", "id": "an_open_door_is_an_obstacle",
     "when": "any motion between opening a door and closing it: arm home, the drive between stances, the retreat "
             "after the item is released",
     "do": "plan it against the leaf's swept wedge, and if no route clears it, reject the layout",
     "why": "the robot knocks the door to its stop, and the close sweep then pushes at the planned angle with "
            "the leaf far outside its arc - 2500 s of episode time without ever touching the door",
     "seen": "12-13 L2 arm_home 44 -> 76 deg, drive 76 -> 106 (its stop), close 62 calls at 0 movement; L1 "
             "arm_home 36.7 -> 61.7; after the fold was fixed the retreat still took L1 from 37.6 to 20.0"},
    {"family": "any", "id": "no_silent_geometric_fallback",
     "when": "a geometric route, surface or anchor cannot be computed",
     "do": "raise, or at least print why; never return an empty keep-out, a zero height or a straight-line path",
     "why": "the stage then reports ok and the damage shows up a sim run later, attributed to something else",
     "seen": "12-13 three in one day: arm_home folded through the leaf after 'no route clears the open door'; "
             "surface lookup by name defaulted top_z to 0.0; the nav leaf returned [] because the hinge read "
             "came back None, so the legs were flagged past_open_door and planned exactly as before"},
    {"family": "any", "id": "asset_frame_is_not_world",
     "when": "using an asset's handle, front, approach or hinge from a card or a target",
     "do": "rotate it by the placement yaw first; check the result against the robot's side of the asset",
     "why": "a yaw of 180 flips it exactly, which looks like a working computation and silently mirrors the "
            "geometry onto the free side",
     "seen": "12-13 the open-leaf wedge was built on the wrong side of the microwave: the path was byte-identical "
             "to the unblocked one and the drive still shoved the door from 43 to 9.8 deg"},
    {"family": "any", "id": "print_the_numbers_before_the_next_sim",
     "when": "a geometric change does not produce the effect it should",
     "do": "dump the computed quantities next to the layout's own poses and read them; do not spend another "
           "sim run on it",
     "why": "a sim run is 15 minutes and reports a symptom; the numbers are seconds and report the cause",
     "seen": "12-13 the mirrored wedge was found by printing hinge, handle, outward normal and the path points "
             "against the asset pose, after two sim rounds had only shown 'still fails'"},
    {"family": "any", "id": "never_default_a_lookup_miss",
     "when": "a name lookup fails (a surface, an asset, a joint)",
     "do": "say so loudly and stop; never fall back to a neutral-looking number",
     "why": "a plausible default turns a configuration error into a physics mystery somewhere else",
     "seen": "12-13 the accept preflight fell back to top_z 0.0 on a surface-name miss - the asset on the floor - "
             "and then reported 0 stances at every arm and angle while blaming the handle"},
    {"family": "any", "id": "bind_surfaces_by_hint",
     "when": "a task names a surface",
     "do": "carry bind.surface_hints (top_z + xy) as well as the name",
     "why": "s2 names surfaces with the LLM, so the same scene is S01 when it is down and center_table when it "
            "answers: a cached project and a fresh one then disagree",
     "seen": "12-13 two microwave layouts died on it, one of them only after its s2 cache was cleared"},
    {"family": "any", "id": "own_your_scene_meta",
     "when": "a new scene, or a scene stripped down to one surface",
     "do": "let s2 compute scene_meta; never point provided.scene_meta at another project's file",
     "why": "the nav grid is built from it, so a borrowed walkable region rejects stances that the geometry allows",
     "seen": "12-13 a bare tabletop with a borrowed meta rejected 58 of 60 stances as clearance while the surface "
             "polygon and the scene cloud were identical to the passing project's; deleting the line passed"},
    {"family": "any", "id": "read_the_joints_at_t0",
     "when": "s7 fails, or an articulated asset is used for the first time",
     "do": "read joints_deg in the s7 json; NaN at t=0 means the articulation is broken - drop the asset",
     "why": "door-check validates geometry only, so a dead articulation passes every cheap check",
     "seen": "12-13 the oak cupboard read NaN on door/j1/joint0/joint1 and flung the cup 531 m; the same asset's "
             "door had refused to turn on 12-12 and was being debugged as a planning problem"},
    {"family": "any", "id": "instruction_text_is_input",
     "when": "a BMK is about to be delivered",
     "do": "read the zh and en instruction strings against the asset actually used",
     "why": "the instruction is what the model is given: a wrong noun is a different task",
     "seen": "12-13 three microwave layouts carried 'Open the fridge', copied from the fridge template"},
    {"family": "any", "id": "do_not_reorder_what_passes",
     "when": "changing how candidates are enumerated or ordered",
     "do": "gate it off by default and re-run every BMK that already passes",
     "why": "the stance search keeps several winners and the sampler draws one, so a passing BMK is not pinned to "
            "the stance it passed with and any reordering can silently move it",
     "seen": "12-13 spreading the door stances over the distance bands flipped the microwave L1 from closed at "
             "282 s to not_closed + body_moved"},
    {"family": "hinge", "id": "one_sided_stance_box_is_orientation",
     "when": "every candidate stance shares a coordinate or sits on one side of the surface",
     "do": "fix the asset yaw (its front normal), do not touch any task knob",
     "why": "the stances are generated from the door normal, so a reversed asset puts them all where nobody can "
            "stand, and no angle or push setting can move them",
     "seen": "12-13 the mini fridge at yaw 180 put all 80 stances at y -3.54, the far side of the table, best "
             "clearance -0.177 m; at yaw 0 they moved to the robot's side and -0.042 m"},
    {"family": "hinge", "id": "thin_bar_cannot_be_swung",
     "when": "the handle bar is thinner than about 0.02 m",
     "do": "set push_open true (short handle pull, fingertips the rest), not a full handle arc",
     "why": "the fingers hold a thin bar by friction alone and a full arc needs more than they can carry",
     "seen": "12-13 the two 0.016 m bars gave the preflight 0 stances at every arm and angle with push_open "
             "false; with it true both reached 1/1 in s5"},
    {"family": "hinge", "id": "tabletop_depth_budget",
     "when": "an appliance is to stand on a table",
     "do": "require table depth >= asset depth + the robot standoff (0.56 m band) before authoring the task, and "
            "asset height + table top within the robot's working height",
     "why": "otherwise the only stances that reach the handle are inside the table footprint",
     "seen": "12-13 a 0.394 m mini fridge on a 0.6 m table left the robot 4 cm inside the table whatever the "
             "yaw; a 0.86 m fridge on a 0.766 m table puts its top at 1.63 m, over the G2's shoulder"},
]


FAMILY_BY_TEMPLATE = {"art_put_close": "hinge", "art_open": "hinge", "cooler_pick": "hinge"}


def family_of(template: Optional[str]) -> Optional[str]:
    """which family's rules apply to a task template (unknown template -> the general rules only)"""
    return FAMILY_BY_TEMPLATE.get(template or "")


def text(family: Optional[str] = None, ids: Optional[List[str]] = None) -> str:
    """the playbook as prose, for an agent prompt or the console. family: also includes the 'any' rules."""
    out = []
    for r in RULES:
        if ids and r["id"] not in ids:
            continue
        if family != "all" and r["family"] not in ((family, "any") if family else ("any",)):
            continue   # no family: the general rules only, so an unrelated family is not given door advice
        out.append(f"- [{r['family']}] {r['id']}: when {r['when']}, {r['do']}. {r['why']} (seen: {r['seen']})")
    return "\n".join(out)


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="bmkgen playbook",
                                 description="what building these benchmarks has taught us, with the runs behind it")
    ap.add_argument("--family", help="hinge, ... ('any' rules are always included)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.json:
        rules = [r for r in RULES if not a.family or r["family"] in (a.family, "any")]   # --json: family or all
        print(json.dumps(rules, indent=1, ensure_ascii=False))
    else:
        print(text(a.family or "all"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
