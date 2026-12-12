"""What working a hinged door on this robot has taught us, written down so the next one does not re-learn it.

Every rule here was measured, and each carries the measurement that produced it. They are used three ways:
  * as defaults, where the rule has no downside (a hinged container is always pinned; a door is opened by its
    handle and shut with the fingertips),
  * as the prior the planning agent is given (bmkgen/hinge_agent.py), so its candidates start from what is known,
  * as the explanations the checks print (bmkgen/door_card.py, bmkgen/layout_check.py).

Add a rule only with the run that showed it. A rule that was never measured belongs in a comment, not here.
"""
from __future__ import annotations

from typing import List

RULES: List[dict] = [
    {"id": "pin_the_body",
     "when": "any hinged container",
     "do": "pin it (bind.fix_art, on by default; bind.fix_kg to raise the root mass, 1200 kg by default)",
     "why": "a door cannot be worked at all if operating it pushes the body away",
     "seen": "12-10 the door push shoved a 12.9 kg microwave 0.21 m; 12-12 shutting the door still shoved it "
             "0.15 m at a 200 kg pin"},
    {"id": "open_by_handle_shut_by_push",
     "when": "the door has a pull bar (door-check: grip_d > 0)",
     "do": "open with one handle arc, shut with a fingertip push (bind.push_open false + bind.close_push true)",
     "why": "that is also how a person works a microwave - pull it open, push it shut",
     "seen": "12-12 one handle arc opened in 20 s and never failed; a fingertip push open took 308 s and left no "
             "episode for the rest; re-grasping the handle on the OPEN door fought it (tracking error 0.39), "
             "shoved the body and spent the episode"},
    {"id": "no_bar_no_task",
     "when": "door-check reports grip_d 0",
     "do": "drop the asset, do not tune anything",
     "why": "a parallel gripper has nothing to hold on a flat panel",
     "seen": "12-11/12 the mini fridge never moved its door; unpinned, the compact fridge's body was not even "
             "dragged, so the bar was never held"},
    {"id": "rigid_arc_limit",
     "when": "choosing the opening angle",
     "do": "scan arms x angles (bmkgen layout-check) and take the largest angle with stances; expect about 60 deg "
           "to be the ceiling on the G2",
     "why": "a rigid handle arc past that leaves the wrist no solution, and the scan is seconds",
     "seen": "12-11/12 85 and 70 deg had an empty card on both fridges and the microwave; 45 deg gave 4-11 stances"},
    {"id": "measure_the_arm",
     "when": "choosing which arm works the door",
     "do": "scan both (layout-check) - never derive it from which side the hinge is on",
     "why": "the right answer flips between assets",
     "seen": "12-11 the microwave wanted the arm opposite the hinge, the fridge the one on the hinge side; a rule "
             "written from the first was wrong on the second"},
    {"id": "item_beyond_the_hinge",
     "when": "placing the item on the surface",
     "do": "put it past the hinge, outside the door's swept circle, and within reach of the loading stance",
     "why": "the door sweeps the whole quadrant in front of the free edge",
     "seen": "12-12 on the cupboard 22 stances could open the door and reach the goal and none could reach the "
             "item until it moved beyond the hinge"},
    {"id": "goal_near_the_mouth",
     "when": "choosing where inside the cavity the item goes",
     "do": "put the goal just inside the mouth, not at the middle of the cavity",
     "why": "the middle of a 0.4 m deep cavity is outside the arm's reach band",
     "seen": "12-11 the mini fridge goal sat 0.77 m from the robot against a 0.70 m band"},
    {"id": "two_stances",
     "when": "no single stance both swings the door and reaches the cavity",
     "do": "let the robot step: the template opens from the door stance and loads from a second one",
     "why": "the standoff an arc needs and the reach a cavity needs do not overlap on a 1.0 x 0.6 m table",
     "seen": "12-11 every single-stance layout failed on one or the other, for the microwave and both fridges"},
    {"id": "top_grasp_fits",
     "when": "the cavity is low",
     "do": "take a short item from above (bind.side_grasp false); a level side grasp only as a last resort",
     "why": "a level side grasp shoves a free-standing item over before the fingers close",
     "seen": "12-11 a 13.5 cm bottle moved 0.26 m at the grip in a 0.19 m microwave cavity; the 6.2 cm cup is "
             "taken from above in the same cavity"},
    {"id": "long_episode",
     "when": "two stances plus a closing move",
     "do": "give the task at least 660 s",
     "why": "the robot walks the gap twice and works the door twice",
     "seen": "12-12 the close began at 420 s and the episode ended on top of it, every earlier checkpoint met"},
    {"id": "check_before_simulating",
     "when": "a new container or a new layout",
     "do": "run `bmkgen door-check <usd>` and `bmkgen layout-check <project>` first",
     "why": "they answer in seconds what a simulation round answers in ten minutes",
     "seen": "12-10/11 three dead ends (no handle, cavity too low, no feasible stance) each cost sim rounds and "
             "are each a one-line answer from the checks"},
]


def text(ids: List[str] | None = None) -> str:
    """the playbook as prose, for an agent prompt or the console"""
    out = []
    for r in RULES:
        if ids and r["id"] not in ids:
            continue
        out.append(f"- {r['id']}: when {r['when']}, {r['do']}. {r['why']} (seen: {r['seen']})")
    return "\n".join(out)


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="bmkgen playbook",
                                 description="what working a hinged door on this robot has taught us")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.json:
        print(json.dumps(RULES, indent=1, ensure_ascii=False))
    else:
        print(text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
