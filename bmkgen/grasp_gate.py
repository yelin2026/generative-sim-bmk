"""A task whose target object no grasp kind could hold is infeasible before a single episode runs.

s1b already closes the gripper on every candidate grasp of every asset and records whether it held. Nothing
upstream of the simulator read that: held_kinds was consumed only by exec_doctor, i.e. after an episode had
already failed. Of the 161 failed layouts on disk on 12-13, 68 failed for an asset-level reason and 24 of those
sat on an asset no kind ever held; three tasks lost 3, 3 and 7 layouts that way, each one ground through up to
repair.MAX_ROUNDS rounds of full oracle episodes (t_max every time, the failures do not stop early) before the
task was finally dropped for having no layouts left. The verdict was on disk before any of it.

No layout, oracle knob or repair round gives the gripper a grip that s1b showed it does not have, so s5 refuses
the task before it draws.

The gate is deliberately narrow, and the narrowness is measured, not guessed. It fires only when s1b tested at
least MIN_FAILED_KINDS kinds on the asset and EVERY one of them failed. Replaying it over the 159 tasks on disk
(tools/preflight_replay.py, 12-13) is what set that threshold:

    kinds tested and all failed >= 1   7 tasks refused, 2 of them dead, 5 FALSE POSITIVES
    kinds tested and all failed >= 2   1 task refused,  1 dead,         0 false positives
    kinds tested and all failed >= 3   nothing refused

One failed kind is not a verdict: s1b tested only "top" on the lotion, it failed, and five tasks holding that
lotion each went on to pass five layouts. An asset with a kind that held is kept too - 44 of the 68 asset-level
failures had one, and the doctor's rule_patch already switches to it (a pen that cannot be pinched lying down
can be grasped standing, so a redraw still fixes it). An asset s1b never tested is kept: silence is not a
verdict. The gate therefore catches 1 of the 32 tasks on disk that never produced a passing layout. It is worth
having because it is free and provably safe, not because it is the answer to those 32.

12-14, the same replay over all 534 tasks on disk (the 12-13 one read only projects one batch dir down, 166
tasks): 23 refused, 13 dead, 10 FALSE POSITIVES. The measuring jug and the screwdriver failed both kinds in s1b
and passed in the oracle; the very same screwdriver s1b data is dead in feas3_fine and passes in feas3_fine_grip,
where the fix was in the planner. So the verdict is a warning (bmkgen/preflight.py), not a gate.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


MIN_FAILED_KINDS = 2             # measured: at 1 the gate had 5 false positives, at 2 none (see the docstring)


def _jl(p: Path) -> Optional[dict]:
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def grasp_hold(art, asset_id: str) -> Optional[Dict[str, List[str]]]:
    """{"held": [kind...], "failed": [kind...]} from s1b, or None when s1b never grasp-tested this asset.

    Shape and kind resolution are exec_doctor.evidence's: tests.grasp_hold.grasps[i] carries the result, and the
    kind is its own or, failing that, the i-th candidate grasp's."""
    d = _jl(Path(art) / "s1b_physics" / f"{asset_id}.json")
    if not d:
        return None
    res = ((d.get("tests") or {}).get("grasp_hold") or {}).get("grasps")
    if not res:
        return None
    cand = d.get("grasps") or []
    held, failed = set(), set()
    for i, r in enumerate(res):
        kind = r.get("kind") or (cand[i] if i < len(cand) else {}).get("kind")
        if not kind:
            continue
        (held if r.get("pass") else failed).add(kind)
    if not held and not failed:
        return None                       # results with no kind we can name: no verdict
    return {"held": sorted(held), "failed": sorted(failed)}


def verdict(art, bindings: Dict[str, Any]) -> Optional[dict]:
    """why this task cannot be done with this gripper, or None to keep it.

    Every binding value that names an s1b-tested asset is checked, so a handover's second object or a bimanual
    task's two objects are covered without knowing which key holds them."""
    for key, aid in sorted((bindings or {}).items()):
        if not isinstance(aid, str) or not aid:
            continue
        gh = grasp_hold(art, aid)
        if gh is None or gh["held"] or len(gh["failed"]) < MIN_FAILED_KINDS:
            continue
        return {"asset_id": aid, "binding": key, "failed_kinds": gh["failed"],
                "why": f"s1b: no grasp kind held {aid} (tried {', '.join(gh['failed'])})"}
    return None
