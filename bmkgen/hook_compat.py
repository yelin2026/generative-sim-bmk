"""Runtime fixes for evaluate_sim_bmk mirrors older than the fix in that repository (the evaluation repository is the
reference; these only apply when its hook lacks them, e.g. the genie version export's bmk mirror).

held latch (evaluate_sim_bmk 4128911 latch_held, 12-06): the judge hook's "really grasped" set (two opposed contact
normals) flickers while a closed gripper holds an object steadily: PhysX reports only one finger's normal for a frame
(side grasp around a round glass). holding drops for a frame and the card tags lost:grasp / dropped_source (LIQ-1:
the glass stayed 0.9 cm from the gripper centre, held changed 20 times). Latched: closed + still touching keeps it.
"""
from __future__ import annotations


def latch_held(prev, closed, contacts, held):
    if held is None:
        return None
    if not closed:
        return set(held)
    touching = set()
    for c in contacts or ():
        c = c if isinstance(c, str) else str(c)
        touching.add(c)
        touching.add(c.split(".", 1)[0])
    return {o for o in prev if o in touching} | set(held)


def install() -> bool:
    """wrap StateReader.read when the hook has no latch_held; returns True when the wrapper is on"""
    from bmk.adapters import geniesim_hook as gh
    if hasattr(gh, "latch_held"):
        return False                       # the evaluation repository latches itself
    read0 = gh.StateReader.read
    if getattr(read0, "_bmkgen_latch", False):
        return True

    def read(self, *a, **k):
        s = read0(self, *a, **k)
        lat = self.__dict__.setdefault("_bmkgen_held_latch", {})
        for side, g in (s.grippers or {}).items():
            if getattr(g, "held", None) is None:
                continue
            g.held = latch_held(lat.get(side, set()), g.closed, g.contacts, g.held)
            lat[side] = set(g.held)
        return s
    read._bmkgen_latch = True
    gh.StateReader.read = read
    print("[bmkgen] judge hook: held latch on (bmkgen/hook_compat.py; old bmk mirror)", flush=True)
    return True
