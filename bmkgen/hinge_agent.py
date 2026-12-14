"""`bmkgen hinge-plan <project>`: let an agent propose whole designs for an open -> put in -> close task, and
score each one with the cheap checks.

Where the agent earns its keep, from 12-10/11: not in picking the arm or the opening angle - those are swept in
seconds and a rule for them was wrong on one of the two assets I tried it on - but in reading the evidence across
geometry, physics and the failure, and saying what to change next. That is the loop a person runs by hand:
look at the card, pick a combination, check it, try the next. The checks take seconds, so the agent can propose
five complete designs and have them scored before a single simulation round would have finished.

Evidence in: the admissibility card of the container (door_card), the arm x angle scan and reach of the current
design (layout_check), the item's size, the surface it all stands on, the bind as it is now.
Out: candidate designs as s5_doctor "design" patches (arm, open_deg, pull_deg, push_open, side_grasp, and deltas
on the container / item / goal), validated against the knob catalogue, each scored by re-running layout_check on
a copy of the project.

The agent never edits code and never decides anything by itself: every candidate it proposes is judged by the
same checks, and the ranked list is what comes out.
"""
from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Callable, List, Optional

SYSTEM = """You design layouts for a robot benchmark: a mobile two-arm robot opens a hinged container on a
table, puts an item inside, and closes it again. A design is a small set of knobs; cheap geometric checks score
each one in seconds, so propose several that differ in kind, not in decimals.

If last_sim is there, it is how the reference solution failed in simulation on this very design - aim at that
first. "joint_never_moved" means the door never turned: the handle grasp did not hold, or nothing could pull it.

What working these doors has already taught us (PLAYBOOK below) holds unless this layout contradicts it - say
so if it does, and say which measurement you are going against.

What the checks already know (do not re-derive it, use it):
 - the arm x opening-angle scan says how many stances can swing the door for each combination. Zero everywhere
   usually means the handle cannot be pulled at all, or the arc is too wide for the wrist.
 - a rigid handle arc past about 60 degrees has no solution on this robot. push_open true pulls the door part
   way and pushes the rest with the fingertips, which lets the robot stand closer.
 - the cavity headroom decides the grasp: a hand needs about 0.14 m above a top-grasped item; below that only a
   level side grasp fits, and that shoves a free-standing item over.
 - the goal belongs near the mouth of the cavity: its middle is often outside the arm's reach band.
 - the item must stand clear of the door sweep, and within reach of the stance that loads the container.

Answer with JSON only: a diagnosis of what limits this design, and candidates, each a patch of catalogue knobs
with one sentence saying which limit it attacks. Do not repeat the current design."""

SCHEMA = {"type": "object", "required": ["diagnosis", "candidates"],
          "properties": {
              "diagnosis": {"type": "string"},
              "candidates": {"type": "array", "items": {
                  "type": "object", "required": ["name", "why", "patch"],
                  "properties": {"name": {"type": "string"}, "why": {"type": "string"},
                                 "patch": {"type": "string",
                                           "description": 'JSON object {"design": {knob: value}} with knobs from '
                                                          'the catalogue only'}}}}}}


def evidence(project: str, task: Optional[str] = None) -> dict:
    from . import door_card, layout_check, s5_doctor
    import yaml
    proj = yaml.safe_load(Path(project).read_text()) or {}
    caps = (proj.get("tasks") or {}).get("capability") or []
    cap = next((c for c in caps if task is None or c.get("id") == task), None)
    if cap is None:
        raise ValueError(f"{project}: no capability task {task or ''}")
    b = cap.get("bind") or {}
    by_id = {a.get("id"): a.get("path") for a in (proj.get("assets") or [])}
    ev = {"task": cap.get("id"), "template": cap.get("template"), "bind": b,
          "arm": (proj.get("robot") or {}).get("arm"), "surface": cap.get("src")}
    art = by_id.get(b.get("art"))
    if art and Path(art).exists():
        try:
            ev["container"] = door_card.check(art, b.get("joint"))
        except Exception as e:  # noqa: BLE001 - evidence is best effort
            ev["container"] = {"error": f"{type(e).__name__}: {e}"}
    obj = by_id.get(b.get("obj"))
    if obj and Path(obj).exists():
        try:
            from pxr import Usd, UsdGeom
            st = Usd.Stage.Open(obj)
            r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(
                st.GetDefaultPrim()).ComputeAlignedRange()
            ev["item_size_m"] = [round(float(r.GetMax()[i] - r.GetMin()[i]), 4) for i in range(3)]
        except Exception:  # noqa: BLE001
            pass
    try:
        ev["layout_check"] = layout_check.check(project, cap.get("id"))
    except Exception as e:  # noqa: BLE001
        ev["layout_check"] = {"error": f"{type(e).__name__}: {e}"}
    ev["catalogue"] = s5_doctor.knob_catalogue(proj, cap.get("id"), allow_quality=False).get("design", {})
    ev["last_sim"] = _last_sim(project, cap.get("id"))
    return ev


def _last_sim(project: str, task: str) -> dict:
    """how the last reference-solution run failed: the doctor's classification and the segments it executed"""
    from .pipeline import Project
    try:
        out = Path(Project.load(project).out)
    except Exception:  # noqa: BLE001
        return {}
    d = out / "artifacts" / "exec_doctor" / task
    if not d.exists():
        return {}
    best = {}
    for lay in sorted(d.iterdir()):
        f = lay / "evidence.json"
        if not f.is_dir() and f.exists():
            try:
                ev = json.loads(f.read_text())
            except ValueError:
                continue
            segs = None

            def find(o):
                nonlocal segs
                if isinstance(o, dict):
                    if "segments" in o:
                        segs = o["segments"]
                    for v in o.values():
                        find(v)
                elif isinstance(o, list):
                    for v in o:
                        find(v)
            find(ev.get("evidence") or {})
            best = {"layout": lay.name, "classification": ev.get("classification"),
                    "segments": [{k: sg.get(k) for k in ("name", "kind", "calls", "stalled", "last_jerr")}
                                 for sg in (segs or [])][:24]}
    return best


def score(project: str, task: str, patch: dict) -> dict:
    """apply a candidate to a copy of the project and run the cheap design check on it"""
    from . import layout_check, s5_doctor
    import yaml
    proj = yaml.safe_load(Path(project).read_text()) or {}
    p2 = s5_doctor.apply_patch(proj, task, patch)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", dir=str(Path(project).parent), delete=False) as fh:
        yaml.safe_dump(p2, fh, allow_unicode=True, sort_keys=False)
        tmp = fh.name
    try:
        r = layout_check.check(tmp, task)
    except Exception as e:  # noqa: BLE001 - a candidate that cannot even be built scores zero
        r = {"verdict": "error", "why": [f"{type(e).__name__}: {e}"]}
    finally:
        Path(tmp).unlink(missing_ok=True)
    am = r.get("arm") or {}
    reach = r.get("reach_from_door_stances") or {}
    return {"verdict": r.get("verdict"), "door_stances": r.get("door_stances"),
            "reach_both": reach.get("both"), "best_arm": am.get("best"), "best_open_deg": am.get("best_open_deg"),
            "best_stances": am.get("best_stances"), "why": (r.get("why") or [])[:2]}


def rank(scored: List[dict]) -> List[dict]:
    def key(c):
        s = c["score"]
        return (s.get("verdict") == "ok", s.get("reach_both") or 0, s.get("door_stances") or 0)
    return sorted(scored, key=key, reverse=True)


def plan(project: str, task: Optional[str], ask: Callable, n: int = 5) -> dict:
    from . import s5_doctor
    import yaml
    ev = evidence(project, task)
    task = ev["task"]
    from . import playbook
    prompt = ("PLAYBOOK (measured on earlier hinge BMKs):\n" + playbook.text("hinge") + "\n\n"
              + "Current design and what the checks say about it:\n"
              + json.dumps(ev, indent=1, ensure_ascii=False, default=str)[:12000]
              + f"\n\nPropose up to {n} candidate designs.")
    ans = ask(SYSTEM, prompt, SCHEMA) or {}
    proj = yaml.safe_load(Path(project).read_text()) or {}
    cat = s5_doctor.knob_catalogue(proj, task, allow_quality=False)
    surfaces = [s.get("name") for s in ((proj.get("scene") or {}).get("surfaces") or [])]
    out = {"task": task, "diagnosis": ans.get("diagnosis", ""), "candidates": []}
    for c in (ans.get("candidates") or [])[:n]:
        try:
            raw = json.loads(c.get("patch") or "{}")
        except ValueError:
            continue
        clean, dropped = s5_doctor.validate(raw, cat, surfaces)
        if not clean:
            out["candidates"].append({"name": c.get("name"), "why": c.get("why"), "patch": raw,
                                      "score": {"verdict": "invalid", "why": dropped[:2]}})
            continue
        out["candidates"].append({"name": c.get("name"), "why": c.get("why"), "patch": clean,
                                  "dropped": dropped, "score": score(project, task, clean)})
    out["candidates"] = rank(out["candidates"])
    return out


def main(argv=None):
    import argparse
    from .llm import LLM, settings
    import yaml
    ap = argparse.ArgumentParser(prog="bmkgen hinge-plan",
                                 description="agent-proposed designs for an open -> put in -> close task, scored "
                                             "by the cheap geometric checks")
    ap.add_argument("project")
    ap.add_argument("--task")
    ap.add_argument("-n", type=int, default=5, help="candidates to ask for")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", help="write the ranked candidates here (default <project out>/hinge_plan.json)")
    a = ap.parse_args(argv)
    proj = yaml.safe_load(Path(a.project).read_text()) or {}
    ls = settings(proj.get("llm") or {})
    from .pipeline import Project
    out_dir = Path(Project.load(a.project).out)
    llm = LLM(out_dir / "artifacts" / "hinge_plan" / "llm_cache", enabled=True, model=ls["model"],
              effort=ls.get("effort", "high"), backend=ls["backend"],
              oauth_token_file=ls.get("oauth_token_file", ""), fallback_models=ls["fallback_models"],
              gcp=(proj.get("llm") or {}).get("gcp"), openai=ls.get("openai"),
              **{k: ls[k] for k in ("max_concurrent", "call_timeout_s", "attempts", "hedge_s", "thinking")
                 if k in ls})
    res = plan(a.project, a.task, lambda s, p, sch: llm.ask(s, p, schema=sch, tag="hinge_plan", max_tokens=16000), a.n)
    dest = Path(a.out) if a.out else out_dir / "hinge_plan.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    if a.json:
        print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
        return 0
    print(f"{res['task']}: {res['diagnosis'][:400]}")
    for c in res["candidates"]:
        s = c["score"]
        print(f"  [{s.get('verdict')}] {c.get('name')}: stances {s.get('door_stances')} "
              f"reach_both {s.get('reach_both')}  patch {json.dumps(c['patch'].get('design', c['patch']), ensure_ascii=False)}")
        print(f"      {str(c.get('why'))[:160]}")
        for w in (s.get("why") or []):
            print(f"      - {w[:150]}")
    print(f"[hinge-plan] {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
