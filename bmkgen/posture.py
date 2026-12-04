"""Human-like ("person could hold this") arm postures: planner filter, branch preference and trajectory check.

The oracle planner (primitives.expand / reach_check.HostPlanner) only knew hard limits: IK convergence, joint margin,
elbow keep-out of the torso. Many IK branches satisfy those and still move like no person would: the hand swung
over the head or half a metre behind the back on the way to a tote, the forearm crossed in front of the belly to the
other side, the elbow pushed up above the head while carrying, the forearm twisted 165 deg, an IK flip between two
2 cm waypoints. A BMK whose reference solution moves like that is a bad demonstration (the replay video looks wrong,
policies trained or judged against it learn the robot's quirks). Postures are measured from FK of the arm joints in
the TORSO frame (G2: body_link5 at the plan's waist state; x forward, y left, z up along the spine), so a waist
pitch does not count as "arm above the head".

Criteria (rules.POSTURE_RULES[robot]; None switches one off). margin > 0 = violation by that much:
  elbow_high   elbow above the shoulder by more than elbow_up_m + max(0, hand height above the shoulder)
               (G2 top grasps lift the elbow ~0.2 m above link2 by design - median of the existing BMKs - so the
               human "elbow below the shoulder" is relaxed to the outliers: elbow up near the head with the hand low)
  over_head    wrist / gripper centre above the shoulder by more than head_above_shoulder_m, unless the motion's
               own end points are up there (a top shelf): then up to over_head_slack_m above the higher end
  behind       wrist / gripper centre behind the torso: x < behind_x_m
  cross        gripper centre across the body midline: right hand at y > cross_m (left mirrored)
  elbow_flip   elbow above the shoulder-wrist line by more than elbow_flip_m AND pointing up-and-inward (angle from
               the outward horizontal > elbow_flip_deg; 90 = straight up)
  comfort      a joint outside its comfort range |q| <= limit (narrower than the hardware: G2 upper-arm / forearm
               rotations j3 / j5 have +-176 deg of travel no person has)
  jump         a joint changes more than jump_rad between two consecutive points of one trajectory (IK branch flip)

Thresholds: tools/posture_stats.py over the existing reference trajectories (docs/posture.md has the table).

Where it acts
  planner      primitives.Arm.march / interp and reach_check.HostPlanner.march / block approach: a posture violation
               kills the IK branch like a joint limit does ("posture: <criterion> ..." in the error); branches are
               ranked by joint distance + rules.POSTURE_BRANCH_W x soft_penalty (prefers lower elbows, hands in front)
  s5           plan_check / verify_expand: no branch survives because of it -> failure kind "posture" (layout
               resampled); verify_expand also checks the whole expanded trajectory (check_segments)
  s8           the joints the sim recorded (oracle_server step events "q") -> <layout>_summary.json "posture";
               bmkgen.accept lists the layouts that fail it
Switch off: env BMKGEN_POSTURE=0 (or rules.POSTURE_CHECK = False); per project: robot.posture: false, or a dict of
threshold overrides (genie_task.robot_cfg -> plan["posture"]).
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import rules

CRITERIA = ("elbow_high", "over_head", "behind", "cross", "elbow_flip", "comfort", "jump")


def enabled() -> bool:
    return bool(getattr(rules, "POSTURE_CHECK", True)) and os.environ.get("BMKGEN_POSTURE", "1") not in ("0", "false", "")


def plan_rules(plan_posture, robot: Optional[str] = None) -> Optional[dict]:
    """rule set for a plan: plan["posture"] (project robot.posture) = false -> None (off for this project), a dict ->
    overrides of the robot's thresholds (e.g. {cross_m: 0.25, comfort: {}}), absent -> the robot's rules. None also
    when the check is off globally (enabled())"""
    if not enabled() or plan_posture is False:
        return None
    return rules_for(robot, plan_posture if isinstance(plan_posture, dict) else None)


def rules_for(robot: Optional[str] = None, override: Optional[dict] = None) -> dict:
    """rule set of a robot id / ik_cfg path (family match: g2_crsb_90d, .../G2_crsB_90D/... -> g2)"""
    table = rules.POSTURE_RULES
    s = str(robot or "g2").lower()
    key = next((k for k in table if k in s), "g2")
    r = dict(table[key])
    r.update(override or {})
    return r


class Posture:
    """one arm of one robot with the waist pinned: FK in the torso frame and the per-frame criteria"""

    _URDF: Dict[str, object] = {}

    def __init__(self, urdf_path: str, side: str, body_state: Sequence[float], rules_: Optional[dict] = None):
        from . import kin
        self.side = "right" if str(side).lower().startswith("r") else "left"
        self.sgn = -1.0 if self.side == "right" else 1.0                 # outward = -y for the right arm
        self.R = rules_ or rules_for(urdf_path)
        s = self.side[0]
        if urdf_path not in self._URDF:
            self._URDF[urdf_path] = kin.URDF(urdf_path)
        ch = self._URDF[urdf_path].chain("base_link", self.R["ee_link"].format(s=s))
        self.ch = ch
        i = 6 if s == "r" else 2
        self.jn = [self.R["joints"].format(i=i, k=k, s=s) for k in range(1, 8)]
        self.arm_idx = np.array([ch.index[n] for n in self.jn])
        self.fixed = ch.q_default.copy()
        for n, v in zip(self.R["body_joints"], body_state):
            if n in ch.index:
                self.fixed[ch.index[n]] = float(v)
        self.lf = {k: ch.link_frame_index(v.format(s=s)) for k, v in self.R["links"].items()}
        self.torso = ch.link_frame_index(self.R["torso_link"])
        self.lo, self.hi = ch.lo[self.arm_idx], ch.hi[self.arm_idx]
        # torso pose in base_link and the shoulder in the torso frame do not depend on the arm joints
        P0 = self._frames(self.fixed[self.arm_idx][None])
        self.T_bt = P0["_torso"][0]
        self.T_tb = np.linalg.inv(self.T_bt)
        self.shoulder = P0["shoulder"][0]
        self.comfort = {int(k) - 1: float(v) for k, v in (self.R.get("comfort") or {}).items()}

    def _frames(self, Q7):
        Q = np.repeat(self.fixed[None], len(Q7), 0)
        Q[:, self.arm_idx] = Q7
        frames, ee = self.ch.fk_frames(Q)

        def T(fi):
            i, Tf = fi
            return (frames[:, i] @ Tf) if i >= 0 else np.broadcast_to(Tf, (len(Q), 4, 4))
        Tt = T(self.torso)
        Ti = np.linalg.inv(Tt)
        out = {k: (Ti @ T(fi))[:, :3, 3] for k, fi in self.lf.items()}
        out["hand"] = (Ti @ ee)[:, :3, 3]
        out["_torso"] = Tt
        return out

    def points(self, Q7) -> Dict[str, np.ndarray]:
        """(N, 7) arm joints -> {"shoulder", "elbow", "wrist", "hand"}: (N, 3) in the torso frame"""
        P = self._frames(np.atleast_2d(np.asarray(Q7, float)))
        P.pop("_torso")
        return P

    def up_of_base(self, p_base) -> np.ndarray:
        """height above the shoulder (torso frame) of base_link points (N, 3) - march end points"""
        p = np.atleast_2d(np.asarray(p_base, float))
        return (p @ self.T_tb[:3, :3].T + self.T_tb[:3, 3])[:, 2] - self.shoulder[2]

    def hand_up(self, Q7) -> np.ndarray:
        P = self.points(Q7)
        return np.maximum(P["wrist"][:, 2], P["hand"][:, 2]) - P["shoulder"][:, 2]

    def margins(self, Q7, ends_up=None) -> Dict[str, np.ndarray]:
        """per-frame margins of the static criteria (no jump), > 0 = violation. ends_up: (N,) or scalar height above
        the shoulder of the motion's end points (over_head exemption); None = the frame's own hand height"""
        R = self.R
        Q7 = np.atleast_2d(np.asarray(Q7, float))
        P = self.points(Q7)
        S, E, W, C = P["shoulder"], P["elbow"], P["wrist"], P["hand"]
        hu = np.maximum(W[:, 2], C[:, 2]) - S[:, 2]
        f = {}
        if R.get("elbow_up_m") is not None:
            f["elbow_high"] = (E[:, 2] - S[:, 2]) - (R["elbow_up_m"] + np.maximum(0.0, hu))
        if R.get("head_above_shoulder_m") is not None:
            eu = hu if ends_up is None else np.broadcast_to(np.asarray(ends_up, float), hu.shape)
            f["over_head"] = hu - np.maximum(R["head_above_shoulder_m"], eu + R.get("over_head_slack_m", 0.10))
        if R.get("behind_x_m") is not None:
            f["behind"] = R["behind_x_m"] - np.minimum(W[:, 0], C[:, 0])
        if R.get("cross_m") is not None:
            f["cross"] = -self.sgn * C[:, 1] - R["cross_m"]
        if R.get("elbow_flip_m") is not None:
            d = W - S
            t = np.clip(np.einsum("ij,ij->i", E - S, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-9), 0.0, 1.0)
            v = E - (S + d * t[:, None])
            ang = np.degrees(np.arctan2(v[:, 2], self.sgn * v[:, 1]))     # 0 outward, 90 up, 180 inward
            f["elbow_flip"] = np.where(ang > R.get("elbow_flip_deg", 120.0), v[:, 2] - R["elbow_flip_m"], -1.0)
        if self.comfort:
            f["comfort"] = np.max([np.abs(Q7[:, j]) - lim for j, lim in self.comfort.items()], axis=0)
        return f

    def violation(self, Q7, ends_up=None) -> Optional[str]:
        """None or 'posture: <criterion> +<margin> @<frame>' of the worst violated criterion"""
        f = self.margins(Q7, ends_up)
        worst = None
        for c, v in f.items():
            k = int(np.argmax(v))
            if v[k] > 0 and (worst is None or v[k] > worst[1]):
                worst = (c, float(v[k]), k)
        return None if worst is None else f"posture: {worst[0]} +{worst[1]:.3f} @{worst[2]}"

    def ok(self, Q7, ends_up=None) -> np.ndarray:
        f = self.margins(Q7, ends_up)
        n = len(np.atleast_2d(Q7))
        return np.all([v <= 0 for v in f.values()], axis=0) if f else np.ones(n, bool)

    def soft_penalty(self, Q7) -> np.ndarray:
        """(N,) branch-ranking penalty: how far a posture is from the preferred human one (0 = fine), in metres-ish:
        elbow above the shoulder beyond the hand by > 0.10, hand above the shoulder by > 0.20, hand behind x 0.0,
        across the midline by > 0.10, j3 / j5 beyond 2.6 rad (/ 2: rad -> m)"""
        Q7 = np.atleast_2d(np.asarray(Q7, float))
        P = self.points(Q7)
        S, E, W, C = P["shoulder"], P["elbow"], P["wrist"], P["hand"]
        hu = np.maximum(W[:, 2], C[:, 2]) - S[:, 2]
        pen = np.maximum(0.0, (E[:, 2] - S[:, 2]) - (0.10 + np.maximum(0.0, hu)))
        pen += np.maximum(0.0, hu - 0.20)
        pen += np.maximum(0.0, -np.minimum(W[:, 0], C[:, 0]))
        pen += np.maximum(0.0, -self.sgn * C[:, 1] - 0.10)
        for j in self.comfort:
            pen += np.maximum(0.0, np.abs(Q7[:, j]) - 2.6) / 2.0
        return pen


def jump_ok(q_prev, q_next, R: dict) -> np.ndarray:
    """rows: no joint changes more than jump_rad between two consecutive trajectory points"""
    if R.get("jump_rad") is None:
        return np.ones(len(np.atleast_2d(q_next)), bool)
    return np.abs(np.atleast_2d(q_next) - np.atleast_2d(q_prev)).max(axis=1) <= R["jump_rad"]


def check_segments(segments: List[dict], arms: Dict[str, Posture], jump: bool = True) -> dict:
    """whole-trajectory check. segments = [{"name", "traj": (n, 14)}] in execution order (primitives.expand jt
    steps / recorded joints); arms = {"left": Posture, "right": Posture} (absent sides are not checked). An arm that
    does not move in a segment is skipped there. over_head end points = the segment's first / last frame; jump also
    spans the boundary between consecutive segments.
    -> {"ok", "violations": {criterion: {"n", "worst", "seg", "k", "side"}}, "n_frames"}"""
    viol: Dict[str, dict] = {}
    n_frames, prev = 0, {}

    def add(c, v, seg, side):
        bad = v > 0
        if not bad.any():
            return
        k = int(np.argmax(v))
        d = viol.setdefault(c, {"n": 0, "worst": -np.inf})
        d["n"] += int(bad.sum())
        if v[k] > d["worst"]:
            d.update(worst=round(float(v[k]), 3), seg=seg, k=k, side=side)

    for si, seg in enumerate(segments):
        T = np.atleast_2d(np.asarray(seg["traj"], float))
        if not T.size or T.shape[1] < 14:
            continue
        for side, pa in arms.items():
            Q7 = T[:, 7:14] if side == "right" else T[:, 0:7]
            ref = prev.get(side, Q7[0])
            if np.abs(Q7 - ref).max() < 1e-6:
                prev[side] = Q7[-1]
                continue                                   # this arm holds still
            hu = pa.hand_up(Q7[[0, -1]])
            for c, v in pa.margins(Q7, ends_up=float(hu.max())).items():
                add(c, v, seg.get("name", si), side)
            if jump and pa.R.get("jump_rad") is not None:
                Qc = np.concatenate([ref[None], Q7])
                add("jump", np.abs(np.diff(Qc, axis=0)).max(axis=1) - pa.R["jump_rad"], seg.get("name", si), side)
            prev[side] = Q7[-1]
            n_frames += len(Q7)
    return {"ok": not viol, "violations": viol, "n_frames": n_frames}


def summary(res: dict) -> str:
    if res.get("ok"):
        return "ok"
    return "; ".join(f"{c} x{d['n']} worst +{d['worst']:.3f} @{d.get('seg')}[{d.get('k')}] {d.get('side', '')}"
                     for c, d in res["violations"].items())


def jt_segments(steps: List[dict]) -> List[dict]:
    """primitives.expand executor steps -> check_segments input (the jt trajectories)"""
    return [{"name": s.get("name"), "traj": s["traj"]} for s in steps if s.get("kind") == "jt" and s.get("traj")]


def arms_for_plan(plan: dict, urdf_path: str) -> Dict[str, Posture]:
    """{"left", "right"}: Posture of both arms at the plan's waist with the plan's rules ({} when off for the plan)"""
    R = plan_rules(plan.get("posture"), plan.get("robot_id") or urdf_path)
    if R is None:
        return {}
    body = plan["init_state"]["body_state"]
    return {sd: Posture(urdf_path, sd, body, R) for sd in ("left", "right")}


def recorded_segments(server_log) -> List[dict]:
    """oracle_server server_log.jsonl -> segments of the recorded arm joints ("q" of the jt step events, one segment
    per executor step index). Logs written before the field existed give []"""
    import json
    segs, cur, key = [], None, None
    for line in open(server_log):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("event") == "episode":
            if cur:
                segs.append(cur)
            cur, key = None, None
            if segs:                                       # first episode only (all runs execute the same plan)
                break
            continue
        if e.get("event") != "step" or e.get("kind") != "jt" or not e.get("q"):
            continue
        k = (e.get("i"), e.get("name"))
        if k != key:
            if cur:
                segs.append(cur)
            cur, key = {"name": e.get("name"), "traj": []}, k
        cur["traj"].append(e["q"])
    if cur:
        segs.append(cur)
    return segs


def resolve_urdf(urdf: str) -> Optional[str]:
    """the robot URDF on this machine: as given, else the same file under this site's genie_sim checkout
    (s8 runs on a sim host where the workstation's card path does not exist)"""
    cands = [urdf or ""]
    if urdf and "/source/" in urdf:
        from . import sitecfg
        gs = sitecfg.path("genie_sim")
        if gs:
            cands.append(os.path.join(gs, "source", urdf.split("/source/", 1)[1]))
    return next((c for c in cands if c and os.path.isfile(c)), None)


def check_run(run_dir, plan: dict, card: dict) -> Optional[dict]:
    """posture of one oracle run: the recorded arm joints of its server_log.jsonl (first episode), else the executed
    reference trajectory (steps.json). -> {"ok", "source", "text", "violations", "n_frames"}; None = nothing to
    check; source "off" (project robot.posture: false) / "error" (not checked: ok None)"""
    import json
    from pathlib import Path
    W = Path(run_dir)
    urdf = resolve_urdf(card.get("urdf") or "")
    if urdf is None:
        return {"ok": None, "source": "error", "text": f"robot urdf {card.get('urdf')!r} not found here: not checked"}
    arms = arms_for_plan(dict(plan, robot_id=card.get("robot_id")), urdf)
    if not arms:
        return {"ok": True, "source": "off", "text": "posture check off for this project (robot.posture: false)"}
    segs, src, jump = [], "", False
    if (W / "server_log.jsonl").exists():
        segs, src = recorded_segments(W / "server_log.jsonl"), "recorded"
    if not segs and (W / "steps.json").exists():
        segs, src, jump = jt_segments(json.loads((W / "steps.json").read_text())), "reference", True
    if not segs:
        return None
    res = check_segments(segs, arms, jump=jump)
    return {"ok": res["ok"], "source": src, "text": summary(res), "violations": res["violations"],
            "n_frames": res["n_frames"]}
