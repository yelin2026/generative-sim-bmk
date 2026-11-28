"""Summarize profiled episodes: per-Kit-update breakdown, worker-thread breakdown, settle-wait statistics.
  python3 tools/profile/summarize.py <run dir> [<run dir> ...]      (dirs written by tools/profile/run_episode.py)"""
import glob
import json
import os
import statistics as S
import sys


def one(d):
    pf = sorted(glob.glob(os.path.join(d, "prof_*.json")))
    if not pf:
        return None
    p = json.load(open(pf[-1]))
    sm = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else {}
    ku = p.get("kit_update(World.step)", {})
    n = max(ku.get("n", 1), 1)
    per = lambda k: 1e3 * p.get(k, {}).get("total_s", 0.0) / n      # ms per Kit update
    out = {"run": os.path.basename(d.rstrip("/")), "success": sm.get("success"), "sim_s": sm.get("sim_s"),
           "episode_wall_s": sm.get("episode_wall_s"), "kit_updates": n, "ms_per_update": round(per("kit_update(World.step)"), 2)}
    for k in ("hook:_on_tick", "hook:StateReader.read", "hook:contacts.poll", "hook:compute_aabb", "hook:signals.augment",
              "hook:state_to_dict", "hook:write_targets", "PiEnv._chassis_servo_tick", "APICore.physics_step", "APICore.render_step"):
        out[k + " ms/upd"] = round(per(k), 2)
    out["kit_rest ms/upd"] = round(out["ms_per_update"] - out["APICore.physics_step ms/upd"], 2)
    for k in ("worker:PiEnv._wait_robot_settled", "worker:policy_round_trip(infer)", "worker:PiEnv.step"):
        out[k + " total_s"] = p.get(k, {}).get("total_s")
    sf = os.path.join(d, "settle.jsonl")
    if os.path.exists(sf):
        rs = [json.loads(x) for x in open(sf) if x.strip()]
        if rs:
            out["settle_n"] = len(rs)
            out["settle_ok"] = sum(r["ok"] for r in rs)
            out["settle_sim_s_total"] = round(sum(r["sim_s"] for r in rs), 1)
            for k in ("chassis_xy_mm", "chassis_yaw_deg", "chassis_v_mm_s"):
                v = [r[k] for r in rs if k in r and not r["ok"]]
                if v:
                    out[f"fail_{k}_median"] = round(S.median(v), 3)
            ae = [r["joint_err"].get("arm") for r in rs if not r["ok"] and r["joint_err"].get("arm") is not None]
            if ae:
                out["fail_arm_err_median"] = round(S.median(ae), 4)
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        r = one(d)
        print(json.dumps(r, indent=1) if r else f"{d}: no prof_*.json")
