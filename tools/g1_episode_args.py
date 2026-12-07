"""tools/g1_episode.sh helper: one manifest_g1.json entry -> 'scene spec contract plan t_max_s stance' (paths mapped),
bindings written to a file"""
import json
import sys

man, task, bf, a, b = sys.argv[1:6]
e = next(x for x in json.load(open(man)) if x["task"] == task)
json.dump(e["bindings"], open(bf, "w"))


def m(p):
    return p.replace(a, b)


pl = json.load(open(m(e["plan"])))
st = next((x["stance"] for x in pl.get("sites", []) if x["key"] == "grasp"), [0.0, 0.0, 0.0])
print("/geniesim_assets/" + e["scene_usd"], m(e["spec"]), m(e["contract"]), m(e["plan"]),
      int(round(e["t_max_steps"] / e["control_hz"])), "%.4f,%.4f,%.2f" % tuple(st))
