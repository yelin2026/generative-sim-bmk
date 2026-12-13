"""bim2: how far forward can the right arm still grasp the broom (with the left hand holding the pan)?"""
import json, sys, math, copy
sys.path.insert(0, ".")
from bmkgen import primitives as PR
SRC = "/geniesim_assets/bmkgen_out/20261211_bim/bim2_l1/artifacts/s6_build/bim2_sweep_over_edge/L0_plan.json"
base = json.load(open(SRC))
yaw = math.radians(99.53); fx, fy = math.cos(yaw), math.sin(yaw)
hold0 = [s for s in base["steps"] if s.get("op") == "hold_pan"][0]["hold"]
quiet = lambda *a, **k: None
for db in (0.0, -0.04, -0.08, -0.12, -0.16):
    p = copy.deepcopy(base)
    st = [s for s in p["steps"] if s.get("op") == "hold_pan"][0]
    st["hold"] = [hold0[0] + fx * 0.02, hold0[1] + fy * 0.02, hold0[2]]      # the hold that works
    for s in p["steps"]:
        if s.get("obj") == "Broom" and s.get("op") == "grasp":
            s["xyz"] = [s["xyz"][0] + fx * db, s["xyz"][1] + fy * db, s["xyz"][2]]
        if s.get("op") == "place" and s.get("obj") == "broom":
            s["target"] = [s["target"][0] + fx * db, s["target"][1] + fy * db, s["target"][2]]
        for n in s.get("neighbors", []):
            if n.get("obj") == "Broom":
                n["xy"] = [n["xy"][0] + fx * db, n["xy"][1] + fy * db]
    try:
        PR.expand(p, log=quiet)
        print(f"broom df={db:+.2f}  OK", flush=True)
    except Exception as e:
        print(f"broom df={db:+.2f}  {type(e).__name__}: {str(e).split(';')[0][:100]}", flush=True)
