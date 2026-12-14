"""bim2 flat hold: which grip point on the pan can the left hand take, and how far forward?"""
import json, sys, math, copy
sys.path.insert(0, ".")
import numpy as np
from bmkgen import primitives as PR
SRC = "/geniesim_assets/bmkgen_out/20261211_bim/bim2_l1/artifacts/s6_build/bim2_hold_sweep/L0_plan.json"
base = json.load(open(SRC))
yaw = math.radians(99.53); fx, fy = math.cos(yaw), math.sin(yaw)
st0 = [s for s in base["steps"] if s.get("op") == "hold_pan"][0]
xyz0 = list(st0["xyz"])
quiet = lambda *a, **k: None
GRIPS = {"left rim": [-0.092, -0.05, 0.018], "left rim far": [-0.092, 0.0, 0.018],
         "handle end": [0.0, 0.09, 0.018], "right rim": [0.092, -0.05, 0.018],
         "left rim low": [-0.092, -0.05, 0.005]}
for name, h in GRIPS.items():
    for df in (0.0, -0.06, -0.12):
        p = copy.deepcopy(base)
        s = [x for x in p["steps"] if x.get("op") == "hold_pan"][0]
        s["handle"] = h
        s["xyz"] = [xyz0[0] + fx * df, xyz0[1] + fy * df, xyz0[2]]
        s["hold"] = list(s["xyz"])
        try:
            PR.expand(p, log=quiet); print(f"{name:14s} df={df:+.2f}  OK", flush=True)
        except Exception as e:
            m = str(e); tag = "hold" if "hold_pan" in m else ("broom" if "Broom" in m else "sweep")
            print(f"{name:14s} df={df:+.2f}  {tag}: {m.split(';')[0][:70]}", flush=True)
