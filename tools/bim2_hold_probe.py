"""bim2: which hold poses can the left arm carry the pan to? Re-expands L0 with the hold pose moved."""
import json, sys, math, copy
sys.path.insert(0, ".")
from bmkgen import primitives as PR

SRC = "/geniesim_assets/bmkgen_out/20261211_bim/bim2_l1/artifacts/s6_build/bim2_sweep_over_edge/L0_plan.json"
base = json.load(open(SRC))
yaw = math.radians(99.53); fx, fy = math.cos(yaw), math.sin(yaw)          # stance forward, world
hold0 = [s for s in base["steps"] if s.get("op") == "hold_pan"][0]["hold"]
quiet = lambda *a, **k: None
for dz in (0.0,):
    for df in (-0.04, -0.02, 0.0, 0.02):
        p = copy.deepcopy(base)
        st = [s for s in p["steps"] if s.get("op") == "hold_pan"][0]
        st["hold"] = [hold0[0] + fx * df, hold0[1] + fy * df, hold0[2] + dz]
        try:
            PR.expand(p, log=quiet)
            print(f"df={df:+.2f} dz={dz:+.3f}  OK", flush=True)
        except Exception as e:
            print(f"df={df:+.2f} dz={dz:+.3f}  {type(e).__name__}: {str(e).split(';')[0][:90]}", flush=True)
