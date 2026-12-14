"""bim2 sub-test: does the right-arm sweep block plan at all if the left hand is NOT holding the pan?"""
import json, sys, copy
sys.path.insert(0, ".")
from bmkgen import primitives as PR
SRC = "/geniesim_assets/bmkgen_out/20261211_bim/bim2_l1/artifacts/s6_build/bim2_sweep_over_edge/L0_plan.json"
base = json.load(open(SRC))
quiet = lambda *a, **k: None
for tag, drop in (("with hold", False), ("no hold", True)):
    p = copy.deepcopy(base)
    if drop:
        p["steps"] = [s for s in p["steps"] if s.get("op") != "hold_pan"]
    try:
        PR.expand(p, log=quiet); print(f"{tag}: OK", flush=True)
    except Exception as e:
        print(f"{tag}: {str(e)[:150]}", flush=True)
