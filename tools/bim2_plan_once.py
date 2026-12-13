"""bim2: expand L0's plan and report where it fails"""
import json, sys, traceback
sys.path.insert(0, ".")
from bmkgen import primitives as PR
p = json.load(open("/geniesim_assets/bmkgen_out/20261211_bim/bim2_l1/artifacts/s6_build/bim2_sweep_over_edge/L0_plan.json"))
try:
    steps = PR.expand(p, log=lambda *a, **k: None)
    print("EXPAND OK", len(steps), "steps")
except Exception as e:
    print("EXPAND FAIL", type(e).__name__, str(e)[:400])
