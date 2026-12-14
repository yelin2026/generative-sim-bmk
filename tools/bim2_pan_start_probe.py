"""bim2: which pan START poses can the left hand pick up (handle grasp + carry to the hold)?"""
import json, sys, math, copy
sys.path.insert(0, ".")
from bmkgen import primitives as PR
SRC = "/geniesim_assets/bmkgen_out/20261211_bim/bim2_l1/artifacts/s6_build/bim2_sweep_over_edge/L0_plan.json"
base = json.load(open(SRC))
yaw = math.radians(99.53); fx, fy = math.cos(yaw), math.sin(yaw)      # forward
lx, ly = -math.sin(yaw), math.cos(yaw)                                 # left
st0 = [s for s in base["steps"] if s.get("op") == "hold_pan"][0]
xyz0, F0, L0 = st0["xyz"], 0.74, 0.54                                  # the pan start now in the yaml
quiet = lambda *a, **k: None
ok = []
for f in (0.62, 0.66, 0.70, 0.74, 0.78, 0.82):
    for l in (0.24, 0.30, 0.36, 0.42, 0.48):
        df, dl = f - F0, l - L0
        p = copy.deepcopy(base)
        s = [x for x in p["steps"] if x.get("op") == "hold_pan"][0]
        s["xyz"] = [xyz0[0] + fx * df + lx * dl, xyz0[1] + fy * df + ly * dl, xyz0[2]]
        try:
            PR.expand(p, log=quiet)
            print(f"pan start f={f} lat={l}  OK", flush=True); ok.append((f, l))
        except Exception as e:
            m = str(e)
            tag = "hold" if "hold_pan" in m else ("broom" if "Broom" in m else "later")
            print(f"pan start f={f} lat={l}  {tag}: {m.split(';')[0][:70]}", flush=True)
print("OK:", ok)
