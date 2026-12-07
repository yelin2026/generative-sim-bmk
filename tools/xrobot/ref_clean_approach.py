"""T4 reference: the G2 retry segment (t_cut .. first closed sample) replaced by a clean approach: base / TCP / axes
interpolated from t_cut to 8 cm back along the grasp approach (move_s), straight in (2 s), open hold 0.5 s; the rest of
the G2 reference follows, time-shifted. usage: ref_clean_approach.py ref.json out.json [t_cut=28] [move_s=6]"""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
ref = json.load(open(sys.argv[1])); out = sys.argv[2]
t_cut = float(sys.argv[3]) if len(sys.argv) > 3 else 28.0; move_s = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0
rows = ref["rows"]
gi = next(i for i, r in enumerate(rows) if r["closed"]); g = rows[gi]
ci = max(i for i, r in enumerate(rows) if r["t"] <= t_cut); c = rows[ci]
def frame(r):
    z = np.array(r["approach"], float); z /= np.linalg.norm(z); y = np.array(r["closing"], float); y -= z * (y @ z); y /= np.linalg.norm(y)
    return R.from_matrix(np.column_stack([np.cross(y, z), y, z]))
sl = Slerp([0, 1], R.concatenate([frame(c), frame(g)]))
a_g = np.array(g["approach"], float); a_g /= np.linalg.norm(a_g)
p_g = np.array(g["tcp"]); pre = p_g - 0.08 * a_g; p_c = np.array(c["tcp"])
new = [dict(r) for r in rows[:ci + 1]]; t = c["t"]
def add(p, Rm, base, closed=False):
    global t
    t = round(t + 0.1, 2); M = Rm.as_matrix()
    new.append({"t": t, "base": [float(v) for v in base], "tcp": [float(v) for v in p], "approach": M[:, 2].tolist(), "closing": M[:, 1].tolist(),
                "closed": closed, "cup": g["cup"], "cup_q": g["cup_q"]})
bc, bg = np.array(c["base"], float), np.array(g["base"], float); bg[2] = bc[2] + ((bg[2] - bc[2] + 180) % 360 - 180)
n = int(round(move_s / 0.1))
for k in range(1, n + 1):
    f = k / n; s = 0.5 - 0.5 * np.cos(np.pi * f)                       # smooth start / stop
    add(p_c + s * (pre - p_c), sl(s), bc + s * (bg - bc))
for k in range(1, 21):
    add(pre + (k / 20) * (p_g - pre), frame(g), bg)
for k in range(5):
    add(p_g, frame(g), bg)
shift = t + 0.1 - g["t"]
for r in rows[gi:]:
    r2 = dict(r); r2["t"] = round(r["t"] + shift, 2); new.append(r2)
r2 = {k: v for k, v in ref.items() if k != "rows"}; r2["rows"] = new; r2["source"] = f"T4 clean approach (cut {t_cut} s) from {sys.argv[1]}"
json.dump(r2, open(out, "w")); print(out, len(new), "rows; replaced", round(g["t"] - c["t"], 1), "s of G2 retry by", round(t - c["t"], 1), "s; grasp at", round(g["t"] + shift, 2))
