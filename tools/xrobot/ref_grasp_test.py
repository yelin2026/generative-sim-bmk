"""grasp sub-test reference (usage: ref_grasp_test.py ref.json out.json): base fixed at the first closed sample of ref.json; TCP 8 cm back along approach (1 s),
straight in (2 s), open hold 0.5 s, close (2 s hold), lift 10 cm (2 s), hold 2 s"""
import json, sys
import numpy as np
ref = json.load(open(sys.argv[1])); out = sys.argv[2]
g = next(r for r in ref["rows"] if r["closed"])
p = np.array(g["tcp"]); a = np.array(g["approach"]); a /= np.linalg.norm(a)
rows = []; t = 0.0
def add(pos, closed, dur):
    global t
    n = int(round(dur / 0.1))
    for _ in range(n):
        rows.append({"t": round(t, 2), "base": g["base"], "tcp": [float(v) for v in pos(_ / max(1, n - 1))], "approach": g["approach"],
                     "closing": g["closing"], "closed": closed, "cup": g["cup"], "cup_q": g["cup_q"]})
        t += 0.1
pre = p - 0.08 * a
add(lambda f: pre, False, 1.0)
add(lambda f: pre + f * (p - pre), False, 2.0)
add(lambda f: p, False, 0.5)
add(lambda f: p, True, 2.0)
add(lambda f: p + f * np.array([0, 0, 0.10]), True, 2.0)
add(lambda f: p + np.array([0, 0, 0.10]), True, 2.0)
r2 = {k: v for k, v in ref.items() if k != "rows"}; r2["rows"] = rows; r2["source"] = "synthetic T2 from " + sys.argv[1]
json.dump(r2, open(out, "w")); print(out, len(rows), "rows; grasp tcp", g["tcp"], "approach", g["approach"], "closing", g["closing"])
