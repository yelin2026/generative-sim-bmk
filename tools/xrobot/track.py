import json, sys, numpy as np
X = sys.argv[1]; robot = sys.argv[2]; L = sys.argv[3]
plan = json.load(open(f"{X}/plan_{robot}_{L}.json")); ref = json.load(open(f"{X}/ref_{L}.json"))
S = [json.loads(l) for l in open(f"{X}/run_{robot}_{L}/states.jsonl")]
rows = plan["rows"]; te = np.array([r.get("t_exec", r["t"]) for r in rows])
rr = {round(r["t"], 2): r for r in ref["rows"]}
for s in S[::20]:
    k = int(np.argmin(abs(te - s["t"]))); pr = rows[k]; rf = ref["rows"][k]
    e = np.linalg.norm(np.array(s["tcp"]) - np.array(rf["tcp"])) * 100
    be = np.linalg.norm(np.array(s["base"][:2]) - np.array(pr["base"][:2])) * 100
    qe = max(abs(s["q"][n] - v) for n, v in zip([n for n in s["q"] if "arm_joint" in n], pr["arm"]))
    print(f"t={s['t']:5.1f} ref_t={rf['t']:5.1f} closed={int(pr['closed'])} tcp_err={e:5.1f}cm base_err={be:4.1f}cm arm_qerr={qe:.3f} tcp={s['tcp']} ref={rf['tcp']} cup={s['cup']}")
