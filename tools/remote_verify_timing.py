"""Time each step of s5_remote.verify (ssh tar up, genie digest, expand, fetch, cleanup) for N plans of a project:

    python3 tools/remote_verify_timing.py projects/dfm_table/dt_cloth_in.yaml gpu8b 2,2,20
"""
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, ".")
import numpy as np
from bmkgen import reach_check, s5_remote
from bmkgen.pipeline import Project
from bmkgen.schema import Layout
from bmkgen.stages import s5_layout as S5

proj, host, ns = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
class _R:
    def add(self, *a, **k): pass
p = Project.load(proj); out = Path(p.out)
ctx = SimpleNamespace(p=p, out=out, art=out / "artifacts", log=lambda m: None, review=_R(), local=lambda x: x, ctr=lambda x: x)
w = S5.World(ctx); w.cfg["irm"] = False; w.scene()
tasks, _ = S5.load_tasks(ctx); t = tasks[0]
Ls = [Layout.load(str(f)) for f in sorted((ctx.art / "s5_layout" / t.task_id).glob("L*.json"))]
rng = np.random.default_rng(7)
while len(Ls) < max(ns):
    try:
        L = S5.Sampler(w, t, np.random.default_rng(int(rng.integers(1 << 30)))).sample()
    except Exception:
        continue
    L.checks = S5.check_layout(w, t, L)
    if all(L.checks[c]["ok"] for c in S5.CHECK_ORDER):
        Ls.append(L)
plans_all = {}
for i, L in enumerate(Ls):
    plans_all.update(reach_check.build_plans(t, {f"k{i}": L}, w.meta, w.metas(), w.rc))
scene = ((getattr(p, "raw", None) or {}).get("scene") or {}).get("usd") if w.cfg.get("drive_clearance") else None

T = []
o_ssh, o_fetch, o_clean = s5_remote._ssh, s5_remote._fetch, s5_remote._cleanup
def ssh(h, cmd, data=None, **k):
    t0 = time.time(); r = o_ssh(h, cmd, data, **k); T.append((("tar up" if data else ("digest" if "digest" in cmd else "expand")), time.time() - t0)); return r
def fetch(h, path, raw=False):
    t0 = time.time(); r = o_fetch(h, path, raw); T.append(("fetch", time.time() - t0)); return r
def clean(h, rdir):
    t0 = time.time(); o_clean(h, rdir); T.append(("cleanup", time.time() - t0))
s5_remote._ssh, s5_remote._fetch, s5_remote._cleanup = ssh, fetch, clean
w.cfg["verify_host"] = host
for n in ns:
    T.clear(); keys = list(plans_all)[:n]
    t0 = time.time()
    res = s5_remote.verify(ctx, w, {k: plans_all[k] for k in keys}, scene, log=lambda m: print("   ", m) if "plannable" in m else None)
    secs = sorted(v.get("sec", 0) for v in res.values())
    print(f"n={n}: total {time.time()-t0:.0f} s | " + ", ".join(f"{a} {b:.1f}" for a, b in T) +
          f" | per-plan sec {secs}", flush=True)
