"""cProfile of s5's plan check (reach_check.HostPlanner) on a project's accepted layouts plus some draws, in one
process - the A/B measuring stick for the plan check's CPU (tools/plan_check_agree.py compares the verdicts).

  PYTHONPATH=. BMKGEN_IK=cpu .venv/bin/python tools/prof_plan_check.py projects/nine_art_mw.yaml [<task id> <draws>]
"""
import cProfile, pstats, sys, time, io
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from bmkgen.pipeline import Project
from bmkgen.schema import Layout
from bmkgen.stages import s5_layout as S5

class _R:
    def add(self, *a, **k): pass

proj, ntask, nseeds = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "", int(sys.argv[3]) if len(sys.argv) > 3 else 12
p = Project.load(proj); out = Path(p.out)
ctx = SimpleNamespace(p=p, out=out, art=out/"artifacts", log=lambda m: None, review=_R(), local=lambda x: x, ctr=lambda x: x)
w = S5.World(ctx); w.cfg["irm"] = False; w.scene()
tasks, _ = S5.load_tasks(ctx); tmap = {t.task_id: t for t in tasks}
jobs = []
for f in sorted((ctx.art/"s5_layout").glob("*/L*.json")):
    if f.parent.name in tmap:
        jobs.append((tmap[f.parent.name], Layout.load(str(f))))
if ntask:
    ids = [t.task_id for t in tasks]
    rng = np.random.default_rng(1000 + ids.index(ntask))
    t = tmap[ntask]
    for _ in range(nseeds):
        try:
            L = S5.Sampler(w, t, np.random.default_rng(int(rng.integers(1 << 30)))).sample()
        except Exception:
            continue
        L.checks = S5.check_layout(w, t, L)
        if all(L.checks[c]["ok"] for c in S5.CHECK_ORDER):
            jobs.append((t, L))
print(len(jobs), "plan checks")

def run():
    for t, L in jobs:
        S5.plan_check(w, t, L)

t0 = time.time()
pr = cProfile.Profile(); pr.enable(); run(); pr.disable()
el = time.time() - t0
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(22)
print(f"wall {el:.1f} s")
print("\n".join(s.getvalue().splitlines()[4:34]))
