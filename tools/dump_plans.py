"""Dump expand plans (accepted layouts + sampler draws that pass s5 static checks) of a project to JSON, for
tools/expand_ab.py / tools/prof_expand.py:  python3 tools/dump_plans.py <project> <draws per task> <out.json>"""
import json, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, ".")
import numpy as np
from bmkgen import reach_check
from bmkgen.pipeline import Project
from bmkgen.schema import Layout
from bmkgen.stages import s5_layout as S5
proj, n, outf = sys.argv[1], int(sys.argv[2]), sys.argv[3]
class _R:
    def add(self, *a, **k): pass
p = Project.load(proj); out = Path(p.out)
ctx = SimpleNamespace(p=p, out=out, art=out / "artifacts", log=lambda m: None, review=_R(), local=lambda x: x, ctr=lambda x: x)
w = S5.World(ctx); w.cfg["irm"] = False; w.scene()
tasks, _ = S5.load_tasks(ctx)
plans = {}
for ti, t in enumerate(tasks):
    Ls = [(f"{t.task_id}/{f.stem}", Layout.load(str(f))) for f in sorted((ctx.art / "s5_layout" / t.task_id).glob("L*.json"))]
    rng = np.random.default_rng(2000 + ti); k = 0
    for i in range(n * 20):
        if k >= n: break
        try:
            L = S5.Sampler(w, t, np.random.default_rng(int(rng.integers(1 << 30)))).sample()
        except Exception:
            continue
        L.checks = S5.check_layout(w, t, L)
        if all(L.checks[c]["ok"] for c in S5.CHECK_ORDER):
            k += 1; Ls.append((f"{t.task_id}/draw{i}", L))
    for key, L in Ls:
        plans.update(reach_check.build_plans(t, {key: L}, w.meta, w.metas(), w.rc))
pairs = [list(x) for x in p.path_map]
txt = json.dumps(plans)
for a, b in sorted(pairs, key=lambda x: -len(x[0])):
    txt = txt.replace(a, b)
Path(outf).write_text(txt)
print(len(plans), "plans ->", outf)
