"""bim2: build the full oracle plan for L0 in the Isaac container and print the error"""
import json, sys, traceback
sys.path.insert(0, ".")
from bmkgen.pipeline import Ctx, Project
from bmkgen.stages import s5_layout as S5
from bmkgen import primitives

ctx = Ctx(Project.load("projects/bim/bim2_l1.yaml"), llm_enabled=False)
w = S5.World(ctx)
tasks, _ = S5.load_tasks(ctx)
t = tasks[0]
lay = json.load(open(ctx.out / "artifacts/s5_layout/summary.json"))
print("layouts:", list(lay.keys())[:5])
plan_path = sorted((ctx.out / "artifacts/s6_build").rglob("*plan*.json"))
print("plan files:", [str(p) for p in plan_path][:5])
for p in plan_path:
    d = json.load(open(p))
    try:
        steps = primitives.expand(d, log=print)
        print("EXPAND OK", p.name, len(steps))
    except Exception as e:
        print("EXPAND FAIL", p.name, type(e).__name__, e)
        traceback.print_exc()
