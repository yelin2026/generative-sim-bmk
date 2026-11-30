"""One profiled oracle episode of a manifest entry through bmkgen's own s8 runner (tools/multienv_proto).
  tools/devbox_isaac.sh tools/multienv_proto/run_one.py <project.json> <task> [--profile]
The project copy must point `out` at a scratch dir (never the acceptance out dir). With --profile the genie process
runs under prof_launch.py (timings in <run dir>/prof_*.json)."""
import json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from bmkgen.pipeline import Ctx, Project  # noqa: E402
from bmkgen.stages import s8_oracle as S8  # noqa: E402

proj_file, task = sys.argv[1], sys.argv[2]
profile = "--profile" in sys.argv
p = Project.load(proj_file)
ctx = Ctx(p, llm_enabled=False)
man = json.loads((ctx.out / "manifest_g2m.json").read_text())
e = next(x for x in man if x["task"] == task)
P0 = subprocess.Popen


class Popen(P0):
    def __init__(self, args, *a, **k):
        if profile and isinstance(args, list) and len(args) == 3 and "bmkgen_bench.sh" in args[2]:
            args = [args[0], args[1], args[2].replace(str(HERE.parent / "bmkgen_bench.sh"), str(HERE / "prof_bench.sh"))]
            env = dict(k.get("env") or {})
            run_dir = Path(k["stdout"].name).parent
            env["MEP_OUT"] = str(run_dir)
            k["env"] = env
        super().__init__(args, *a, **k)


subprocess.Popen = Popen
s = S8.run_episode(ctx, e, "oracle", tag="mep")
print(json.dumps({k: s.get(k) for k in ("success", "end_reason", "sim_s", "episode_wall_s", "wall_s", "run_dir", "control_steps", "physics_ticks")}))
