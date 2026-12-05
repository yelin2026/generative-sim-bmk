"""One oracle (or null-policy) episode of a manifest entry through bmkgen's own s8 runner, optionally profiled.
Runs where the s8 stage runs (geniesim4 container / devbox host env):
  tools/devbox_isaac.sh tools/profile/run_episode.py <project> <genie task> [--profile] [--policy oracle]
                        [--env '{"BMKGEN_FAST_HOOK": "1"}'] [--tag t]
The project's `out` must be a scratch dir (the run dir goes to <out>/runs/<task>/). --profile: genie runs under
tools/profile/prof_launch.py, timings in <run dir>/prof_<pid>.json and settle.jsonl (tools/profile/summarize.py).
Prints one JSON line: the s8 summary fields + run_dir."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from bmkgen.pipeline import Ctx, Project  # noqa: E402
from bmkgen.stages import s8_oracle as S8  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("project")
ap.add_argument("task")
ap.add_argument("--profile", action="store_true")
ap.add_argument("--policy", default="oracle")
ap.add_argument("--env", default="{}", help="extra environment for the genie process (JSON)")
ap.add_argument("--tag", default="prof")
a = ap.parse_args()

ctx = Ctx(Project.load(a.project), llm_enabled=False)
e = next(x for x in json.loads((ctx.out / "manifest_g2m.json").read_text()) if x["task"] == a.task)
P0 = subprocess.Popen
BENCH = str(HERE.parent / "bmkgen_bench.sh")


class Popen(P0):
    """the s8 runner starts genie as ["bash", "-lc", "cd /workspace && exec timeout N .../bmkgen_bench.sh ..."]"""
    def __init__(self, args, *pa, **k):
        if a.profile and isinstance(args, list) and len(args) == 3 and BENCH in args[2]:
            args = [args[0], args[1], args[2].replace(BENCH, str(HERE / "prof_bench.sh"))]
            env = dict(k.get("env") or {})
            env["BMKGEN_PROF_OUT"] = str(Path(k["stdout"].name).parent)
            k["env"] = env
        super().__init__(args, *pa, **k)


subprocess.Popen = Popen
s = S8.run_episode(ctx, e, a.policy, tag=a.tag, extra_env=json.loads(open(a.env[1:]).read() if a.env.startswith("@") else a.env))   # @file: JSON from a file (devbox_isaac.sh re-splits arguments)
keys = ("success", "end_reason", "failure_tags", "steps_used", "sim_s", "episode_wall_s", "wall_s", "control_steps",
        "physics_ticks", "run_dir", "early_stop")
print("RESULT " + json.dumps({k: s.get(k) for k in keys}), flush=True)
