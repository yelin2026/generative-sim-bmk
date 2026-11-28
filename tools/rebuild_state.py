"""Rebuild <out>/state.json for stages whose artifacts are complete (the file was truncated by a sync from a full disk).
For each named stage in pipeline order: status ok, out_hash from the artifacts on disk, in_hash from the current code.
Stages not named are left out (they will run). The truncated file is kept as state.json.corrupt_<ts>.
    python tools/rebuild_state.py projects/kosmo_teahouse.yaml s0_ingest s3_robot s1_annotate s1b_physics s2_scene s4_tasks s5_layout s6_build
"""
import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmkgen import pipeline as P   # noqa: E402


def main(project, names):
    proj = P.Project.load(project)
    out = Path(P.to_local(proj.out, proj.path_map))
    sp = out / "state.json"
    if sp.exists():
        try:
            json.loads(sp.read_text())
            print("state.json parses fine; nothing to do")
            return
        except ValueError:
            sp.rename(out / f"state.json.corrupt_{time.strftime('%Y%m%d_%H%M%S')}")
    sp.write_text("{}")
    ctx = P.Ctx(proj, llm_enabled=None)
    ctx.state = {}
    for name in P.STAGES:
        if name not in names:
            continue
        if not (ctx.art / name).exists():
            print(f"{name}: no artifacts -> left out")
            continue
        mod = importlib.import_module(f"bmkgen.stages.{name}")
        st = {"status": "ok", "in_hash": P._hash_inputs(ctx, mod, name), "out_hash": P._hash_outputs(ctx, name),
              "rebuilt": "tools/rebuild_state.py (state.json truncated 11-27)"}
        ctx.state[name] = st
        print(f"{name}: in {st['in_hash']} out {st['out_hash']}")
    ctx.save_state()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
