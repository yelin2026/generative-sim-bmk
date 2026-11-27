"""Adopt the current outputs of unchanged upstream stages under the new cache-key scheme (dfc5b10).

The stage cache key changed from "whole rules.py" to "imported modules + the rules constants they use", so every
stored in_hash is stale once. For stages whose own logic did not change, rerunning (s1b needs Isaac) only wastes
time. This tool recomputes the new in_hash for the named stages and stores it, keeping their outputs, iff the stage
last finished ok/provided. It never touches stages that are not named.
    python tools/rehash_stages.py projects/kosmo_teahouse.yaml s0_ingest s3_robot s1_annotate s1b_physics s2_scene
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmkgen import pipeline as P


def main(project, names):
    ctx = P.Ctx(P.Project.load(project), llm_enabled=None)
    for name in P.STAGES:                      # in pipeline order: a stage's key includes upstream out_hash
        if name not in names:
            continue
        st = ctx.state.get(name) or {}
        if st.get("status") not in ("ok", "provided"):
            print(f"{name}: status {st.get('status')} -> left alone (will rerun)")
            continue
        mod = importlib.import_module(f"bmkgen.stages.{name}")
        new = P._hash_inputs(ctx, mod, name)
        print(f"{name}: in_hash {st.get('in_hash')} -> {new} (outputs kept, out_hash {st.get('out_hash')})")
        st["in_hash"] = new
        st["rehashed"] = "tools/rehash_stages.py (cache-key scheme change dfc5b10)"
        ctx.state[name] = st
    ctx.save_state()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
