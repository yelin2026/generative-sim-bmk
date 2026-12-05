"""Judge predicates bmkgen adds to the maxinsights bmk spec (registered into bmk.predicates.PREDICATES at runtime;
the maxinsights_sim_self repository is not modified).

Signals live in WorldState.coverage (a serialised {name: float} map, so recorded states.jsonl replay offline with the
same values). The judge hook fills them through bmkgen.fluid.FluidSignals / bmkgen.cloth.ClothSignals
(installed by bmkgen/sim_launch.py); bmkgen.judge_replay and s9's bmk cli calls register the same predicates.

| predicate | meaning |
|---|---|
| fluid_ge {key, min} | coverage["fluid.<key>"] >= min; a missing signal is False (never a silent success) |
| fluid_le {key, max} | coverage["fluid.<key>"] <= max; a missing signal is False |
| fluid_frac {key} | the value (metrics), NaN when missing |
| cloth_ge / cloth_le / cloth_frac {key, ...} | the same on coverage["cloth.<key>"] |

fluid keys: in_dst / in_src / spilled (fractions of the particles at episode start), total (particle count ratio
now / start). cloth keys: see bmkgen/cloth.py.
"""
from __future__ import annotations

import math


def _get(ctx, ns: str, key: str):
    v = ctx.now.coverage.get(f"{ns}.{ctx.resolve(key) if isinstance(key, str) else key}")
    return None if v is None else float(v)


def fluid_ge(ctx, key: str, min: float) -> bool:  # noqa: A002 - card argument name
    v = _get(ctx, "fluid", key)
    return v is not None and v >= float(min)


def fluid_le(ctx, key: str, max: float) -> bool:  # noqa: A002
    v = _get(ctx, "fluid", key)
    return v is not None and v <= float(max)


def fluid_frac(ctx, key: str) -> float:
    v = _get(ctx, "fluid", key)
    return math.nan if v is None else v


def cloth_ge(ctx, key: str, min: float) -> bool:  # noqa: A002
    v = _get(ctx, "cloth", key)
    return v is not None and v >= float(min)


def cloth_le(ctx, key: str, max: float) -> bool:  # noqa: A002
    v = _get(ctx, "cloth", key)
    return v is not None and v <= float(max)


def cloth_frac(ctx, key: str) -> float:
    v = _get(ctx, "cloth", key)
    return math.nan if v is None else v


EXT_PREDICATES = {"fluid_ge": fluid_ge, "fluid_le": fluid_le, "fluid_frac": fluid_frac,
                  "cloth_ge": cloth_ge, "cloth_le": cloth_le, "cloth_frac": cloth_frac}


def native() -> bool:
    """the evaluation repository judges fluid itself (bmk/fluid.py, maxinsights_sim_self c73682e, 2026-12-05): its
    predicates are registered by bmk.predicates and its SignalReader reads the particles; bmkgen then only writes
    the bindings ($geo.fluid). Older bmk mirrors (no bmk.fluid) fall back to the copies here."""
    import importlib.util
    try:
        return importlib.util.find_spec("bmk.fluid") is not None
    except (ImportError, ValueError):
        return False


def register() -> None:
    """idempotent; raises when the bmk spec already has a different predicate of the same name"""
    from bmk.predicates import PREDICATES
    if native() and all(k in PREDICATES for k in EXT_PREDICATES):
        return                       # the evaluation repository's own fluid / cloth predicates
    for k, f in EXT_PREDICATES.items():
        cur = PREDICATES.get(k)
        if cur is not None and getattr(cur, "__module__", "") != __name__ and cur.__name__ != f.__name__:
            raise RuntimeError(f"bmk already has a predicate {k!r}")
        PREDICATES[k] = f


def cli_main(argv=None) -> int:
    """python -m bmkgen.bmk_ext <bmk.cli args>: maxinsights' bmk cli with the bmkgen predicates registered
    (s9 validates / compiles the cards with it; run with cwd = the bmk mirror)"""
    import os
    import sys
    sys.path.insert(0, os.getcwd())
    register()
    from bmk import cli
    return int(cli.main(list(sys.argv[1:] if argv is None else argv)) or 0)


if __name__ == "__main__":
    raise SystemExit(cli_main())
