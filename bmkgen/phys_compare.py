"""Audit of the physics estimators on one project's assets (bmkgen.cli phys-compare P.yaml [--ref <out dir>]).

For every asset with an s1 annotation it puts side by side
  asset   : the value the asset ships with (AssetMeta.source == provided), if any
  direct  : the old s1b question that asks the LLM for the numbers themselves (s1b_physics._ask_llm; cached answers
            of earlier runs are reused, missing ones are asked now)
  votes   : the s1 material-vote estimate (AssetMeta.phys: nominal + [lo, hi], material / structure agreement)
  ref     : optional final s1b values of another output dir (e.g. the run before this change)
and writes <out>/artifacts/s1_annotate/phys_compare.{json,md}. Mass ratios are against the asset value where one
exists (else against the vote nominal).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def _ratio(a, b):
    try:
        return round(float(a) / float(b), 2) if a and b else None
    except (TypeError, ValueError):
        return None


def compare(ctx, ref: Optional[str] = None) -> dict:
    from .schema import AssetMeta
    from .stages import s1b_physics as S
    rows = {}
    for a in ctx.p.assets:
        aid = a["id"]
        f = ctx.art / "s1_annotate" / f"{aid}.json"
        if not f.exists():
            continue
        m = AssetMeta.load(f)
        V = (m.phys or {}).get("volume_m3")
        levers = {j.name: S._lever(m, j) for j in m.joints if j.handle_prim and j.kind == "revolute"}
        direct = S._ask_llm(ctx, m, V, levers) or {}
        ph = m.phys or {}
        prov = {k: getattr(m, k) for k in ("mass_kg", "static_friction", "dynamic_friction")
                if m.source.get(k) == "provided" and not (k == "mass_kg" and m.articulated)}
        if m.source.get("static_friction") == "provided":
            prov["dynamic_friction"] = m.dynamic_friction
        r = {"category": m.category, "articulated": m.articulated, "asset": prov,
             "direct": {k: direct.get(k) for k in ("mass_kg", "material", "static_friction", "dynamic_friction",
                                                   "restitution", "door_open_force_n")},
             "votes": {"material": ph.get("material"), "material_votes": ph.get("material_votes"),
                       "agreement": ph.get("material_agreement"), "structure": ph.get("structure"),
                       "structure_votes": ph.get("structure_votes"), "fill": ph.get("fill_fraction"),
                       "mass_kg": ph.get("mass_kg"), "static_friction": ph.get("static_friction"),
                       "volume_l": round(V * 1e3, 3) if V else None, "source": ph.get("source")},
             "used_mass": m.mass_kg if not m.articulated else None, "mass_source": m.source.get("mass_kg")}
        if ref:
            rf = Path(ref) / "artifacts" / "s1b_physics" / f"{aid}.json"
            if rf.exists():
                rc = json.loads(rf.read_text())
                r["ref"] = {k: v.get("value") for k, v in (rc.get("params") or {}).items()}
                r["ref_source"] = {k: v.get("source") for k, v in (rc.get("params") or {}).items()}
        base = prov.get("mass_kg") or ((ph.get("mass_kg") or {}).get("nominal"))
        r["mass_ratio_direct"] = _ratio(r["direct"].get("mass_kg"), base)
        r["mass_ratio_votes"] = _ratio((ph.get("mass_kg") or {}).get("nominal"), base)
        mk = ph.get("mass_kg") or {}
        r["asset_mass_in_vote_range"] = (bool(mk.get("lo", 0) <= prov["mass_kg"] <= mk.get("hi", 0))
                                         if "mass_kg" in prov and mk else None)
        rows[aid] = r
    out = ctx.path("s1_annotate", "phys_compare.json")
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=float))
    md = ["| asset | asset mass | direct LLM mass | votes mass nominal [lo-hi] | asset in range | asset mu_s | "
          "direct mu_s | votes mu_s [lo-hi] | votes material (agree) / structure |",
          "|---|---|---|---|---|---|---|---|---|"]
    for aid, r in rows.items():
        mk, mu = r["votes"].get("mass_kg") or {}, r["votes"].get("static_friction") or {}
        f = lambda x: "-" if x is None else (f"{x:.3g}" if isinstance(x, (int, float)) else str(x))  # noqa: E731
        md.append(f"| {aid} | {f(r['asset'].get('mass_kg'))} | {f(r['direct'].get('mass_kg'))} | "
                  + (f"{mk['nominal']:.3g} [{mk['lo']:.3g}-{mk['hi']:.3g}]" if mk else "-")
                  + f" | {f(r['asset_mass_in_vote_range'])} | {f(r['asset'].get('static_friction'))} | "
                  f"{f(r['direct'].get('static_friction'))} | "
                  + (f"{mu['nominal']:.2g} [{mu['lo']:.2g}-{mu['hi']:.2g}]" if mu else "-")
                  + f" | {r['votes'].get('material')} ({f(r['votes'].get('agreement'))}) / {r['votes'].get('structure')} |")
    (out.parent / "phys_compare.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return rows
