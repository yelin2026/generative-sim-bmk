"""plan_check: the geometry a plan can be wrong about, decided on the workstation before any episode is dispatched.

Why it exists (12-12, the LIQ pour batch): four bugs cost ~18 acceptance rounds and about 30 of the 37 hours the
three BMKs took, and not one of them needed a simulator to find --

  * the judge's receiver cylinder floor sat above the resting water, so water IN the bowl counted as spilled;
  * the pre-pour standoff read the receiver's CAVITY radius instead of its shell, parking the source on its rim;
  * the standoff measured the source to its lip while its handle reached 2.5 cm further;
  * the stream's landing point has to fall inside the receiver's mouth, not on its rim.

Each one surfaced only after a 30-60 min acceptance round, and each was a one-line geometric contradiction between
numbers that s6 already has. So: every check here is pure arithmetic over the manifest entry, the plan and the
assets' measured cavities, it runs in milliseconds, and each one is tied to a failure that really happened.

A check returns "fail" only when the layout cannot work as planned (accept drops it before dispatch) and "warn" when
it is merely close to an edge -- a false "fail" costs a good BMK, which is worse than a missed bug.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from . import fluid
from .primitives import POUR_RIM_CLEAR_M, POUR_RIM_V_CLEAR_M

STANDOFF_WARN_M = POUR_RIM_CLEAR_M / 2      # half the designed clearance left: the plan is riding its own tolerance
JUDGE_FLOOR_MIN_M = 0.008                   # resting PBD particle centres sink this far under the mesh floor (12-12)
LANDING_WARN = 0.7                          # the lip may be pulled back this fraction of the mouth radius, no further
CAPACITY_WARN = 0.8                         # the water may fill this much of the receiver before it is a spill risk


@dataclass
class Issue:
    key: str
    level: str                              # "fail" | "warn"
    why: str
    facts: dict

    def line(self) -> str:
        return f"[{self.level}] {self.key}: {self.why}"


def _radius(a) -> Optional[float]:
    """the asset's footprint half-width: what another body has to stay clear of. Never a cavity radius -- the inside
    of a container says nothing about its outside (12-12: a 21.6 cm bowl's cavity read 9.6 cm, its shell is 10.8)."""
    try:
        return max(float(a.size_m[0]), float(a.size_m[1])) / 2
    except Exception:  # noqa: BLE001
        return None


def _cav(a) -> Optional[dict]:
    try:
        return fluid.cavity(a.usd)
    except Exception:  # noqa: BLE001 - not a fluid container, or no wall colliders: the fluid checks just skip
        return None


def _pour(step: dict, assets: dict) -> list:
    out = []
    src, dst = assets.get(step.get("obj")), assets.get(step.get("container"))
    r_src, r_dst = _radius(src), _radius(dst)
    lip = step.get("lip_local") or [0.0, 0.0, 0.0]
    r_lip = math.hypot(lip[0], lip[1])
    pre_back = step.get("pre_back")

    if r_src is not None and r_dst is not None and pre_back is not None:
        m = pre_back + r_lip - r_src - r_dst
        f = {"pre_back_m": round(pre_back, 4), "r_lip_m": round(r_lip, 4), "r_source_m": round(r_src, 4),
             "r_receiver_m": round(r_dst, 4), "margin_m": round(m, 4)}
        if m < 0:
            out.append(Issue("pour.standoff", "fail", f"the pre-pour pose parks the source {-m * 100:.1f} cm inside "
                             f"the receiver's shell: it stands on the rim and shoves it before a drop is poured", f))
        elif m < STANDOFF_WARN_M:
            out.append(Issue("pour.standoff", "warn", f"only {m * 100:.1f} cm of air between the two bodies at the "
                             f"pre-pour pose", f))

    if r_src is not None and r_dst is not None and step.get("src_h") is not None:
        # when the lip reaches the mouth centre the source's body is still r_lip + r_src out: if that overhangs the
        # receiver's shell, the lip has to hover a tilted source's height over the rim or the body rides it
        # (12-12 LIQ-2 L0: mug 7.0 + lip 4.5 vs a 9.1 cm bowl shell, poured from 2 cm, contact from t=21.5 s on)
        desc = float(step.get("descend_deg") or 60.0)
        need = float(step["src_h"]) * math.cos(math.radians(desc)) + POUR_RIM_V_CLEAR_M
        f = {"clear_m": step.get("clear"), "need_m": round(need, 4), "r_lip_m": round(r_lip, 4),
             "r_source_m": round(r_src, 4), "r_receiver_m": round(r_dst, 4), "descend_deg": desc}
        if r_lip + r_src > r_dst and float(step.get("clear") or 0.0) < need - 1e-6:
            out.append(Issue("pour.body_rides_rim", "fail", f"the source's body still overhangs the receiver's shell "
                             f"when the lip is over the mouth, and it pours from {float(step.get('clear') or 0) * 100:.1f} "
                             f"cm: tilted {desc:.0f} deg its bottom is {need * 100:.1f} cm down, so it rides the rim", f))

    if step.get("src_h") is None:
        out.append(Issue("pour.approach", "warn", "the plan carries no src_h, so the executor cannot tell how far to "
                         "rise over the receiver's rim and will move in at the pre-pour height", {}))
    else:
        lift = max(0.0, float(step["src_h"]) + POUR_RIM_V_CLEAR_M - float(step.get("clear", 0.0))
                   - float(step.get("pre_up", 0.0)))
        over = float(step.get("clear", 0.0)) + float(step.get("pre_up", 0.0)) + lift - float(step["src_h"])
        if over < POUR_RIM_V_CLEAR_M - 1e-6:
            out.append(Issue("pour.approach", "fail", f"moving in over the rim still leaves the source {over * 100:.1f} "
                             f"cm above it (needs {POUR_RIM_V_CLEAR_M * 100:.0f})", {"over_rim_m": round(over, 4)}))
    return out


def _fluid(step: dict, assets: dict, geo: dict) -> list:
    """the judge's two cylinders against the containers they are meant to describe, and the water against the
    receiver's capacity"""
    out = []
    src, dst = assets.get(step.get("obj")), assets.get(step.get("container"))
    cs, cd = _cav(src), _cav(dst)
    cav_b, env_b = (geo or {}).get("dst_cav"), (geo or {}).get("src_env")

    if cd and cav_b:
        f = {"floor": cd["floor"], "mouth": cd["mouth"], "r_in": cd["r_in"],
             "z0": cav_b.get("z0"), "z1": cav_b.get("z1"), "r": cav_b.get("r")}
        if cav_b.get("z0") is not None and cd["floor"] - cav_b["z0"] < JUDGE_FLOOR_MIN_M:
            out.append(Issue("fluid.judge_floor", "fail", f"the receiver's judging cylinder starts "
                             f"{(cd['floor'] - cav_b['z0']) * 1000:.0f} mm under its floor: resting particles sink "
                             f"about {JUDGE_FLOOR_MIN_M * 1000:.0f} mm and water IN the receiver reads as spilled", f))
        if cav_b.get("z1") is not None and cav_b["z1"] < cd["mouth"]:
            out.append(Issue("fluid.judge_rim", "fail", "the receiver's judging cylinder ends below its mouth", f))
        if cav_b.get("r") is not None and cav_b["r"] > cd["r_in"] + 1e-6:
            out.append(Issue("fluid.judge_radius", "warn", f"the judging radius {cav_b['r']} is wider than the "
                             f"measured inner radius {cd['r_in']}: water outside the receiver can read as inside", f))
    if cs and env_b and env_b.get("z0") is not None and cs["floor"] - env_b["z0"] > 3 * JUDGE_FLOOR_MIN_M:
        out.append(Issue("fluid.judge_src", "warn", "the source's envelope reaches far under its floor: a puddle at "
                         "its base counts as still in the cup and hides a spill",
                         {"floor": cs["floor"], "z0": env_b["z0"]}))

    if cs and cd:
        v_src = math.pi * cs["r_in"] ** 2 * max(0.0, cs["mouth"] - cs["floor"])
        v_dst = math.pi * cd["r_in"] ** 2 * max(0.0, cd["mouth"] - cd["floor"])
        if v_dst > 0 and v_src > v_dst:
            out.append(Issue("fluid.capacity", "fail", f"the source holds more than the receiver can take "
                             f"({v_src * 1e6:.0f} ml vs {v_dst * 1e6:.0f} ml): the pour has to overflow",
                             {"src_ml": round(v_src * 1e6), "dst_ml": round(v_dst * 1e6)}))
        elif v_dst > 0 and v_src > CAPACITY_WARN * v_dst:
            out.append(Issue("fluid.capacity", "warn", f"the water fills {v_src / v_dst * 100:.0f} % of the receiver",
                             {"src_ml": round(v_src * 1e6), "dst_ml": round(v_dst * 1e6)}))

    back = float(step.get("lip_back", 0.0) or 0.0)
    if cd and back:
        f = {"lip_back_m": back, "mouth_r_m": cd["r_in"]}
        if back >= cd["r_in"]:
            out.append(Issue("pour.landing", "fail", f"the lip is pulled {back * 100:.1f} cm back from the mouth "
                             f"centre, past its {cd['r_in'] * 100:.1f} cm inner radius: the stream lands outside", f))
        elif back > LANDING_WARN * cd["r_in"]:
            out.append(Issue("pour.landing", "warn", f"the lip sits at {back / cd['r_in'] * 100:.0f} % of the mouth "
                             f"radius: little room for the stream to drift", f))

    if src and dst and getattr(src, "usd", None) and getattr(dst, "usd", None):
        try:
            pf = fluid.pour_feasible(src.usd, dst.usd, step.get("mode") or "body")
        except Exception:  # noqa: BLE001 - not both fluid containers
            pf = None
        if pf and pf["level"] in ("fail", "warn"):
            out.append(Issue("pour.pair", pf["level"], pf["why"], {k: pf[k] for k in ("grip_w", "rim_r", "mouth_r", "ratio")}))
    return out


def check_entry(entry: dict, plan: dict, assets: dict) -> list:
    """every issue in one built layout. assets: asset_id -> AssetMeta (the plan names assets by their task ids,
    which s6 keeps equal to the asset ids)"""
    geo = ((entry.get("bindings") or {}).get("geo") or {}).get("fluid") or {}
    look = dict(assets)
    for o in entry.get("objects") or []:        # the plan may name objects by their prim name, not their asset id
        a = assets.get(o.get("asset_id"))
        if a is not None:
            look.setdefault(str(o.get("name") or ""), a)
            look.setdefault(str(o.get("name") or "").lower(), a)
    assets = look
    issues = []
    for st in (plan.get("steps") if isinstance(plan, dict) else plan) or []:
        if not isinstance(st, dict) or st.get("op") != "pour":
            continue
        issues += _pour(st, assets)
        issues += _fluid(st, assets, geo)
    return issues


def run(ctx, man: list, assets: dict) -> dict:
    """check every built layout; writes <out>/plan_check.json, marks the entries, files review items. Returns
    {level: {task: [layouts]}} so the caller can log a summary."""
    report, worst = {}, {}
    for e in man:
        p = ctx.art / "s6_build" / e["task_id"] / f"{e['layout']}_plan.json"
        if not p.exists():
            continue
        try:
            issues = check_entry(e, json.loads(p.read_text()), assets)
        except Exception as ex:  # noqa: BLE001 - a check must never break the build
            ctx.log(f"[plan_check] {e['task_id']}/{e['layout']}: {type(ex).__name__}: {ex}")
            continue
        if not issues:
            continue
        lvl = "fail" if any(i.level == "fail" for i in issues) else "warn"
        key = f"{e['task_id']}/{e['layout']}"
        report[key] = {"level": lvl, "issues": [asdict(i) for i in issues]}
        e["plan_check"] = lvl
        worst.setdefault(lvl, []).append(key)
        for i in issues:
            ctx.review.add(f"plan_check.{key}.{i.key}", "s6_build", f"{key}: {i.why}", source="code",
                           evidence=i.facts, blocking=(i.level == "fail"))
    (ctx.out / "plan_check.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    if report:
        ctx.log(f"[plan_check] {len(worst.get('fail', []))} layouts cannot work as planned, "
                f"{len(worst.get('warn', []))} near an edge; see plan_check.json")
        for k, v in report.items():
            for i in v["issues"]:
                ctx.log(f"[plan_check] {k} {i['level']}: {i['why']}")
    return worst


def failed(out: Path) -> set:
    """{(task_id, layout)} that cannot work as planned, for accept: there is no point dispatching them"""
    p = Path(out) / "plan_check.json"
    if not p.exists():
        return set()
    try:
        r = json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return set()
    return {tuple(k.split("/", 1)) for k, v in r.items() if v.get("level") == "fail"}


def load_assets(out: Path) -> dict:
    """asset_id -> AssetMeta for a finished run directory (the s1b physics copy when there is one)"""
    from .schema import AssetMeta
    from .stages import s1b_physics
    art, assets = Path(out) / "artifacts", {}
    for f in sorted((art / "s1_annotate").glob("*.json")):
        try:
            a = AssetMeta.load(s1b_physics.meta_path(art, f))
            assets[a.asset_id] = a
        except Exception:  # noqa: BLE001
            continue
    return assets


def main(argv=None) -> int:
    """python -m bmkgen.plan_check <run dir> [task/layout ...]: re-check built layouts without rebuilding them"""
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(main.__doc__)
        return 2
    out = Path(argv[0])
    pick = set(argv[1:])
    man = json.loads((out / "manifest_g2m.json").read_text())
    assets, bad = load_assets(out), 0
    for e in man:
        key = f"{e['task_id']}/{e['layout']}"
        if pick and key not in pick:
            continue
        p = out / "artifacts" / "s6_build" / e["task_id"] / f"{e['layout']}_plan.json"
        if not p.exists():
            continue
        issues = check_entry(e, json.loads(p.read_text()), assets)
        bad += any(i.level == "fail" for i in issues)
        print(f"{key}: {'ok' if not issues else ''}")
        for i in issues:
            print("   " + i.line())
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
