"""s11_freeze: 资产冻结、报告与真机摆放卡
Input : everything under <out>
Output: <out>/manifest.json  sha256 of every dependency (assets, scene layers, task USDs / genie configs, cards,
                             contract, plans) + simulator version + code commits (generative-sim-bmk under the key create_bmk, bmk repo)
        <out>/report.html    per task: card summary, layouts with check results, oracle / judge self-check
                             results, variant stats; pipeline stage table; open review items
        <out>/placement_cards/<task>/<layout>.md   real-robot alignment: object positions relative to scene
                             landmarks (nearest support-surface corner), tolerances (half the variant range),
                             robot start / stance marked on the floor
"""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import math
import subprocess
from pathlib import Path

from .. import rules

needs_isaac = False
PROJECT_KEYS: list = []
CODE_DEPS: list = []


def provided(ctx) -> bool:
    return False


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _usd_deps(path: str, seen: set):
    """sublayers / references / payloads / asset paths of a USD file, recursively (pxr)"""
    try:
        from pxr import Sdf, UsdUtils
    except ImportError:
        return
    p = str(Path(path).resolve())
    if p in seen or not Path(p).exists():
        return
    seen.add(p)
    try:
        layers, assets, _unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(p))
        for lyr in layers:
            if lyr.realPath:
                seen.add(str(Path(lyr.realPath).resolve()))
        for a in assets:
            seen.add(str(Path(a).resolve()))
    except Exception:
        pass


def _git(repo: str) -> str:
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def _jl(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def build_manifest(ctx) -> dict:
    out = ctx.out
    files = set()
    for a in ctx.p.assets:
        _usd_deps(ctx.local(a["path"]), files) if Path(ctx.local(a["path"])).is_file() else None
    for key in ("usd", "collision_usd"):
        if ctx.p.scene.get(key):
            _usd_deps(ctx.local(ctx.p.scene[key]), files)
    for pat in ("tasks/**/*.usd*", "artifacts/s4_tasks/cards/*.yaml", "contract.yaml", "manifest_g2m.json",
                "artifacts/s8_oracle/**/*_plan.json", "artifacts/s0_ingest/**/asset.usda",
                # robots with their own runner (R1 Pro)
                "manifest_r1pro.json", "r1pro_tasks/**/*.usd*", "artifacts/s6_build/**/*_plan_r1pro.json"):
        for f in out.glob(pat):
            if f.is_file():
                files.add(str(f.resolve()))
    for f in out.glob("genie_files.json"):          # s6 lists the genie_sim files it wrote
        for g in _jl(f) or []:
            if Path(ctx.local(g)).is_file():
                files.add(str(Path(ctx.local(g)).resolve()))
    entries = {f: {"sha256": _sha(Path(f)), "bytes": Path(f).stat().st_size} for f in sorted(files) if Path(f).is_file()}
    pkg = Path(__file__).resolve().parents[2]
    man = {"schema": 1, "project": ctx.p.name, "created": dt.datetime.now().isoformat(timespec="seconds"),
           "code": {"create_bmk": _git(str(pkg)), "bmk_repo": _git(ctx.p.external.get("bmk_repo", "")) if ctx.p.external.get("bmk_repo") else ""},
           "files": entries}
    # genie_sim / G2 control version the tasks were built (s6) and simulated (s8, per layout summaries) with
    sims = sorted({((_jl(f) or {}).get("sim_version") or {}).get("id") for f in out.glob("artifacts/s8_oracle/*/L*_summary.json")} - {None})
    man["sim_version"] = {"build": _jl(out / "sim_version.json") or None, "oracle_runs": sims}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


# ----------------------------------------------------------------------------- placement cards
def _nearest_corner(xy, surfaces):
    best = None
    for s in surfaces:
        for c in s.get("polygon", []):
            d = math.dist(xy, c)
            if best is None or d < best[0]:
                best = (d, s["name"], c)
    return best


def placement_cards(ctx) -> int:
    scene = _jl(ctx.art / "s2_scene" / "scene_meta.json") or {}
    surfaces = scene.get("surfaces", [])
    n = 0
    tol_xy = rules.ROBUST_PERTURB_M / 2
    tol_yaw = rules.ROBUST_PERTURB_DEG / 2
    for f in sorted((ctx.art / "s5_layout").glob("*/L*.json")):
        L = _jl(f)
        if not L:
            continue
        lines = [f"# 真机摆放卡：{L['task_id']} / {L['name']}", "",
                 f"容差：位置 ±{tol_xy * 100:.1f} cm，朝向 ±{tol_yaw:.0f}°（取随机变体范围的一半，真机误差落在仿真已测范围内）", "",
                 "| 物体 | 世界坐标 x, y, z (m) | 相对地标 | 朝向 |", "|---|---|---|---|"]
        for pl in L.get("placements", []):
            x, y, z = pl["xyz"]
            c = _nearest_corner((x, y), surfaces)
            rel = f"{c[1]} 角点 ({c[2][0]:.2f}, {c[2][1]:.2f}) 起 Δx {x - c[2][0]:+.2f} m, Δy {y - c[2][1]:+.2f} m" if c else "—"
            lines.append(f"| {pl['asset_id']} | {x:.3f}, {y:.3f}, {z:.3f} | {rel} | {pl['yaw_deg']:.0f}° |")
        rx, ry = L["robot_xy"]
        lines += ["", f"机器人起点：({rx:.3f}, {ry:.3f})，朝向 {L['robot_yaw_deg']:.0f}°，用地面胶带标出底盘四角。"]
        if L.get("stance_xy"):
            sx, sy = L["stance_xy"]
            lines.append(f"操作站位（参考解停车点）：({sx:.3f}, {sy:.3f})，朝向 {L.get('stance_yaw_deg') or 0:.0f}°。")
        p = ctx.out / "placement_cards" / L["task_id"] / f"{L['name']}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n")
        n += 1
    return n


# ----------------------------------------------------------------------------- report
def _badge(ok):
    if ok is None:
        return '<span class="b n">—</span>'
    return '<span class="b ok">通过</span>' if ok else '<span class="b bad">未通过</span>'


def build_report(ctx, man: dict, n_cards: int) -> Path:
    from ..pipeline import STAGES
    state = _jl(ctx.state_path) or {}
    tasks = _jl(ctx.art / "s4_tasks" / "tasks.json") or []
    judge = _jl(ctx.art / "s9_judge" / "report.json") or {}
    phys = ctx.art / "s7_physics"
    oracle = ctx.art / "s8_oracle"
    variants = _jl(ctx.art / "s10_variants" / "splits.json") or {}
    own = _jl(ctx.art / "r1_accept" / "report.json") or {}      # s7-s9 of a robot with its own runner (tools/r1_accept.py)
    rows = []
    for t in tasks:
        tid = t["task_id"]
        lays = sorted((ctx.art / "s5_layout" / tid).glob("L*.json"))
        ph = [_jl(p) for p in sorted((phys / tid).glob("*.json"))] if (phys / tid).exists() else []
        orc = [_jl(p) for p in sorted((oracle / tid).glob("*_summary.json"))] if (oracle / tid).exists() else []
        j = judge.get(tid, {})
        if tid in own:
            o = own[tid]
            orc = [{"ok": x.get("ok")} for x in (o.get("layouts") or {}).values()]
            ph = [{"ok": x.get("ok")} for x in (o.get("layouts") or {}).values()]       # start pose is part of every episode
            j = {"ok": bool(o.get("nulls_ok") and o.get("validate") and o.get("compile"))}
        rows.append(
            f"<tr><td><b>{html.escape(t['name_zh'])}</b><br><code>{html.escape(tid)}</code><br>"
            f"<span class='m'>{html.escape(t['bindings'].get('card_id', ''))} · {t['template']} · {'移动+操作' if t['requires_mobile'] else '原地操作'}</span></td>"
            f"<td>{html.escape(t['instructions_zh'][0])}</td><td>{len(lays)}</td>"
            f"<td>{sum(1 for x in ph if x and x.get('ok'))}/{len(ph)}</td>"
            f"<td>{sum(1 for x in orc if x and x.get('ok'))}/{len(orc)}</td>"
            f"<td>{_badge(j.get('ok'))}</td>"
            f"<td>{variants.get(tid, {}).get('accepted', '—')}</td></tr>")
    st_rows = "".join(f"<tr><td><code>{n}</code></td><td>{state.get(n, {}).get('status', '—')}</td>"
                      f"<td>{state.get(n, {}).get('sec', '')}</td><td>{html.escape(state.get(n, {}).get('error', ''))}</td></tr>"
                      for n in STAGES)
    items = ctx.review.open_items()
    rv = "".join(f"<li>{'<b>[阻塞]</b> ' if i['blocking'] else ''}<code>{html.escape(i['id'])}</code>（{i['stage']}，{i['source']}）："
                 f"{html.escape(i['question'])}</li>" for i in items[:200]) or "<li>无</li>"
    css = """:root{--bg:#f6f7f9;--s:#fff;--fg:#1b2130;--m:#5d6676;--l:#d9dee6;--ok:#2c7a4f;--oks:#e1f1e8;--bad:#a23b2c;--bads:#f7e2de}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#12161d;--s:#1a1f28;--fg:#e3e7ee;--m:#9aa3b2;--l:#2c3340;--ok:#6cc394;--oks:#1c3528;--bad:#f08a7a;--bads:#3a1f1a;color-scheme:dark}}
:root[data-theme=dark]{--bg:#12161d;--s:#1a1f28;--fg:#e3e7ee;--m:#9aa3b2;--l:#2c3340;--ok:#6cc394;--oks:#1c3528;--bad:#f08a7a;--bads:#3a1f1a;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font:15px/1.65 "Noto Sans SC","PingFang SC",system-ui,sans-serif;padding:0 max(16px,env(safe-area-inset-left,0px))}
.w{max-width:1100px;margin:0 auto;padding-block:36px 64px;display:grid;gap:28px}h1{font-size:28px;margin:0}h2{font-size:20px;margin:0 0 8px}
.t{overflow-x:auto;border:1px solid var(--l);border-radius:10px;background:var(--s)}table{border-collapse:collapse;width:100%;min-width:820px;font-size:14px}
th,td{padding:9px 12px;border-bottom:1px solid var(--l);text-align:left;vertical-align:top}th{color:var(--m);font-weight:500;font-size:12.5px}
.m{color:var(--m);font-size:12.5px}code{font-family:ui-monospace,Menlo,monospace;font-size:.86em}
.b{padding:1px 8px;border-radius:999px;font-size:12px}.ok{background:var(--oks);color:var(--ok)}.bad{background:var(--bads);color:var(--bad)}.n{color:var(--m)}"""
    page = f"""<title>{html.escape(ctx.p.name)} BMK 报告</title><style>{css}</style><div class="w">
<header><div class="m">bmkgen · {html.escape(ctx.p.name)} · {man['created']}</div><h1>BMK 生成报告</h1>
<p class="m">代码 generative-sim-bmk {man['code']['create_bmk']} · bmk {man['code']['bmk_repo']} · 冻结文件 {len(man['files'])} 个 · 真机摆放卡 {n_cards} 张</p></header>
<section><h2>任务</h2><div class="t"><table><tr><th>任务</th><th>指令</th><th>layout</th><th>物理检查</th><th>参考解</th><th>判定自检</th><th>变体</th></tr>{''.join(rows)}</table></div></section>
<section><h2>流水线阶段</h2><div class="t"><table><tr><th>阶段</th><th>状态</th><th>秒</th><th>错误</th></tr>{st_rows}</table></div></section>
<section><h2>待审核（{len(items)}）</h2><ul>{rv}</ul></section></div>"""
    p = ctx.out / "report.html"
    p.write_text(page)
    return p


def run(ctx) -> dict:
    man = build_manifest(ctx)
    n_cards = placement_cards(ctx)
    rep = build_report(ctx, man, n_cards)
    ctx.log(f"[s11] manifest {len(man['files'])} files, {n_cards} placement cards, report {rep}")
    return {"ok": True, "files": len(man["files"]), "placement_cards": n_cards, "report": str(rep)}
