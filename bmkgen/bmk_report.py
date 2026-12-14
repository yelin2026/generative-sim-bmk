"""BMK report: what every delivered BMK is - its instruction, success / failure rules, the reference solution of each
layout as a replay video, and the commands that install and run its evaluation package (12-05: after the 27-BMK batch
there was no single place that showed what the BMKs look like).

    python -m bmkgen.cli bmk-report P.yaml                       # -> <out>/bmk_report/index.html
    python -m bmkgen.cli bmk-report P1.yaml P2.yaml ... --dest DIR --title "..."   # one report over several projects

Source of truth = the evaluation packages on disk (<out>/eval_package_*.tar.gz, <out>/eval_package/eval_package_*.tar.gz;
directories named superseded* are skipped): their manifest (layouts, instruction, reference result) and judge cards.
Videos: the replay of a successful reference episode of each packaged layout (<run dir>/bmkgen_video.mp4, bmkgen/videos.py),
copied next to the report so the directory is self-contained; a layout without one is marked (render it with
`python -m bmkgen.cli videos P.yaml --pick <json> --per-task N --no-failures`). `accept` writes this report as its last step.
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import os
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional

CATEGORIES = {"NAV": "导航", "GRS": "抓取", "PLC": "放置", "ART": "铰链", "HRI": "人机交互", "DFM": "柔性",
              "FINE": "精细操作", "LIQ": "液体", "GRN": "颗粒", "FRC": "力反馈"}
ORDER = list(CATEGORIES)
CAP_ZH = {"MOB": "移动", "DEX": "灵巧操作", "SPA": "空间关系", "PHY": "物理", "TOOL": "工具", "SAF": "安全", "LNG": "语言",
          "HRI": "人机交互", "ART": "铰链", "DFM": "柔性", "MEM": "记忆", "POSTURE": "姿态"}
NULL_ZH = {"stand_still": "原地不动", "declare_done": "直接宣布完成", "flail": "乱挥手臂"}


def packages(out: Path) -> List[Path]:
    """evaluation packages of an output dir (not the superseded ones)"""
    fs = glob.glob(str(out / "eval_package_*.tar.gz")) + glob.glob(str(out / "eval_package" / "eval_package_*.tar.gz"))
    return sorted(Path(f) for f in fs if "superseded" not in f)


def read_package(tp: Path) -> dict:
    """BMK_PACKAGE.json, manifest entries and judge cards (yaml text parsed) of a package tarball"""
    import yaml
    info, man, cards = {}, [], {}
    with tarfile.open(tp) as t:
        for m in t.getmembers():
            n = m.name
            if not m.isfile():
                continue
            if n.endswith("/BMK_PACKAGE.json") and n.count("/") == 1:
                info = json.load(t.extractfile(m))
            elif re.search(r"/repo/configs/bmkgen/[^/]+/manifest\.json$", n):
                man = json.load(t.extractfile(m))
            elif re.search(r"/repo/configs/bmkgen/[^/]+/cards/[^/]+\.yaml$", n):
                cards[Path(n).stem] = yaml.safe_load(t.extractfile(m).read().decode("utf-8"))
    return {"info": info, "manifest": man, "cards": cards, "path": str(tp)}


def _receipt(mp4: Path) -> dict:
    try:
        return json.loads(mp4.with_name("bmkgen_video.json").read_text())
    except (OSError, ValueError):
        return {}


def find_video(out: Path, genie_task: str) -> Optional[Path]:
    """newest replay video of a successful reference (oracle) episode of this genie task"""
    best = None
    for f in glob.glob(str(out / "runs" / genie_task / "*" / "bmkgen_video.mp4")):
        p = Path(f)
        if "null" in p.parent.name:                     # null-policy episodes
            continue
        r = _receipt(p)
        if r and (r.get("success") is False or r.get("ok") is False):
            continue
        if best is None or p.stat().st_mtime > best.stat().st_mtime:
            best = p
    return best


def null_results(out: Path, task_id: str) -> Dict[str, Optional[bool]]:
    """s9 report: per null policy whether it was judged a failure as it must (report.json <task>.null_policies.<p>.ok)"""
    try:
        d = json.loads((out / "artifacts" / "s9_judge" / "report.json").read_text()).get(task_id) or {}
    except (OSError, ValueError, AttributeError):
        return {}
    n = d.get("null_policies") if isinstance(d, dict) else None
    return {k: bool((v or {}).get("ok")) for k, v in n.items()} if isinstance(n, dict) else {}


def _violation(v) -> str:
    """a card violation entry: a name, or {name: {param: value}} -> name(param=value)"""
    if isinstance(v, dict):
        return "、".join(f"{k}({', '.join(f'{a}={b}' for a, b in (p or {}).items())})" if isinstance(p, dict) and p
                        else str(k) for k, p in v.items())
    return str(v)


def report_name(raw: dict, task_id: str) -> Optional[str]:
    """project yaml `report: {name_zh: "ART-1 开冰箱"}` (or {task_id: name}): the BMK's code + Chinese name for
    template tasks whose card has none (capability tasks carry it in their own name_zh)"""
    n = ((raw or {}).get("report") or {}).get("name_zh")
    if isinstance(n, dict):
        n = n.get(task_id)
    return str(n) if n else None


def code_of(name: str) -> str:
    m = re.match(r"\s*([A-Z]+)-(\d+)", name or "")
    return f"{m.group(1)}-{m.group(2)}" if m else ""


def collect(project_paths: List[str]) -> List[dict]:
    """one row per BMK (package task) over the given projects"""
    from .pipeline import Ctx, Project
    rows = []
    for pp in project_paths:
        ctx = Ctx(Project.load(pp), llm_enabled=False)
        out = Path(ctx.out)
        for tp in packages(out):
            pk = read_package(tp)
            by = {}
            for e in pk["manifest"]:
                if e.get("split", "base") == "base":
                    by.setdefault(e["task_id"], []).append(e)
            for tid, es in by.items():
                card = pk["cards"].get(tid) or next(iter(pk["cards"].values()), {})
                name = card.get("name_zh") or report_name(ctx.p.raw, tid) or tid
                if not code_of(name) and report_name(ctx.p.raw, tid):
                    name = report_name(ctx.p.raw, tid)
                code = code_of(name)
                lays = []
                for e in sorted(es, key=lambda e: int(re.sub(r"\D", "", e["layout"]) or 0)):
                    v = find_video(out, e["task"])
                    lays.append({"layout": e["layout"], "genie_task": e["task"], "video": str(v) if v else None,
                                 "ref_s": (e.get("ref") or {}).get("duration_s"), "ref_ok": (e.get("ref") or {}).get("ok"),
                                 "t_max_s": round(e["t_max_steps"] / float(e.get("control_hz") or 30), 1) if e.get("t_max_steps") else None})
                rows.append({"code": code, "cat": CATEGORIES.get(code.split("-")[0], "其他") if code else "其他",
                             "name": re.sub(r"^\s*[A-Z]+-\d+\s*", "", name), "task_id": tid, "project": ctx.p.name,
                             "project_yaml": str(Path(pp).resolve()), "out": str(out), "package": str(tp),
                             "package_name": pk["info"].get("project") or tp.stem.replace("eval_package_", ""),
                             "instr_zh": list(card.get("instructions") or []), "instr_en": es[0].get("instruction", ""),
                             "caps": list(card.get("capabilities") or []), "t_max": card.get("t_max"),
                             "t_hold": card.get("t_hold"), "steps": card.get("steps") or [], "goal": card.get("goal"),
                             "fails": {k: (v or {}).get("desc", "") for k, v in (card.get("failure_tags") or {}).items()},
                             "violations": [_violation(v) for v in card.get("violations") or []], "nulls": null_results(out, tid),
                             "ref": pk["info"].get("ref_success"), "ref_all": pk["info"].get("ref_success_all_layouts"),
                             "ref_mode": pk["info"].get("reference_solution", "all"),
                             "commit": (pk["info"].get("generator") or {}).get("commit"),
                             "created": pk["info"].get("created"), "layouts": lays})
    rows = merge_variants(rows)
    rows.sort(key=lambda r: (ORDER.index(r["code"].split("-")[0]) if r["code"].split("-")[0] in ORDER else 99,
                             int(r["code"].split("-")[1]) if "-" in r["code"] else 0, r["task_id"]))
    return rows


def merge_variants(rows: List[dict]) -> List[dict]:
    """one BMK whose layout variants are separate one-layout projects (psh1_l1 / psh1_l2 / psh1_l3, each with its own
    assets) is one card with its layouts side by side, not three cards of the same task (12-13, push/sweep batch)."""
    out, idx = [], {}
    for r in rows:
        m = re.search(r"_l(\d+)$", r["project"])
        tag = f"L{m.group(1)}" if m else None
        for L in r["layouts"]:
            L["package_name"] = r["package_name"]
            L["project"] = r["project"]
            if tag:
                L["layout"] = tag if len(r["layouts"]) == 1 else f"{tag}-{L['layout']}"
        key = (r["code"], r["task_id"]) if (r["code"] and tag) else (r["package_name"], r["task_id"])
        if key in idx:
            k = idx[key]
            k["layouts"] += r["layouts"]
            k["packages"].append(r["package"])
            k["projects"].append(r["project"])
            k["project_yamls"].append(r["project_yaml"])
            for f, v in (r["nulls"] or {}).items():        # a null is passed only where every variant rejects it
                k["nulls"][f] = v if k["nulls"].get(f) is None else (k["nulls"][f] and v)
        else:
            r["packages"] = [r["package"]]
            r["projects"] = [r["project"]]
            r["project_yamls"] = [r["project_yaml"]]
            idx[key] = r
            out.append(r)
    for r in out:
        if len(r["projects"]) > 1:
            ok = sum(1 for L in r["layouts"] if L.get("ref_ok"))
            r["ref"] = r["ref_all"] = f"{ok}/{len(r['layouts'])}"
    return out


# ------------------------------------------------------------------------------------------------ html
CSS = """
:root{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--line:#e3e2dc;--card:#fff;--acc:#2f6fdb;--ok:#1f8a4c;--bad:#c2412d;--code:#f2f1ec}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#9a9992;--line:#33322f;--card:#1f1f1d;--acc:#7aa7ff;--ok:#52c285;--bad:#ef7a65;--code:#2a2a27}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,"PingFang SC","Noto Sans CJK SC",system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 16px 80px}h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 8px}
h3{font-size:17px;margin:0}.mut{color:var(--mut)}.small{font-size:13px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--mut);font-weight:500}a{color:var(--acc);text-decoration:none}
.bmk{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px;margin:18px 0}
.head{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}.tag{font-size:12px;border:1px solid var(--line);border-radius:99px;padding:1px 8px;color:var(--mut)}
.instr{font-size:18px;margin:12px 0 2px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,720px),1fr));gap:12px;margin-top:12px}
.vid{border:1px solid var(--line);border-radius:8px;overflow:hidden;background:#000}.vid video{width:100%;height:auto;display:block}
.cap{background:var(--card);padding:6px 10px;font-size:13px;color:var(--mut)}.none{aspect-ratio:4/3;display:flex;align-items:center;justify-content:center;color:#aaa;font-size:13px}
pre{background:var(--code);border-radius:6px;padding:10px;overflow-x:auto;font-size:12.5px;white-space:pre-wrap;word-break:break-all}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:10px}@media (max-width:760px){.cols{grid-template-columns:1fr}}
.ok{color:var(--ok)}.bad{color:var(--bad)}ul{margin:4px 0;padding-left:20px}
"""


def _e(s) -> str:
    return html.escape(str(s if s is not None else ""))


def _expr(x) -> str:
    """compact one-line view of a judge expression"""
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))[:220]


def render(rows: List[dict], dest: Path, title: str, copy_videos: bool = True) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    vdir = dest / "videos"
    n_vid = n_lay = 0
    for r in rows:
        for L in r["layouts"]:
            n_lay += 1
            if L["video"] and copy_videos:
                d = vdir / (L.get("package_name") or r["package_name"]) / f"{L['layout']}.mp4"
                d.parent.mkdir(parents=True, exist_ok=True)
                if not d.exists() or d.stat().st_size != Path(L["video"]).stat().st_size:
                    shutil.copy2(L["video"], d)
                L["src"] = os.path.relpath(d, dest)
                n_vid += 1
            elif L["video"]:
                L["src"] = os.path.relpath(L["video"], dest)
                n_vid += 1
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["cat"], []).append(r)
    h = [f"<!doctype html><html lang='zh'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>{_e(title)}</title>"
         # claude.ai needs a plain-language summary to index a published page
         f"<meta name='claude:search' content='{_e(title)}：机器人仿真基准任务（BMK）的验收报告。"
         f"每个任务列出名称、中英文指令、判定阈值和通过情况，每个 layout 附一段参考解的渲染视频，可直接播放。'>"
         f"<style>{CSS}</style></head><body><main>",
         f"<h1>{_e(title)}</h1><div class='mut small'>生成于 {time.strftime('%Y-%m-%d %H:%M')} · {len(rows)} 个 BMK · "
         f"{n_lay} 个 layout · {n_vid} 个参考解视频 · bmkgen/bmk_report.py</div>",
         "<h2>总览</h2><table><tr><th>编号</th><th>类别</th><th>任务</th><th>给机器人的指令</th><th>layout</th><th>参考解</th><th>时长上限</th><th>视频</th></tr>"]
    for r in rows:
        nv = sum(1 for L in r["layouts"] if L.get("src"))
        h.append(f"<tr><td><a href='#{_e(r['package_name'])}'>{_e(r['code'] or '—')}</a></td><td>{_e(r['cat'])}</td>"
                 f"<td>{_e(r['name'])}</td><td>{_e((r['instr_zh'] or [''])[0])}</td><td>{len(r['layouts'])}</td>"
                 f"<td>{_e(_ref_cell(r))}</td><td>{_e(r['t_max'])} s</td>"
                 f"<td class='{'ok' if nv == len(r['layouts']) else 'bad'}'>{nv}/{len(r['layouts'])}</td></tr>")
    h.append("</table>")
    for cat in sorted(by_cat, key=lambda c: (list(CATEGORIES.values()) + ["其他"]).index(c)):
        h.append(f"<h2>{_e(cat)}</h2>")
        for r in by_cat[cat]:
            h.append(_bmk_html(r))
    h.append("</main></body></html>")
    p = dest / "index.html"
    p.write_text("\n".join(h), encoding="utf-8")
    (dest / "bmk_report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    return p


def _ref_cell(r: dict) -> str:
    """overview cell: passing layouts; reference solution off -> what was checked instead"""
    if r.get("ref_mode") == "off":
        return f"未跑（便宜检查 {r.get('ref') or ''}）"
    return r.get("ref") or ""


def _ref_line(r: dict) -> str:
    if r.get("ref_mode") == "off":
        return (f"参考解：按要求未跑（oracle.reference_solution 关）；layout 只过了可达与碰撞、静置稳定、离线 IK 规划、"
                f"空策略判失败这几项检查：包内 {r.get('ref')}，全部 layout {r.get('ref_all')}")
    return f"参考解：包内 {r.get('ref')}，全部 layout {r.get('ref_all')}"


def _bmk_html(r: dict) -> str:
    caps = " ".join(f"<span class='tag'>{_e(CAP_ZH.get(c, c))}</span>" for c in r["caps"])
    nulls = r["nulls"]
    if nulls:
        nl = "；".join(f"{NULL_ZH.get(k, k)} <span class='{'ok' if v else 'bad'}'>{'判失败 ✓' if v else '未判失败 ✗'}</span>"
                      for k, v in nulls.items())
    else:
        nl = "<span class='mut'>无记录</span>"
    steps = "".join(f"<li><code>{_e(s.get('id'))}</code>{' · 保持 ' + _e(s.get('hold_s')) + ' s' if s.get('hold_s') else ''}"
                    f"<div class='mut small'>{_e(_expr(s.get('expr')))}</div></li>" for s in r["steps"])
    fails = "".join(f"<li><code>{_e(k)}</code> {_e(v)}</li>" for k, v in r["fails"].items())
    pkgs = r.get("packages") or [r["package"]]
    names = []
    for L in r["layouts"]:
        n = L.get("package_name") or r["package_name"]
        if n not in names:
            names.append(n)
    man = " ".join(f"configs/bmkgen/{n}/manifest.json" for n in names)
    inst = "\n".join(f"bash tools/bmk.sh install-bmk {q}" for q in pkgs)
    acc = "\n".join(f"python -m bmkgen.cli accept {y} --detach" for y in (r.get("project_yamls") or [r["project_yaml"]]))
    cmds = (f"# 安装评测包（在 evaluate_sim_bmk 目录里）\n{inst}\n"
            f"# 运行评测\nMANIFEST={man} bash tools/bmk.sh run \"<deadline>\"\n"
            f"# 重新生成这个 BMK（create_bmk 目录里）\n{acc}")
    vids = []
    for L in r["layouts"]:
        cap = f"{_e(L['layout'])} · " + (f"参考解 {_e(L['ref_s'])} s" if L.get("ref_s") is not None else "未跑参考解") + \
            (f" · 上限 {_e(L['t_max_s'])} s" if L.get("t_max_s") else "")
        if L.get("src"):
            vids.append(f"<div class='vid'><video controls preload='metadata' src='{_e(L['src'])}'></video><div class='cap'>{cap}</div></div>")
        else:
            vids.append(f"<div class='vid'><div class='none'>未渲染视频</div><div class='cap'>{cap}</div></div>")
    instr = "".join(f"<div class='instr'>“{_e(z)}”</div>" for z in r["instr_zh"])
    return (f"<section class='bmk' id='{_e(r['package_name'])}'><div class='head'><h3>{_e(r['code'])} {_e(r['name'])}</h3>{caps}</div>"
            f"{instr}<div class='mut'>{_e(r['instr_en'])}</div>"
            f"<div class='grid'>{''.join(vids)}</div>"
            f"<div class='cols'><div><b>成功条件</b>（目标步骤 <code>{_e(_expr(r['goal']))}</code>，按顺序完成；"
            f"时长上限 {_e(r['t_max'])} s）<ul>{steps}</ul>"
            f"<b>判失败的情况</b><ul>{fails}</ul>"
            f"<div class='small'>违规即失败：{_e('、'.join(r['violations']) or '无')}</div></div>"
            f"<div><b>验收</b><ul><li>{_e(_ref_line(r))}</li>"
            f"<li>空策略：{nl}</li><li>任务 id <code>{_e(r['task_id'])}</code> · 项目 <code>{_e('、'.join(r.get('projects') or [r['project']]))}</code> · "
            f"生成代码 <code>{_e(r['commit'])}</code> · 导出 {_e(r['created'])}</li></ul>"
            f"<b>命令</b><pre>{_e(cmds)}</pre></div></div></section>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bmkgen bmk-report", description=__doc__.split("\n")[0])
    ap.add_argument("projects", nargs="+")
    ap.add_argument("--dest", help="report directory (default: <out>/bmk_report of the first project)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--no-copy", action="store_true", help="link the videos where they are instead of copying them")
    a = ap.parse_args(argv)
    rows = collect(a.projects)
    if a.dest:
        dest = Path(a.dest)
    else:
        from .pipeline import Ctx, Project
        dest = Path(Ctx(Project.load(a.projects[0]), llm_enabled=False).out) / "bmk_report"
    title = a.title or (f"BMK 报告 · {rows[0]['project']}" if len(a.projects) == 1 and rows else "BMK 报告")
    p = render(rows, dest, title, copy_videos=not a.no_copy)
    miss = [(r["package_name"], L["layout"]) for r in rows for L in r["layouts"] if not L.get("src")]
    print(f"bmk-report: {len(rows)} BMKs, {sum(len(r['layouts']) for r in rows)} layouts, {len(miss)} without video -> {p}")
    for m in miss:
        print(f"  no video: {m[0]} {m[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
