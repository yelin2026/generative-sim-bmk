"""Evaluation package of a Galaxea R1 Pro + Wuji Hand 2.2 BMK (robot.preset r1pro; copy of g1_export.py): one package per task, layouts whose reference solution
succeeded in tools/r1_accept.py (artifacts/r1_accept/report.json), in L order, at most --max-layouts.

    .venv/bin/python -m bmkgen.robots.r1pro_export projects/galax_nav.yaml [--task nav_straight] [--max-layouts 5] [--dest DIR]

Package eval_package_<project>__<task_id>/ (format bmkgen-eval-r1pro/1):
  repo/configs/bmkgen/<project>__<task_id>/manifest.json   one entry per layout: task, task_id, layout, template, spec,
                                                         contract (relative to the evaluate_sim_bmk checkout), bindings,
                                                         robot start, scene_usd (relative to the assets root),
                                                         t_max_steps, control_hz, instruction(_zh), platform r1pro_wuji,
                                                         base, ref (reference-solution result), plan (ref/plans/...)
  repo/configs/bmkgen/<project>__<task_id>/cards/<task_id>.yaml, contract.yaml
  genie_sim_assets/<out rel>/r1pro_tasks/...                 task USDs + the layers they reference inside the out dir
                                                         (objects layer, scene wrappers, s0 layers)
  ref/plans/<task>.json                                  reference-solution plans (bmkgen/oracle_server_r1pro.py --plan)
  BMK_PACKAGE.json, README.md, SHA256SUMS
evaluate_sim_bmk runs a layout with tools/r1pro/run_episode.py --scene /geniesim_assets/<scene_usd> (branch r1pro-runner,
also copied into repo/) with BMK_SPEC / BMK_BINDINGS / BMK_CONTRACT from the manifest;
the reference solution with generative-sim-bmk tools/r1pro_episode.sh <manifest_r1pro.json> <task> ...
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

from ..export_eval import _Closure, _code_version, _roots, _sha

FORMAT = "bmkgen-eval-r1pro/1"


def build(project_path: str, task_id: str, max_layouts: int = 5, dest: str = "", log=print) -> dict:
    from ..pipeline import Ctx, Project
    p = Project.load(project_path)
    ctx = Ctx(p, llm_enabled=False)
    out = ctx.out
    assets, _ = _roots(p)
    man = [e for e in json.loads((out / "manifest_r1pro.json").read_text()) if e["task_id"] == task_id]
    rep = json.loads((out / "artifacts" / "r1_accept" / "report.json").read_text())[task_id]
    layouts = rep["accepted_layouts"][:max_layouts]
    if not layouts:
        raise RuntimeError(f"{p.name} {task_id}: no layout with a successful reference solution")
    name = f"{p.name}__{task_id}"
    root = Path(dest) / f"eval_package_{name}" if dest else out / "eval_package" / f"eval_package_{name}"
    if root.exists():
        shutil.rmtree(root)
    rel = Path("configs") / "bmkgen" / name
    pdir = root / "repo" / rel
    (pdir / "cards").mkdir(parents=True)
    (root / "ref" / "plans").mkdir(parents=True)
    shutil.copy2(out / "contract.yaml", pdir / "contract.yaml")
    clo = _Closure(assets, out)
    entries = []
    for e in man:
        if e["layout"] not in layouts:
            continue
        card = Path(e["spec"])
        shutil.copy2(card, pdir / "cards" / f"{task_id}.yaml")
        clo.add(assets / e["scene_usd"], e["task"])
        for o in e.get("objects") or []:
            if o.get("usd"):
                clo.add(clo.host(o["usd"], out), e["task"])
        shutil.copy2(e["plan"], root / "ref" / "plans" / f"{e['task']}.json")
        lr = rep["layouts"][e["layout"]]
        ok_runs = [r for r in lr["runs"] if r.get("success")]
        entries.append({
            "task": e["task"], "task_id": task_id, "layout": e["layout"], "template": e["template"],
            "card_id": e.get("card_id"), "spec": str(rel / "cards" / f"{task_id}.yaml"), "contract": str(rel / "contract.yaml"),
            "platform": e["platform"], "base": e.get("base", "holonomic"), "bindings": e["bindings"], "robot": e["robot"], "arm": e["arm"],
            "instruction": e["instruction"], "instruction_zh": e.get("instruction_zh"), "scene_usd": e["scene_usd"],
            "t_max_steps": e["t_max_steps"], "control_hz": e["control_hz"], "physics_hz": e.get("physics_hz"),
            "objects": e.get("objects"), "plan": f"ref/plans/{e['task']}.json",
            "ref": {"ok": True, "tries": lr["tries"], "successes": lr["successes"],
                    "duration_s": round(float(ok_runs[0]["steps_used"]) / float(e["control_hz"]), 1) if ok_runs else None},
            "source": "generative-sim-bmk", "project": name})
    entries.sort(key=lambda x: int(x["layout"].lstrip("L").split("_")[0]))
    for f in clo.inside:
        d = root / "genie_sim_assets" / f.relative_to(clo.assets)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, d)
    RUN_SRC = Path(os.environ.get("R1_EVAL_CODE", str(Path.home() / "codes/mss_wt_r1pro")))
    for f in ("tools/r1pro/run_episode.py", "bmk/adapters/isaac_r1pro.py", "configs/r1pro_hand.json"):
        d = root / "repo" / f
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RUN_SRC / f, d)
    (pdir / "manifest.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False))
    REPO = Path(__file__).resolve().parents[2]
    info = {"format": FORMAT, "project": name, "robot": "galaxea_r1pro + wuji_hand2_2 right (holonomic base on virtual joints; robot/galaxea_r1pro/r1pro_wuji.usda)",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "manifest": str(rel / "manifest.json"),
            "task_id": task_id, "template": rep["template"], "layouts": [x["layout"] for x in entries],
            "ref_success": f"{len(entries)}/{len(entries)}",
            "ref_success_all_layouts": f"{rep['n_accepted']}/{rep['n_layouts']}",
            "null_policies": {k: {"ok": v["ok"], "end_reason": v.get("end_reason"), "failure_tags": v.get("failure_tags"),
                                  "layout": v.get("layout")} for k, v in rep["nulls"].items()},
            "card_validate": rep["validate"], "card_compile": rep["compile"], "t_max_s": rep.get("t_max_s"),
            "oracle_max_s": rep.get("oracle_max_s"),
            "runner": "evaluate_sim_bmk tools/r1pro/run_episode.py --scene /geniesim_assets/<scene_usd> (branch r1pro-runner; copy in repo/)",
            "generator": {"repo": "https://github.com/yelin2026/generative-sim-bmk", "branch": "galax-dex", "commit": _code_version(REPO)},
            "requires": sorted(clo.outside)}
    (root / "BMK_PACKAGE.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    (root / "README.md").write_text(readme(info, entries))
    files = sorted(f for f in root.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (root / "SHA256SUMS").write_text("".join(f"{_sha(f)}  {f.relative_to(root)}\n" for f in files))
    tgz = root.parent / f"eval_package_{name}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(root, arcname=root.name)
    info.update(dir=str(root), tarball=str(tgz))
    log(f"[r1pro export] {name}: {len(entries)} layouts {info['layouts']}, {len(clo.inside)} files, "
        f"{len(clo.outside)} base assets required -> {tgz} ({tgz.stat().st_size / 1e6:.1f} MB)")
    return info


def readme(info: dict, entries: list) -> str:
    rows = "\n".join(f"| {e['layout']} | {e['task']} | {e['ref']['duration_s']} | {e['ref']['successes']}/{e['ref']['tries']} |"
                     for e in entries)
    nulls = "、".join(f"{k}：{'判失败' if v['ok'] else '未判失败'}（{v.get('end_reason')}）" for k, v in info["null_policies"].items())
    task = entries[0].get("instruction_zh") or entries[0]["instruction"]
    return f"""# {info['project']}（星海图 R1 Pro + Wuji 灵巧手评测包）

- 机器人：星海图 Galaxea R1 Pro（全向底盘，虚拟关节）+ Wuji Hand 2.2 右手（20 自由度），模型 `robot/galaxea_r1pro/r1pro_wuji.usda`（OmniGibson 资产 MIT + wuji-description MIT；增益取自 OmniGibson / wuji-sim）。
- 任务：{task}
- 模板：{info['template']}；layout：{', '.join(info['layouts'])}（参考解全部成功；该任务全部 layout 中参考解成功 {info['ref_success_all_layouts']}）。
- 空策略：{nulls}。判定卡 validate {info['card_validate']}，compile {info['card_compile']}；t_max {info['t_max_s']} s（参考解最长 {info['oracle_max_s']} s）。
- 生成代码：generative-sim-bmk 分支 `galax-dex`，{info['generator']['commit']}；回放程序：evaluate_sim_bmk 分支 `r1pro-runner`（`repo/` 里有拷贝）。

| layout | 任务名 | 参考解用时 (s) | 参考解成功 / 次数 |
|---|---|---|---|
{rows}

## 安装
- `genie_sim_assets/` 下的文件拷到评测机的资产根目录（容器里是 `/geniesim_assets`）；场景底图、物体基础资产和机器人目录 `robot/galaxea_r1pro/`（`BMK_PACKAGE.json` 的 `requires`）评测机上要已有。
- `repo/` 拷到 evaluate_sim_bmk 仓库根目录下（`configs/bmkgen/...`、`tools/r1pro/run_episode.py`、`bmk/adapters/isaac_r1pro.py`、`configs/r1pro_hand.json`）。

## 运行
- 单个 layout（自己的策略服务在 `<host:port>`，接口 r1pro-bmk/0.1，见 run_episode.py 文件头）：
  `BMK_SPEC=<spec> BMK_CONTRACT=<contract> BMK_BINDINGS='<bindings json>' python3 tools/r1pro/run_episode.py --task <task> --scene /geniesim_assets/<scene_usd> --policy <host:port> --max-s <t_max_steps / control_hz>`
- 参考解：generative-sim-bmk `tools/r1pro_episode.sh <manifest_r1pro.json> <task> <out_dir> <port> oracle <gpu>`，计划文件在 `ref/plans/`。
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--task", default="")
    ap.add_argument("--max-layouts", type=int, default=5)
    ap.add_argument("--dest", default="")
    a = ap.parse_args()
    from ..pipeline import Ctx, Project
    out = Ctx(Project.load(a.project), llm_enabled=False).out
    rep = json.loads((out / "artifacts" / "r1_accept" / "report.json").read_text())
    for tid in ([a.task] if a.task else sorted(rep)):
        try:
            build(a.project, tid, a.max_layouts, a.dest)
        except RuntimeError as e:
            print(f"[r1pro export] {e}")


if __name__ == "__main__":
    main()
