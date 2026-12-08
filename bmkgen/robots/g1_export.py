"""Evaluation package of a Unitree G1 BMK (robot.preset g1): one package per task, layouts whose reference solution
succeeded in tools/g1_accept.py (artifacts/g1_accept/report.json), in L order, at most --max-layouts.

    .venv/bin/python -m bmkgen.robots.g1_export projects/g1_nav.yaml [--task nav_straight] [--max-layouts 5] [--dest DIR]

Package eval_package_<project>__<task_id>/ (format bmkgen-eval-g1/1):
  repo/configs/bmkgen/<project>__<task_id>/manifest.json   one entry per layout: task, task_id, layout, template, spec,
                                                         contract (relative to the evaluate_sim_bmk checkout), bindings,
                                                         robot start, scene_usd (relative to the assets root),
                                                         t_max_steps, control_hz, instruction(_zh), platform g1_dex1,
                                                         base, ref (reference-solution result), plan (ref/plans/...)
  repo/configs/bmkgen/<project>__<task_id>/cards/<task_id>.yaml, contract.yaml
  genie_sim_assets/<out rel>/g1_tasks/...                 task USDs + the layers they reference inside the out dir
                                                         (Dex1 physics layer, objects layer, scene wrappers, s0 layers)
  ref/plans/<task>.json                                  reference-solution plans (bmkgen/oracle_server_g1.py --plan)
  BMK_PACKAGE.json, README.md, SHA256SUMS
evaluate_sim_bmk runs a layout with tools/g1/run_episode.py --scene /geniesim_assets/<scene_usd> --base floating
(BMK_SPEC / BMK_BINDINGS / BMK_CONTRACT from the manifest) or the batch tools/g1/a2a/devbox_batch.sh MANIFEST=...;
the reference solution with generative-sim-bmk tools/g1_episode.sh <manifest_g1.json> <task> ...
"""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import time
from pathlib import Path

from ..export_eval import _Closure, _code_version, _roots, _sha

FORMAT = "bmkgen-eval-g1/1"


def build(project_path: str, task_id: str, max_layouts: int = 5, dest: str = "", log=print) -> dict:
    from ..pipeline import Ctx, Project
    p = Project.load(project_path)
    ctx = Ctx(p, llm_enabled=False)
    out = ctx.out
    assets, _ = _roots(p)
    man = [e for e in json.loads((out / "manifest_g1.json").read_text()) if e["task_id"] == task_id]
    rep = json.loads((out / "artifacts" / "g1_accept" / "report.json").read_text())[task_id]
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
            "platform": e["platform"], "base": e["base"], "bindings": e["bindings"], "robot": e["robot"], "arm": e["arm"],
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
    (pdir / "manifest.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False))
    REPO = Path(__file__).resolve().parents[2]
    info = {"format": FORMAT, "project": name, "robot": "unitree_g1_dex1 (walking, GEAR-SONIC; unitree_g1_loco)",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "manifest": str(rel / "manifest.json"),
            "task_id": task_id, "template": rep["template"], "layouts": [x["layout"] for x in entries],
            "ref_success": f"{len(entries)}/{len(entries)}",
            "ref_success_all_layouts": f"{rep['n_accepted']}/{rep['n_layouts']}",
            "null_policies": {k: {"ok": v["ok"], "end_reason": v.get("end_reason"), "failure_tags": v.get("failure_tags"),
                                  "layout": v.get("layout")} for k, v in rep["nulls"].items()},
            "card_validate": rep["validate"], "card_compile": rep["compile"], "t_max_s": rep.get("t_max_s"),
            "oracle_max_s": rep.get("oracle_max_s"),
            "reference_env": {k: str(v) for k, v in (p.raw.get("g1_episode_env") or {}).items()},
            "runner": "evaluate_sim_bmk tools/g1/run_episode.py --scene /geniesim_assets/<scene_usd> --base floating",
            "generator": {"repo": "https://github.com/yelin2026/generative-sim-bmk", "branch": "g1-nine", "commit": _code_version(REPO)},
            "requires": sorted(clo.outside)}
    (root / "BMK_PACKAGE.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    (root / "README.md").write_text(readme(info, entries))
    files = sorted(f for f in root.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (root / "SHA256SUMS").write_text("".join(f"{_sha(f)}  {f.relative_to(root)}\n" for f in files))
    tgz = root.parent / f"eval_package_{name}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(root, arcname=root.name)
    info.update(dir=str(root), tarball=str(tgz))
    log(f"[g1 export] {name}: {len(entries)} layouts {info['layouts']}, {len(clo.inside)} files, "
        f"{len(clo.outside)} base assets required -> {tgz} ({tgz.stat().st_size / 1e6:.1f} MB)")
    return info


def readme(info: dict, entries: list) -> str:
    re_ = info.get("reference_env") or {}
    env = "".join(f"{k}={v} " for k, v in re_.items())
    envd = "、".join(f"`{k}={v}`" for k, v in re_.items()) or "无（默认）"
    e0 = entries[0]
    rows = "\n".join(f"| {x['layout']} | {x['task']} | {x['ref']['duration_s']} | {x['ref']['successes']}/{x['ref']['tries']} |"
                     for x in entries)
    nulls = "、".join(f"{k}：{'判失败' if v['ok'] else '未通过'}（{v['end_reason']}）" for k, v in info["null_policies"].items())
    return f"""# {info['project']}（宇树 G1 评测包）

- 机器人：宇树 G1 29 自由度 + Dex1 两指手，行走（GEAR-SONIC，unitree_g1_loco）。
- 任务：{e0['instruction_zh'] or e0['instruction']}
- 模板：{info['template']}；layout：{', '.join(info['layouts'])}（参考解全部成功；该任务全部 layout 中参考解成功 {info['ref_success_all_layouts']}）。
- 空策略：{nulls}。判定卡 validate {info['card_validate']}，compile {info['card_compile']}；t_max {info['t_max_s']} s（参考解最长 {info['oracle_max_s']} s × 2）。
- 生成代码：generative-sim-bmk 分支 `g1-nine`，{info['generator']['commit']}。

| layout | 任务名 | 参考解用时 (s) | 参考解成功 / 次数 |
|---|---|---|---|
{rows}

## 安装
- `genie_sim_assets/` 下的文件拷到评测机的资产根目录（容器里是 `/geniesim_assets`）；场景底图和物体基础资产（`BMK_PACKAGE.json` 的 `requires`）评测机上要已有。
- `repo/configs/bmkgen/...` 拷到 evaluate_sim_bmk 仓库根目录下。

## 运行
- 单个 layout（自己的策略服务在 `<host:port>`）：
  `BMK_SPEC=<spec> BMK_CONTRACT=<contract> BMK_BINDINGS='<bindings json>' python3 tools/g1/run_episode.py --task <task> --scene /geniesim_assets/<scene_usd> --base floating --policy <host:port> --max-s <t_max_steps / control_hz>`
- 批量（Agent2Act 等）：`MANIFEST={info['manifest']} bash tools/g1/a2a/devbox_batch.sh ...`（需要 evaluate_sim_bmk 分支 g1-scene）。
- 参考解（纯 SONIC）：generative-sim-bmk `{env}tools/g1_episode.sh <manifest_g1.json> <task> <out_dir> <port> oracle <gpu>`，计划文件在 `ref/plans/`。验收时参考解的环境变量：{envd}。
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
    rep = json.loads((out / "artifacts" / "g1_accept" / "report.json").read_text())
    for tid in ([a.task] if a.task else sorted(rep)):
        try:
            build(a.project, tid, a.max_layouts, a.dest)
        except RuntimeError as e:
            print(f"[g1 export] {e}")


if __name__ == "__main__":
    main()
