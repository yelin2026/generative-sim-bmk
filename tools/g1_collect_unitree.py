"""collect the G1 packages into bmkgen_out/20261204_unitree/: NN_CODE_中文名__eval_package_<proj>__<task>.tar.gz + README.md
+ SHA256SUMS. Run from the g1_nine worktree with .venv/bin/python (exports again from the current reports)."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/yelin/codes/genie_sim_assets/bmkgen_out/20261204_unitree")
ITEMS = [  # (no, code, 中文名, project, task, 说明)
    (1, "NAV-1", "直线", "g1_nav", "nav_straight", "同 G2 版（超市，走到收银台前面朝可乐停下）"),
    (2, "NAV-2", "转弯", "g1_nav", "nav_turn", "同 G2 版"),
    (3, "NAV-3", "避障", "g1_nav_avoid", "nav_avoid", "同 G2 版（两个纸箱挡路）"),
    (4, "GRS-1", "台到台面", "g1_grs", "grs_table_to_counter",
     "苹果改从货架 S16（0.836 m）拿，放到收银台 S19；G2 版从工作台 S12（0.716 m）拿：G1 站着从上方抓低处苹果 10/10 失败，下蹲伸手骨盆漂移 34–40 cm"),
    (5, "GRS-2", "货架到购物车", "g1_cart_grs2", "grs2_shelf_to_cart", "同 G2 版（墙边 3 号货架下层 0.836 m → 旁边的购物车）"),
    (6, "GRS-3", "低层货架到购物车", "g1_cart_grs3", "grs3_low_shelf_to_cart",
     "改为墙边 4 号货架下层（0.843 m）；G2 版是中央货架最底层（0.594 m，下蹲），G1 下蹲伸手漂移 34–40 cm、站着够不到，更低的货架层没有 G1 站位"),
    (7, "PLC-1", "购物车到货架", "g1_cart_plc1", "plc1_cart_to_shelf",
     "玩具盒立着放在筐里两个叠放的纸箱上（约 0.79 m），侧抓，立着放回货架；G2 版盒子平躺在筐底、空中翻转后放（G1 两指手无手内翻转，筐底 0.47 m 站着够不到）"),
    (8, "PLC-2", "货架槽位", "g1_slot", "plc_shelf_slot",
     "改为从墙边货架下层拿可乐，放到收银台上两瓶饮料中间（每侧空 9 cm）；G2 版放到中央货架中层（1.04 m）槽位：G1 在该高度放置 6/6 失败（掉落 / 撞倒 / 摔倒），货架下层摆满商品放不下槽位"),
    (9, "PLC-3", "购物车到收银台", "g1_cart_plc3", "plc3_cart_to_checkout",
     "可乐放在筐里两个叠放的纸箱上（约 0.79 m），侧抓后放到收银台；G2 版在筐底（0.47 m，G1 站着够不到）"),
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    rows, files = [], []
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    for no, code, zh, proj, task, note in ITEMS:
        rep_f = ROOT / proj / "artifacts" / "g1_accept" / "report.json"
        rep = json.loads(rep_f.read_text()).get(task) if rep_f.exists() else None
        if not rep or not rep["accepted_layouts"]:
            rows.append((no, code, zh, 0, f"{(rep or {}).get('n_accepted', 0)}/{(rep or {}).get('n_layouts', '-')}", "—", note, "未导出：没有参考解成功的 layout"))
            continue
        r = subprocess.run([sys.executable, "-m", "bmkgen.robots.g1_export", f"projects/{proj}.yaml", "--task", task],
                           capture_output=True, text=True)
        info = json.loads((ROOT / proj / "eval_package" / f"eval_package_{proj}__{task}" / "BMK_PACKAGE.json").read_text())
        src = Path(info.get("tarball") or ROOT / proj / "eval_package" / f"eval_package_{proj}__{task}.tar.gz")
        name = f"{no:02d}_{code}_{zh}__eval_package_{proj}__{task}.tar.gz"
        shutil.copy2(src, ROOT / name)
        files.append(name)
        n = len(info["layouts"])
        nulls = "通过" if rep["nulls_ok"] else "未全部判失败"
        status = "验收通过" if n >= 5 and rep["nulls_ok"] and rep["validate"] and rep["compile"] else \
            ("layout 不足 5 个" if n < 5 else "空策略 / 判定卡未全部通过")
        rows.append((no, code, zh, n, f"{rep['n_accepted']}/{rep['n_layouts']}", nulls, note, status))
    lines = [
        "# 九个宇树 G1 版 BMK（导航 / 抓取 / 放置，2026-12-07 / 12-08）", "",
        "- 来源：`../20261204/packages_27/` 里 9 个 G2 BMK 的 G1 版本，用 create_bmk 分支 `g1-nine`（" + commit + "）生成，"
        "机器人 `robot: {preset: g1}`（宇树 G1 29 自由度 + Dex1 两指手，行走 GEAR-SONIC）。项目文件 `projects/g1_*.yaml`，每个项目的原件在本目录下同名子目录。",
        "- 评测运行器：evaluate_sim_bmk `tools/g1/run_episode.py --scene <任务 USD> --base floating`（需要分支 `g1-scene` 的 `--scene`）。"
        "每个包里有 README（安装和运行命令）、参考解计划 `ref/plans/`、判定卡、合同和 manifest。",
        "- 验收：参考解在包内每个 layout 都成功（最多试 5 次，记录成功次数）；三种空策略（stand_still / declare_done / flail）判失败；"
        "判定卡 validate / compile 通过；t_max = 参考解最长用时 × 2。",
        "- G1 参考解只在站姿下抓放：子测试显示，蹲姿伸手时 SONIC 骨盆漂移 34–40 cm，站姿只有 3–4 cm。所以物品要在约 0.8 m 以上，"
        "部分任务的源 / 目标位置相对 G2 版做了调整，见“和 G2 版的差别”一列。", "",
        "| # | 编号 | 任务 | 包内 layout 数 | 参考解成功 layout / 采样 layout | 空策略 | 和 G2 版的差别 | 状态 |",
        "|---|---|---|---|---|---|---|---|"]
    for no, code, zh, n, acc, nulls, note, status in rows:
        lines.append(f"| {no} | {code} | {zh} | {n} | {acc} | {nulls} | {note} | {status} |")
    lines += ["", "文件名：`序号_编号_中文名__原包名.tar.gz`；`SHA256SUMS` 是本目录下各包的校验值。"]
    (ROOT / "README.md").write_text("\n".join(lines) + "\n")
    (ROOT / "SHA256SUMS").write_text("".join(f"{sha(ROOT / f)}  {f}\n" for f in sorted(files)))
    for r in rows:
        print(r[:6], r[7])


if __name__ == "__main__":
    main()
