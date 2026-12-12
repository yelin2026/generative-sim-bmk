#!/usr/bin/env python3
"""pour BMK 的资产可行性预检：在求解布局、跑仿真之前几秒钟给出结论。

    tools/pour_check.py projects/pour/liq2.yaml          # 项目里每一对 (源, 接收) 加每个样式
    tools/pour_check.py mug/ppdqbj bowl/hynhgz           # 两个 behavior1k_dec 资产直接比

判据和阈值见 bmkgen/fluid.py 的 pour_feasible。未烘焙的资产会先提示用 tools/fluid_prep.py 烘焙。
退出码 1 = 有组合判定为 fail。
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bmkgen.fluid import pour_feasible                                      # noqa: E402

A = "/home/yelin/codes/genie_sim_assets/objects/behavior1k_dec"
MARK = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL"}


def usd(name: str) -> str:
    """cat/id -> its baked *_fluid.usda, or the path as given"""
    if name.endswith(".usda") or name.endswith(".usd"):
        return name
    k = name.split("/")[-1]
    return f"{A}/{name}/usd/{k}_fluid.usda"


def pairs_of(path: str):
    """(source, receiver, label) of a project yaml: the task's own pair plus every style variant"""
    import yaml
    p = yaml.safe_load(open(path))
    ap = {a["id"]: a["path"].replace("{assets_root}", os.path.dirname(A.rstrip("/").rsplit("/objects", 1)[0]) + "/genie_sim_assets")
          for a in p.get("assets") or []}
    ap = {k: re.sub(r"^.*?(/home/\S+)$", r"\1", v) if v.startswith("/") else v for k, v in ap.items()}
    pc = (p.get("tasks") or {}).get("pour") or {}
    out = []
    for s in pc.get("sources") or []:
        for d in pc.get("receivers") or []:
            out.append((ap.get(s, s), ap.get(d, d), f"{s} -> {d}"))
    for i, v in enumerate(p.get("style_variants") or [], 2):
        out.append((ap.get(v["obj"], v["obj"]), ap.get(v["container"], v["container"]),
                    f"L{i}: {v['obj']} -> {v['container']}"))
    return pc.get("grasp", "side"), out


def main(argv):
    if len(argv) == 1 and argv[0].endswith((".yaml", ".yml")):
        grasp, rows = pairs_of(argv[0])
    elif len(argv) == 2:
        grasp, rows = "body", [(usd(argv[0]), usd(argv[1]), f"{argv[0]} -> {argv[1]}")]
    else:
        print(__doc__); return 2
    bad = 0
    print("%-4s %-46s %7s %7s %7s %6s  %s" % ("", "pair", "grip_w", "rim_r", "mouth_r", "ratio", "why"))
    for s, d, label in rows:
        for f in (s, d):
            if not os.path.exists(f):
                print("%-4s %-46s  %s" % ("??", label, f"not baked: {f} (run tools/fluid_prep.py on it)"))
                break
        else:
            r = pour_feasible(s, d, grasp)
            bad += not r["ok"]
            print("%-4s %-46s %7.3f %7.4f %7.4f %6.2f  %s"
                  % (MARK[r["level"]], label, r["grip_w"], r["rim_r"], r["mouth_r"], r["ratio"], r["why"]))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
