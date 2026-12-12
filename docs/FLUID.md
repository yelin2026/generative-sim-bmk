# 液体 BMK（pour / liq_carry）经验手册

2026-11-30 起的液体族（模板 `pour`、`liq_carry`）在 LIQ-1/2/3 上踩过的坑，按"发现得越早越便宜"排序。
代码入口：`bmkgen/fluid.py`（粒子、容器几何、判定绑定）、`bmkgen/primitives.py` 的 `pour_step` / `_pour`、
`tools/fluid_prep.py`（烘焙带壁面碰撞的 `_fluid.usda` 和粒子模板 `_fluid_tpl.usda`）、
`tools/pour_check.py`（秒级可行性预检）、`bmkgen/exec_doctor.py`（失败诊断 agent）。

## 1. 选资产：先过 `pour_check`，别用仿真去试

```bash
tools/pour_check.py projects/pour/liq2.yaml      # 整个项目的每一对
tools/pour_check.py mug/ppdqbj bowl/hynhgz       # 单独一对
```

`bmkgen.fluid.pour_feasible(src, dst, grasp)` 的三条硬规则，都是赔过仿真机时的：

| 量 | 阈值 | 为什么 |
|---|---|---|
| 源容器窄轴外廓 `grip_w` | ≥ 0.088 m 直接判死，≥ 0.084 m 警告 | G2 夹爪开口 0.10 m 减去 0.01 m 余量；实测 0.090 必抓空，0.085/0.084 勉强过 |
| 口径比 `接收内口半径 / 源口半径` | < 1.25 判死，< 1.8 警告 | 无嘴容器是沿整圈边缘淌一片水，源口比接收口宽就必然洒（LIQ-2 v1：杯 0.0354 → 咖啡杯 0.0322，三布局全废） |
| 抓取方式 | 有嘴壶 / 需要捏把手的一律不做 | G2 捏不住把手（12-05 结论），只做"抱住圆柱身"的 body grasp |

还有两条经验值，没写成规则但选资产时先看一眼：接收容器用搅拌盆 / 大碗这类敞口件（内口半径 0.08–0.12 m）
最稳；源容器越浅越宽，倒空需要的倾角越大（见第 3 条）。

## 2. 烘焙资产：`tools/fluid_prep.py`，产物要同步到 CPFS

每个源 / 接收容器都要 `tools/fluid_prep.py` 生成 `<id>_fluid.usda`（壁面碰撞环）和 `<id>_fluid_tpl.usda`
（PBD 粒子模板），打印出来的 `rim r` 就是上面口径比用的半径。生成完 **rsync 到
`mm-dev8:/mnt/training/robot_learning/users/yelin/sim/genie_sim_assets/objects/...`**，否则仿真机找不到。

容器的水漏光、水停在原地不跟着容器走 → 是壁面碰撞没烘好，重跑 `fluid_prep`，不是运动问题
（doctor 的 `fluid_container_leak`）。

## 3. 倾倒几何：倒不空和洒出来是两回事

* `POUR_TILT_DEG` 默认 105°。宽浅的马克杯在 105° 还剩 13.5 % 的水（12-12 LIQ-2），135° 才倒得干净。
  项目里写 `tasks.pour.tilt_deg`，doctor 用 `pour_tilt_deg` 旋钮。
* 水还在流就超时 → `hold_pts`（默认 50，body grasp 100）加大；doctor 旋钮 `pour_hold_pts`。
* `fluid.cavity()` 返回的 `r_out` **是到包围盒角点的距离**，不是半径：圆容器会被放大 √2
  （12-12：9.1×7.2 cm 的咖啡杯读成 6.76 cm，预倒位点被推远 3 cm）。`primitives._r_out` 已改成取
  `min(cavity.r_out, 外廓半宽)`，自己写新逻辑时别再直接用 `r_out`。

## 4. 判定：先确认"洒出"是真的洒了

判定绑定（s6 写进 manifest 的 `geo.fluid`）是两个竖直圆柱：`src_env`（还在源容器里）、`dst_cav`（倒进去了），
两处都不在的算 `fluid.spilled`。静止的 PBD 粒子中心会沉到网格底面以下几毫米，而 `cavity()` 读的是壁面碰撞环
的底（厚底碗还会把它抬高）——12-12 LIQ-2 三个布局 11–21 % 的水就是这样被判成"洒出"，实际全在碗里，
离碗轴不到 6 cm。现在 `CAVITY_FLOOR_PAD_M = 0.02`（接收）、`SRC_FLOOR_PAD_M = 0.01`（源，深了会把杯脚边
的水洼算成"还在杯里"，低估洒出）。

**所以看到 `spilled` 先别改几何**：

```bash
python -m bmkgen.exec_doctor projects/pour/liqN.yaml --task <task> --layout L0 --dry-run --no-llm
```

doctor 的 `fluid_follow` 会按绑定的圆柱重算末帧的 `in_src / in_dst / spilled`，并给出"洒出"的水里有多少
`under_floor`（在接收容器半径内、底面下 3 cm 以内）。判定分三类：

| 分类 | 含义 | 该改哪里 |
|---|---|---|
| `fluid_judge_floor` | ≥ 50 % 的"洒出"水贴着接收容器底 | 判定/绑定问题，调 `CAVITY_FLOOR_PAD_M` 或修容器内腔测量，重建 s6 —— 任何 plan 旋钮都没用 |
| `fluid_not_emptied` | 末帧 ≥ 8 % 的水还在源容器 | 倾角 / 保持时长：`pour_tilt_deg`、`pour_hold_pts` |
| `fluid_container_leak` | 容器动了但水没跟着 | 资产：重跑 `tools/fluid_prep.py` |
| `fluid_receiver_pushed` | 接收容器末态离布局位置 ≥ 3 cm 且洒出 > 10 % | 水流把碗推走了，后面的水落在原位置：`pour_lip_back_m`（把落点拉向碗口中心）、`pour_late_drop_m`（倒得更低）|
| `fluid_spill` | 其余 | 真洒了：减速 `slow`、改预倒位点、换资产对 |

**比例一定要按容器的实时位姿算，不能用布局位姿。** 判定器用的是回合里容器当前的位置，碗被水流推走 5 cm，
它的内腔也跟着走；拿布局位姿去量会得出完全不同的结论（12-12 LIQ-2 L0：布局位姿 0.93 在碗里，实时位姿 0.62，
判定器给的就是 0.62）。`fluid_follow` 读 `targets.json` 的末态位姿（经 `_base_to_world` 转回世界系）优先，
取不到才退回布局位姿。

`fluid_follow` 还有一道自检：t=0 时所有水都在源容器里，如果布局文件里的源位置离水 > 5 cm，说明布局文件
和这次运行的构建对不上（样式迁移会重写布局），此时不给比例，只报 `pose_mismatch_m`——别拿它下结论，重建重跑。

## 5. 机器时间

液体回合比干任务慢（粒子 + 长时间保持）：一个 pour 回合 8–50 分钟。**不要因为是流体就提高每张卡的 slot 数**
（见记忆 `slots-per-gpu`），铺到多台机器上。验收链固定是 s5 → 锚点单布局 → 样式迁移 → 三布局，
`--keep-passed` 让已过的布局不重跑；改了 `bmkgen/fluid.py` 会动 s6 的输入哈希，三个布局都会重跑，这是对的。
