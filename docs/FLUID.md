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
* `fluid.cavity()` 返回的 `r_out` **是到包围盒角点的距离，而且量的是内腔**，两头都不对：圆容器被放大 √2
  （12-12：9.1×7.2 cm 的咖啡杯读成 6.76 cm），厚壁碗又被缩小（LIQ-2 L0：21.6 cm 的碗读成 9.6 cm，实际 10.8）。
  容器的内腔跟它的外廓没有关系，**预倒站位只能用外廓半宽**（`primitives._r_out`，不再读 cavity）。
* **预倒站位要让两个物体真的分开，而且源容器要按最宽处算。** 落点是杯口的 lip，但把手比 lip 伸得更远：
  LIQ-2 的马克杯外廓 14.0×10.4 cm（半宽 7.0），lip 只到 4.5 cm，差的 2.5 cm 正好压在碗沿上。
  `pour_step` 现在按 `pre_back = 接收外廓半径 + POUR_RIM_CLEAR_M + (源最宽半径 − lip 半径)` 站位，
  两个半径都从资产原点量（s0 把原点放在外廓包围盒中心，内腔中心是另一个原点，混用会少 1 cm）。
* **预倒位要从接收容器口沿上方降下去，不能平着插进去。** 预倒位本身是"源容器吊在接收容器旁边"：
  lip 只比碗口高 `clear`（2 cm），而源容器的身子整个挂在碗口平面以下（10 cm 的马克杯挂低 8 cm）。
  也就是说，站位算得再准，也只有横向那 1.5 cm 空气在挡着；任何在这个高度横向平移过去的路径都会刮到碗沿。
  12-12 LIQ-2 L0 就是这样：站位已经修对了，杯子仍在 t=27.8 s（倒水前 7 秒）撞上碗。
  `_pour` 现在先抬到 `src_h + POUR_RIM_V_CLEAR_M − clear − pre_up` 的高度横移，再垂直降到预倒位，
  倒完也原路抬出去；抬高解不出 IK 时退回旧路径。plan 里因此多了 `src_h` 字段。
* **源容器比碗口宽，就必须从更高处倒。** 倾倒末态（lip 到碗口中心）时源容器的身子仍然摊在 `lip 半径 + 源半径` 上，
  这个值超过碗的**内径**就塞不进碗口，身子只能压在碗沿上。12-12 LIQ-2 L0：马克杯 6.5 + lip 4.5 = 11.0 cm，
  碗内径 8.45 cm，2 cm 的倒水高度让它从 t=21.5 s 起骑在碗沿上（874 帧接触、最大 172 N），把碗推走 4.4 cm。
  `pour_clearance` 现在在这种情况下把 `clear` 抬到 `源高 × cos(descend) + 1 cm`（LIQ-2 = 6.1 cm），
  相当于手端着宽口杯倒水的高度。**只judge末态**：中间角度源容器正在倾斜、重心外让，用"最宽点配最低点"去卡
  会误杀 LIQ-1/LIQ-3（它们的杯子直到放回桌面前都没碰过碗）。

## 3b. 派仿真之前先做静态体检

12-12 这批 BMK 花了 37 小时，其中约 30 小时是返工：4 个 bug 各自要跑完一轮 30–60 分钟的验收才暴露，
而 4 个全是 s6 手上已有的数字之间的几何矛盾，毫秒级就能判。所以 `bmkgen/plan_check.py` 在 s6 建完 plan、
派去 GPU 之前跑一遍纯算术检查：

| 检查 | 问什么 | 对应踩过的坑 |
|---|---|---|
| `pour.standoff` | 预倒位两个外廓之间还剩多少空气 | 杯子停在碗沿上，98 N 推走碗 |
| `pour.approach` | plan 有没有 `src_h`，抬高后是否真的越过碗沿 | 横移进场刮碗 |
| `pour.body_rides_rim` | 末态源容器身子塞不塞得进碗口、倒水高度够不够 | 杯身骑在碗沿上倒水，碗被推走 |
| `fluid.judge_floor` / `judge_rim` / `judge_radius` | 判定圆柱和实测内腔对不对得上 | 碗里的水被判洒出 |
| `fluid.capacity` | 源容器的水比接收容器的容积还多吗 | —（预防） |
| `pour.landing` | `lip_back` 拉过头、落点掉到碗口外 | —（预防） |
| `pour.pair` | 口径比、G2 抓握宽度（`fluid.pour_feasible`） | 已有 |

`fail` = 这个布局按计划不可能成，accept 的 keep 阶段直接不派；`warn` 只记进 review。
**宁可漏报不可误报**：误杀一个好布局比漏掉一个 bug 贵。
不重建也能复查：`python -m bmkgen.plan_check <run 目录> [task/layout ...]`。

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
| `fluid_standoff_short` | 接收容器动了 ≥ 3 cm，**而且规划的预倒站位本来就压在它身上**（margin < 0.5 cm） | 几何问题，不是旋钮：修 `pour_clearance` / `_r_out` / 源容器外廓，重建 s6。推走它的是机械臂不是水流 |
| `fluid_receiver_pushed` | 接收容器末态离布局位置 ≥ 3 cm、洒出 > 10 %，且站位是够的 | 水流把碗推走了，后面的水落在原位置：`pour_lip_back_m`（把落点拉向碗口中心）、`pour_late_drop_m`（倒得更低）|
| `fluid_spill` | 其余 | 真洒了：减速 `slow`、改预倒位点、换资产对 |

**比例一定要按容器的实时位姿算，不能用布局位姿。** 判定器用的是回合里容器当前的位置，碗被水流推走 5 cm，
它的内腔也跟着走；拿布局位姿去量会得出完全不同的结论（12-12 LIQ-2 L0：布局位姿 0.93 在碗里，实时位姿 0.62，
判定器给的就是 0.62）。`fluid_follow` 读 `targets.json` 的末态位姿（经 `_base_to_world` 转回世界系）优先，
取不到才退回布局位姿。

**"容器被推走"先问是谁推的。** 12-12 LIQ-2 L0 的证据长得就像水流推碗：碗末态离布局 6 cm，31 % 的水落在
它原来的位置。doctor 照着这个方向连试 6 个旋钮候选（lip_back / late_drop / tilt / slow 的各种组合），全是 0/2。
真因在 `states.jsonl` 里：`contacts ["Cup","Target"]` 从 t=27.8 s 就出现，接触力最高 98 N，而那时水一滴没出杯——
是预倒站位把杯子停在碗沿上，机械臂推的。**末态证据分不出"谁推的"，要么看接触/时间序列，要么回头量规划的站位。**
doctor 现在自己量这个站位（`_pour_standoff`：`pre_back + lip 半径 − 源半径 − 接收半径`），负数就判
`fluid_standoff_short` 并停手，不再浪费回合试旋钮。

`fluid_follow` 还有一道自检：t=0 时所有水都在源容器里，如果布局文件里的源位置离水 > 5 cm，说明布局文件
和这次运行的构建对不上（样式迁移会重写布局），此时不给比例，只报 `pose_mismatch_m`——别拿它下结论，重建重跑。

## 5. 机器时间

液体回合比干任务慢（粒子 + 长时间保持）：一个 pour 回合 8–50 分钟。**不要因为是流体就提高每张卡的 slot 数**
（见记忆 `slots-per-gpu`），铺到多台机器上。验收链固定是 s5 → 锚点单布局 → 样式迁移 → 三布局，
`--keep-passed` 让已过的布局不重跑；改了 `bmkgen/fluid.py` 会动 s6 的输入哈希，三个布局都会重跑，这是对的。
