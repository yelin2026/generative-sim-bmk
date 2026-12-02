# generative-sim-bmk 多机器人支持：G2 默认，G1 可选，自带机器人可接

2026-11-30 · 草案 v2，未动代码

## 0. 目标

1. **默认不变**：项目文件不写机器人，或写 `robot: {preset: g2}`，就是现在的智元 G2 移动版。流程、结果、缓存都和现在一样。
2. **G1 准备好，可选**：写 `robot: {preset: g1}` 就出宇树 G1（29 自由度 + Dex1 两指手，会走路）的 BMK：
   - 参考解在 G1 上跑通；
   - 判定卡自检通过；
   - 评测包能被 evaluate_sim_bmk 的 G1 运行器装上、跑起来。
3. **用户自带机器人**：上传 URDF / USD 和机器人信息（可以只给一部分）。流水线按“能做到哪一步就做到哪一步”处理：
   - 只给模型：出到任务和 layout 为止；
   - 再给出能跑它的仿真后端：走完全程。

## 1. 已有的东西

| | 位置 | 说明 |
|---|---|---|
| G2 全流程 | create_bmk 现状 | s3 档案 → s6 写 genie_sim 任务 → s7–s9 在 genie_sim 里跑参考解和判定自检 |
| **G1 运控包** | 工作站 `~/g1_loco_share/g1_loco_20261130/`，即 GitHub `yelin2026/unitree_g1_loco`（22410d2）。evaluate_sim_bmk 的子模块 `unitree_g1_loco` 钉的是 37f6b16，比它新一个提交，只改了文档 | 见下方说明 |
| G1 运行器 | evaluate_sim_bmk `tools/g1/run_episode.py`，转接层 `bmk/adapters/isaac_g1.py` | Isaac 里跑一个回合，挂同一个判定钩子；动作协议：`q` 关节行、`gripper`、`base_goal`、`nav_goal`、`ee` 手掌位姿 |
| G1 接口规范 | `configs/g1_interface.yaml`、`docs/g1_interface.md` | 观测和动作字段、相机、频率 |
| 通用机器人入口 | `s3_robot._generic_profile` | 按关节名推断手臂链，推断不出时问大模型，再进审核；但 s5 之后的阶段仍然只认 G2 |

**G1 运控包里有**：
- **全身控制**：GEAR-SONIC 管走路和平衡（`sonic.py`）；手臂直驱，手掌误差 1–4 cm；
- **手臂和移动**：手臂逆解（`arm_ik.py`）；闭环走到位姿（`base_goal.py`，到位容差 6 cm / 6°）；导航避障（`nav.py`、`nav_map.py`）；端物稳定（`carry_level.py`）；下蹲、跪、弯腰；
- **资源**：机器人 USD（`assets/g1-29dof_wholebody_dex1/`）、policy1 权重、物理设置（`bmk/sim_settings.py`）、`configs/g1_interface.yaml`。SONIC 模型用 `tools/fetch_sonic_models.sh` 另外下载；
- **测试台**：`sonic_bench.py`、`loco_cap_bench.py`。

所以 **G1 的运动控制不用写**。create_bmk 要补的是：
- 用 G1 的身体算可达、站位、抓取；
- 生成 G1 运行器吃的任务文件；
- 写一个讲 G1 动作协议的参考解服务。

**运控包从哪来**：和 genie_sim 一样，经 evaluate_sim_bmk 的嵌套子模块拿（`evaluate_sim_bmk/unitree_g1_loco/`）。这样建 BMK 和评测用同一份运控代码。站点配置加一个 `paths.g1_loco`，默认指向这个嵌套子模块，也可以改指 `~/g1_loco_share/...`。

## 2. 总体设计：机器人后端 + 机器人包

### 2.1 项目文件怎么写

```yaml
robot: {preset: g2}          # 默认；不写 robot 也是它
robot: {preset: g1}          # 宇树 G1 + Dex1，行走（SONIC）
robot: {preset: g1, base: fixed}   # G1 固定底盘（骨盆固定在站位，只做桌面操作）
robot:                       # 自带机器人
  id: my_arm
  urdf: /path/to/robot.urdf
  usd:  /path/to/robot.usd
  provided: robot_info.yaml  # 可选：给多少用多少（见 2.3）
```

预设就是一组默认字段，用户写的字段覆盖预设。现有项目文件写的是完整的 G2 字段（`urdf` 指向 G2_crsB_90D），按 URDF 识别成 G2，照旧工作。

### 2.2 后端接口 `bmkgen/robots/`

```
robots/base.py      RobotBackend 接口 + 能力等级
robots/g2.py        现有 G2 代码原样搬入（genie_sim 后端）
robots/g1.py        G1（Isaac 运行器后端，调用运控包）
robots/generic.py   自带机器人：s3 通用档案 + 用户给的后端（见 2.3）
```

| 接口 | 用在 | G2 | G1 |
|---|---|---|---|
| `profile()` 手臂链、夹爪、初始姿态、相机、IK 约束 | s3 | `_g2_profile` | 腰 3 + 每臂 7；手掌 `*_hand_base_link`；Dex1；初始姿态 TUCKED / READY；相机取自 `g1_interface.yaml` |
| `footprint()` / `nav_radius()` / 过道下限 | s2 / s5 | 0.64×0.75 m / 0.37 m / 0.81 m | 半径约 0.25 m / 运控包 nav 的 0.36 m / 0.8 m |
| `grasp_geometry()` | s1 / s1b / 参考解 | `rules.G2_*` | Dex1：张口 0.12 m，两指联动，60 N 上限 |
| `stance_tolerance()` | s5 | 约 1 cm | ±10 cm / ±10°（单发 `base_goal`），补步后 1–6 cm |
| `build_task()` | s6 | genie_sim 任务 + 登记段 | 任务 USD（3.4） |
| `run_episodes()` | s7–s9 | genie_sim + `oracle_server.py` | `run_episode.py` + `oracle_server_g1.py`（3.5） |
| `manifest_name` / `export_layout` | s6 / export | `manifest_g2m.json` / 带 genie_sim 部分 | `manifest_g1.json` / 只有仓库和资产部分 |
| `sim_version_paths` | 缓存 | genie_sim + G2 机器人目录 | 运行器、转接层、运控包提交、G1 USD、SONIC 模型 |

**能力等级**：后端声明自己能做到哪一步，流水线按等级停：

| 等级 | 需要什么 | 能做到 | 例子 |
|---|---|---|---|
| L1 运动学 | URDF（+ USD） | s0–s5：任务、判定卡、layout、可达图；s6 以后跳过，并在审核队列和报告里写明“没有仿真后端” | 只上传了模型的机器人 |
| L2 可仿真 | L1 + 一个能跑回合、挂判定钩子的后端 | s6–s9 全部，再加导出评测包 | G2（genie_sim）、G1（Isaac 运行器） |

### 2.3 自带机器人要给什么

在 `provided:` 里写，字段沿用 RobotCard。没给的字段，流水线自动推断或送审核，和现在资产的 `provided` 一样：

| 字段 | 没给时 |
|---|---|
| 手臂链（末端连杆、腰关节）、初始姿态 | 按关节名推断 → 问大模型 → 审核（现有） |
| 夹爪：关节、开合方向、最大张口、指令 | 按名字找手指关节 → 审核 |
| 底盘：`fixed / wheeled / legged`、占地尺寸、站位误差 | 默认 fixed；占地尺寸取底盘连杆包围盒 |
| 相机、控制频率 | 留空，只影响评测时给策略的观测 |
| **仿真后端**（L2 才要） | 不给就停在 L1 |

仿真后端有两种给法：

1. **genie_sim 支持的机器人**（智元其他型号等）：给 genie_sim 的 `platform` 和 `robot_cfg`，复用 G2 后端的任务生成和运行流程，只换机器人参数。
2. **自己的运行器**：给一条命令模板，例如 `python3 run.py --scene {scene} --policy {host}:{port} --max-s {t_max}`，并且满足两条：
   - 运行器挂 evaluate_sim_bmk 的判定钩子：照 `isaac_g1.py` 实现那几个 `api_core` 方法；
   - 动作协议是 G1 运行器协议的子集：`q` 关节行、`gripper`，可选 `base_goal`。

   参考解服务按协议发动作，所以不用再为每台机器人写一个参考解服务。G1 后端就是第 2 种的第一个实例，做 G1 的同时把这个接口定下来。

文档里要给一份“接入新机器人”的检查单，加一个最小样例（固定底盘单臂）。

## 3. G1 后端的具体改动

### 3.1 s3 档案

- **运动学链**：从 USD 关节帧建链，做法同运控包 `arm_ik.py` / `kosmo/g1_kin.py`，FK 对 PhysX 误差 2–10 mm；或者用 Agent2FootAct 的 `make_g1_urdf.py` 先生成 URDF，再走现有的 `kin.py`。
- **IK 约束**：手肘离躯干；腰 yaw 限小（SONIC 要求躯干正着才走得稳、转得动）。
- **可达图**：按站立骨盆高度 0.793 m 算。G1 没有升降身体，所以 s4 的 `USABLE_Z` 改成从可达图取，不再写死。弯腰、下蹲（运控包已支持，手掌最低 0.50 / 0.40 m）作为第二档高度，放到后面做。

### 3.2 s1 / s1b 抓取

- **s1**：夹爪最大张口按机器人卡取，Dex1 是 0.12 m。
- **s1b**：`grasp_hold` 的夹爪装置改成从卡里读手指关节，加上 Dex1。
- **抓握力**：Dex1 的稳定抓握力还没标定（`kosmo_g1.yaml` 里 `grip_nominal_n: 0`），借 s1b 测一次。
- **已知风险**：K03 出现过手指“炸开”，s1b 要把这种情况记成失败形态。

### 3.3 s2 / s4 / s5

- **s2**：可走区域用后端给的避障半径。
- **s4**：按 G1 可达高度和 Dex1 张口筛任务。
- **s5**：站位要经得起行走误差。在 ±10 cm / ±10° 内抽几个扰动站位，都可达才合格；参考解里再看 `goal_err`，超过 3 cm / 4° 就补一次 `base_goal`，最多 3 次，这是 K03 参考解的做法。

### 3.4 s6 任务文件

每个 layout 写一个任务 USD `<out>/g1_tasks/<task>.usda`，写法照 `kosmo/build_tasks.py`：
- 场景作为底层引用；
- `/World/Robot`：G1，起点位姿，初始关节角；
- `/World/Objects/<名>`：物体和物理覆盖层；
- `/World/Task` 的 customData：中英文指令。

其余产物：
- **合同**：prim 用 `/World/Objects/<名>`。
- **清单** `manifest_g1.json`：task、layout、spec、bindings、instruction、robot 起点、arm、`scene_usd`、contract、`platform: g1_dex1`、`base`、`control_hz`、`physics_hz`、t_max_steps；plan 只给参考解用，导出时去掉。

### 3.5 s7–s9 跑回合

**运行器**：

```
python3 tools/g1/run_episode.py --scene <任务 USD> --base floating --policy localhost:<port> --truth --max-s <t_max>
```

- 在 geniesim4 容器里跑，开发机上用 `BMK_GPU` 绑卡；
- `BMK_SPEC`、`BMK_BINDINGS`、`BMK_CONTRACT`、`BMK_OUT` 和 G2 一样传（运行器用 `setdefault`，外面给的值优先）。

**参考解服务 `bmkgen/oracle_server_g1.py`**：讲 G1 协议，真值从 obs 的 `truth` 读。计划步骤的执行方式：

| 步骤 | G1 |
|---|---|
| drive | 远处 `nav_goal`，近处 `base_goal`，然后看 `goal_err` 补步 |
| jt | 预算的腰 + 单臂关节行（`q`），必要时用 `ee` 让运行器做 IK 闭环修正 |
| grip | `gripper` 0…1 |
| descend | 用 truth 按物体实际位置重解 |
| 端物走 | 运控包 `carry_level`（运行器已经接入） |

`primitives.py` 里的抓取候选、接近路线、避碰扫掠留着用；G2 常量改成从后端取。

**运行器缺的功能**（genie_sim 那边由 `sim_launch.py` 提供）：

| 功能 | 用在哪 | 处理办法 |
|---|---|---|
| 一个进程跑多回合 | s7 静置 + s8 多次参考解 | 第一版每回合重启 Isaac |
| 空闲后快进到判定结束 | s9 空策略 | 第一版直接跑满 t_max |
| 物理极值回合 | s8 | 第二版通过环境变量接 `phys_ranges.live_override` |

**空策略**：stand_still 用 `--policy none`；flail 和 declare_done 由 `oracle_server_g1.py` 提供，flail 要限幅。机器人摔倒单独记成 `robot_fell`，不算任务失败。

### 3.6 导出与评测

- **评测包**：G1 项目的包里没有 genie_sim 部分和登记段；`BMK_PACKAGE.json` 加 `robot`。
- **evaluate_sim_bmk 的 `install-bmk`**：没有 genie_sim 部分时跳过对应步骤。
- **evaluate_sim_bmk 的 `bmk.sh run`**：按 manifest 的 platform 分流，G1 走 `tools/g1/a2a/` 的批量脚本。

## 4. evaluate_sim_bmk 要配合的改动

`run_episode.py` 和 G1 批量脚本归“G1 行走策略接入评测运行器”会话维护，改之前要先和它对齐：

1. **`run_episode.py`**：加 `--scene <USD>`（现在场景路径写死成 `<kosmo>/tasks/<task>/<level>.usda`）；`G1Env` 里不能再假设是 kosmo 任务名。
2. **G1 批量脚本**：认通用 manifest 字段（`scene_usd`、`contract`、`spec`），没有 `kosmo_task` 也能跑。
3. **`install-bmk` / `bmk.sh run`**：按 3.6 处理。

create_bmk 随后把 evaluate_sim_bmk 子模块升到带这些改动的提交，嵌套子模块 `unitree_g1_loco` 一起递归拉。

## 5. 顺序与通过标准

| 阶段 | 内容 | 通过标准 |
|---|---|---|
| P0 | 后端接口 + 预设，G2 原样搬入 | 全部测试过；feas3 各阶段缓存键不变；不写 robot 的项目等同 G2 |
| P1 | 通用机器人 L1：自带 URDF 跑到 s5 停下，报告写明原因 | 用一个固定底盘单臂样例（例如 genie_sim 里现成的其他机器人 URDF）跑 s0–s5 通过 |
| P2 | evaluate_sim_bmk：`--scene` + 通用 G1 manifest | 用新路径跑 K03 L0 参考解，结果不变（success 187.52 s） |
| P3 | G1 档案（s3）+ Dex1 抓取测试（s1b） | FK 对 PhysX ≤ 1 cm；feas3 物体的 `grasp_hold` 有结论；抓握力有数 |
| P4a | G1 固定底盘（`base: fixed`）：只验证手臂和抓取 | feas1 / feas3 的 pick_place、put_in_container，在可达 layout 上参考解成功率不低于 G2 同项目的一半 |
| P4b | G1 行走 | 成功率接近 P4a；不摔；同一 layout 3 次结果一致 |
| P5 | G1 的 s7 / s8 / s9、导出、`install-bmk`、`bmk.sh run`，4 卡开发机上并行端到端 | 和这次 G2 验证同一套检查 |
| P6 | 写自带机器人 L2 的接口文档和最小样例；G1 的开门、推车、低处操作 | 另定 |

**最大的不确定在 P4b**：带物行走时的平衡，以及 Dex1 手指的稳定性。连续失败约 3 次就转调试，拆成可单独复现的小测试：只走、只伸手、只合爪、走 + 端。

## 6. 风险

- **G1 可做的任务比 G2 少**：没有升降身体，手臂短。这是机器人能力差异，报告里写明。
- **Dex1 手指模型不稳**：根治要改 mimic 模型，那是运控包的工作。这边先用 `FINGER_V=0`，并记录失败形态。
- **G1 的 s8 慢**：每回合重启 Isaac，物理 200 Hz，预计是 G2 的 2–3 倍，靠多卡并行。
- **共用文件会变**：物理设置、`physics_overrides.usda` 和运控包版本，别的会话会改。`sim_version` 要登记它们，一变就重跑 s5–s9。
- **自带机器人的上限取决于用户给了多少**：没有仿真后端就只能停在 L1，这一点要在文档里写清楚，不能静默降级。

## 7. 需要拍板的事

1. **G1 起步范围**：只做 pick_place / put_in_container（推荐），还是一开始就带上开门和推车？
2. **评测侧改动谁来做**：本会话在 evaluate_sim_bmk 开分支做好再请对方确认（推荐），还是交给“G1 行走策略接入评测运行器”会话来做？
3. **自带机器人这一期做到哪**：L1 加接口定义（推荐，L2 有 G1 作为第一个实例），还是 L2 也要有一个非 G1 的样例跑通？
