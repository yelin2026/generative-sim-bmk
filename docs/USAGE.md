# bmkgen 使用说明

从仿真资产自动生成并验证机器人操作评测集（BMK）。第一版目标机器人：智元 G2 移动版（crsB 90d），仿真：genie_sim（Isaac Sim 6.2），判定和运行器：maxinsights_sim_self 的 bmk 规格与 hook。

## 1. 运行

```bash
cd /home/yelin/codes/create_bmk
.venv/bin/python -m bmkgen.cli run projects/kosmo_teahouse.yaml            # 全流程；已缓存 / 已提供的阶段自动跳过
.venv/bin/python -m bmkgen.cli run projects/kosmo_teahouse.yaml --until s5_layout   # 只跑到 layout（不需要 GPU）
.venv/bin/python -m bmkgen.cli run projects/kosmo_teahouse.yaml --yes      # 仿真阶段不停下来等确认
.venv/bin/python -m bmkgen.cli status projects/kosmo_teahouse.yaml         # 各阶段状态 + 待审核数
.venv/bin/python -m bmkgen.cli review projects/kosmo_teahouse.yaml         # 待审核清单
.venv/bin/python -m bmkgen.cli regress projects/kosmo_teahouse.yaml        # 只重跑改动影响的阶段，并和基线比较
.venv/bin/python -m bmkgen.cli tmax projects/kosmo_teahouse.yaml           # 把 s9 标定的 t_max 写进判定卡 / manifest / genie StepOut（s9 跑完会自动做）
```

- 流水线在工作站本机跑（`.venv`）；需要仿真的阶段（s7 物理检查、s8 参考解、s9 判定自检）自动切到 Isaac：工作站的 geniesim4 容器（`isaac.cmd: tools/run_in_isaac.sh`），或 P110（`BMKGEN_ISAAC_CMD=tools/p110_run.sh`）。
- 仿真阶段开跑前会写出 `<out>/run_manifest.json`（任务数、layout 数、回合数、预计 GPU 小时），第一次需要 `--yes` 确认；清单不变时不再询问。
- 每个阶段对输入（上游产物、本阶段代码、`rules.py`、项目配置、大模型开关）算哈希，改一处只重跑受影响的阶段。

### 1.1 无人值守验收与 P110 批量

```bash
.venv/bin/python -m bmkgen.cli accept projects/kosmo_teahouse.yaml --detach            # 一条命令：s0–s6 → P110 批量 s7/s8/s9 → s10/s11 → 汇总
.venv/bin/python -m bmkgen.cli accept projects/kosmo_teahouse.yaml --resume --detach   # 工作站重启 / 进程被杀后接着跑（已完成的步骤跳过，批量按 --batch-dir 续上）
.venv/bin/python tools/p110_batch.py status <out>/p110_accept.yaml                      # 批量进度；stop 同参数 = 按 PID 停掉驱动和我们的 worker
.venv/bin/python -m bmkgen.cli state check|rebuild|adopt projects/kosmo_teahouse.yaml   # state.json 坏了 → rebuild；缓存键方案变了 → adopt
```

- `accept` 选项：`--slots N`（每卡槽位，默认 5：11-28 在 mm-dev4 同一 CPU 负载下每卡 3 / 4 / 5 槽实测 28 / 33 / 44 个参考解单元每卡时，单回合中位 319 / 364 / 339 s）、`--host p110|mm-dev4|p110,mm-dev4`（两台机器一个队列，`--host-gpus 'mm-dev4=0 1'`、`--host-slots mm-dev4=4` 按机器指定 GPU / 槽位）、`--mode worker|container`、`--no-probe-first`、`--probe-max N`、`--probe-continue success|infra`、`--gpus`、`--slot-ids`。日志和汇总在 `<out>/accept/<ts>/{run.log,status.json,summary.txt,summary.json}`。项目文件可加 `accept: {oracle: {...}}` 覆盖验收批量的 oracle 设置（默认 runs 1、三种空策略）。启动时自动恢复：state.json 解析失败就按产物重建；缓存键方案变化时只对上游阶段做一次 adopt（state.json 记 `_hash_scheme`）。重启后续跑只提供命令，不装 cron / systemd。
- 批量（`tools/p110_batch.py`，也可 `bmkgen.cli batch ...`）默认 **常驻 worker**：每个（GPU，槽位）一个长期容器，批量开始时同步一次代码和产物目录（`p110_run.sh --sync`），容器启动跳过 geniesim 入口脚本每次的 pip 重装（`tools/sim_entry.sh`），单元 = worker 队列里的一个任务文件（`tools/sim_worker.sh`），结束后只取回该 layout 的结果。`--mode container` 是原来的每单元一个容器。端口 / ROS 域 / 槽位锁和原来一样按（GPU，槽位）分配；`--slot-ids "3 4"` 可以和占着 0–2 槽的另一个批量并排跑。
- **代码快照只取已提交的代码**（11-28）：批量开始时从仓库的 git HEAD 导出（`git archive`），工作区里未提交的改动（包括别的窗口的）不会进批量；需要带上的未提交改动放进一个补丁目录（`--patch-dir <目录>` 或环境变量 `BMKGEN_SNAPSHOT_PATCHES`，按文件名顺序 `git apply` 其中的 `*.patch`，打不上就报错）。提交号、工作区是否有未提交改动、补丁名和 sha256 记在 `<batch>/code/SNAPSHOT.json` 和 batch 的 `summary.json`（`code_snapshot`）。
- **两台机器一个队列**（`--host p110,mm-dev4`）：每台机器各同步一次代码 / 产物 / genie 文件，各起自己的 worker（启动顺序在两台之间交替），单元结果从跑它的机器取回；某个单元存下的参考解轨迹（`<layout>_traj.json`）马上推到另一台。devbox 上 genie_sim 源码树和 maxinsights 镜像是多个窗口共用的：同步用 `rsync -u`，不删除、不覆盖那边更新的文件（P110 照旧精确镜像）。选择性同步现在也带上同步的 USD 引用到的 out 目录文件（s1b `physics.usda` → `s1_annotate/<id>/asset.usda`；以前新机器上物体没有几何体，开局掉穿桌面）。
- **sim 步骤失败时 accept 不再冻结**：sim（批量）非零退出 → 不跑 s10/s11，`summary.txt` / `summary.json` 写明失败原因和批量日志，不用磁盘上旧批量的 s8 结果出汇总。
- **先探后跑**（`--probe-first`，默认开）：每个任务先跑一个 layout（s5 的排序 / 分数，没有就按 L0、L1…），参考解成功才排其余 layout；参考解真失败（回合跑完没成功）累计 `--probe-max` 个（默认 3）且无成功 → 其余 layout 跳过；s7 没过或基础设施故障（无结果、规划超时、单元崩溃）不算失败，换下一个 layout 探（`--probe-continue infra` 则直接放行）。s9 只给 ≥1 个成功的任务跑。跳过的单元和原因写在 batch 的 `summary.json`。

## 2. 项目文件（projects/*.yaml）

| 字段 | 含义 |
|---|---|
| `out` | 产物目录（放在资产挂载目录下，工作站和容器都能访问） |
| `path_map` | 本机路径 ↔ 容器路径的前缀对 |
| `scene` | `usd`、`collision_usd`、`genie_scene_dir`；有 `scene_meta` 时跳过 s2 |
| `assets` | `[{id, path, meta?}]`，path 可以是 USD 或 obj/glb/stl/ply |
| `robot` | `id, platform, robot_cfg, urdf, usd, mobile`；有 `card` 时跳过 s3 |
| `tasks` | `templates`、`max_tasks`（建议多生成，s5 会丢掉找不到合格 layout 的任务）、`require_mobile_share`、`exclude`、`card_id_start` |
| `llm` | `backend: gemini`（Vertex，工作站的 ADC 凭据）/ `claude_code` / `api` / `off`；`model`、`fallback_models`；调用限制（`bmkgen/llm.py`）：`max_concurrent`（同时最多几次调用，默认 12）、`call_timeout_s`（单次调用按墙钟计时的上限，默认 60）、`attempts`（主模型尝试几次，默认 2，之后备用模型各一次）、`hedge_s`（每隔这么久没回答就再发一个同样提示词、不同种子的请求，先回答的算，默认 15）、`thinking`（按缓存标签前缀设 Gemini 思考量，默认 `s1_material_: low`）；缓存命中不占名额，立即返回 |
| `oracle` | `runs`（每个 layout 的参考解次数）、`pick`（只跑部分 layout）、`gpu_free_mb`、`port_base`；仿真提速开关（默认全开，见 `bmkgen/sim_launch.py`）：`no_render`（不建相机渲染、不出图）、`early_stop`（策略不再动且场景静止后，判定器在末帧上快进到它自己的结束）、`abort_on_drop`（参考解抓的物体脱手后停止规划）、`overlap_plan`（逆解规划和 Isaac 启动并行）、`persistent`（同一 layout 的 `runs` 次在一个 Isaac 进程里连跑）、`reuse_trajectories`（默认 true，`bmkgen/traj_reuse.py`：参考解成功的回合把抓取候选 / IK 分支关节 / 搬运方式按物体坐标系存成 `artifacts/s8_oracle/<任务>/<layout>_traj.json`；同任务的其他 layout、s10 变体先用它在新位姿上重求 IK 并走规划器原有的检查，不行再正常规划；`summary.reuse` 记录是否复用和规划用时；11-28 离线实测：s10 变体 208 个里 125 个整段复用，规划时间合计 17638 → 10195 s，复用的那些中位 40 → 5 s，可规划数不变（204/204）；不同 layout 之间站位差别大，复用率低（148 个里 11–16 个），真机回合 16 个 layout 0 个复用，和重新规划一样；`reuse_self: false` 不用本 layout 自己的记录；`variants: true` 让 s8 也跑 `manifest_variants.json` 的评测变体）、`physics_extremes`（默认 true：每个任务的第一个 layout 额外跑两回合参考解，物体质量和摩擦取 s1b 范围的下限 / 上限）、`offline_nulls`（s9 的站着不动 / 开局宣布结束用 s7 静置回合的录制状态离线判定） |
| `layout` | s5 开关（默认值见 `bmkgen/stages/s5_layout.py` 的 `PLAN_DEFAULTS`）：`workers`（本机采样进程数，0 = CPU 数 - 2）、`host`（`local` 或 ssh 主机，如 `mm-dev4`：整个采样在那台机器上跑，结果写回本机 out 目录，见 `bmkgen/s5_remote.py`）、`verify_host`（genie 逆解复核在哪跑，默认同 `host`；`local` = 本机 geniesim4 容器）、`verify_procs`、`plan_timeout_s`（genie 复核每个计划的超时，默认 `reach_check.PLAN_TIMEOUT_S` = 300 s，也可用环境变量 `BMKGEN_PLAN_TIMEOUT_S`；超时算不可规划、重采样；每个计划的用时记在 layout 的 `checks.verify.detail.sec`；11-28 实测 80 个任务：300 s 时复核 331 + 39 s、180 s 时 210 + 141 s（多一轮重采样），300 s 下能过的 4 个 layout（185–277 s）在 180 s 下被换掉，任务数不变，所以默认仍是 300）、`scene_cache`（场景点云缓存目录，按场景各层文件内容哈希，默认 `~/.cache/bmkgen/scene_cloud`）、`remote: {<主机>: {workers, verify_procs, python, root, path_map}}`、`irm_midline_w`（IRM 中线惩罚，默认关） |
| `physics` | `llm_votes`（s1 材质问题问几次，默认 3）、`llm_numeric`（默认 false：不再让大模型直接给质量 / 摩擦数值）、`ranges`（默认 true：s1b 在参数上下限复测）、`hz`（覆盖仿真物理频率，默认取 genie 任务的 physics_step）、`host`（默认 local；设成 mm-dev4 时 s1b 的 Isaac 测试在那台机器上以宿主模式运行，见 `bmkgen/s1b_remote.py`；镜像不一致、启动失败、结果不全或全部测试失败时整批退回本机。2026-11-28 实测 mm-dev4 负载 120–250 时 Kit 频繁启动崩溃，每次都退回本机，暂不建议开启）、`sim`、`max_rounds`、`gripper_force` |
| `variants` | `per_layout`、`build_eval`、`oracle_eval`、`physics_ranges`（默认 true：每个变体在 s1b 范围内随机取质量 / 摩擦 / 弹性，写进 genie 任务） |
| `repair` | `enabled`、`max_rounds` |
| `external` | `bmk_repo`、`bmk_mirror`、`genie_sim` |

## 3. 阶段与兜底

每一步都是“资产已提供 → 跳过；否则代码计算；代码算不准 → 大模型提议；仍不可靠 → 进审核队列”。

| 阶段 | 产物 |
|---|---|
| s0 接入 | `artifacts/s0_ingest/<id>/asset.usda`（Z 朝上、米制、刚体根、碰撞体） |
| s3 机器人 | `artifacts/s3_robot/robot_card.json`、可达图、官方规格表（大模型联网 + 审核） |
| s1 标注 | `artifacts/s1_annotate/<id>.json`：类别、质量、摩擦、抓取、稳定姿态、容器内腔、铰链；`phys` = 物理估计（见第 4 节） |
| s1b 物理 | `artifacts/s1b_physics/<id>.json`（物理卡：每个参数的值、来源、`range` 上下限、`solver` 求解器设置、各项测试和上下限复测结果、`physics_hz` / `base_mode`）、`<id>/physics.usda`（覆盖层，genie 任务场景引用它） |
| s2 场景 | `artifacts/s2_scene/scene_meta.json`：台面 / 货架层板、可放置区、可行走区、家具 |
| s4 任务 | `artifacts/s4_tasks/tasks.json` + 判定卡 `cards/*.yaml`（bmk 规格，id K10 起）；候选先过 IRM 预筛（源台面能抓、目标台面能放、单站任务有同时够得到的站位，否则丢弃，`tasks.irm_prefilter`；每模板丢弃数在阶段结果 `irm_dropped`） |
| s5 layout | `artifacts/s5_layout/<task>/L*.json` + `kept_tasks.json`（并行：所有任务的抽样按种子投机并行、按种子顺序合并，结果和进程数无关；`layout.host: mm-dev4` 时采样和 genie 复核都在 devbox 上跑，11-28 实测 80 个任务 3205 s → 497 s）；可达、路径、间距、开局判定、扰动 5 项检查）；默认再在 geniesim4 容器里用 genie 逆解（带场景间隙，和 s8 一样）复核留下的 layout，不通过的重采样（`layout.verify_expand`）。pick_place / fetch_from_shelf 先摆物体再用 IRM（`bmkgen/irm.py`，缓存在 `<out>/irm_cache`）选站位（前 3 名随机取一个），reach / robust 用 IRM 查表；每任务最多 30 次抽样，前 10 次一个都没接受就放弃（`layout.irm`） |
| s6 生成 | genie_sim 任务文件（`bmkgen_<项目>_*`）、`manifest_g2m.json`、`contract.yaml`、参考解规划 |
| s7 物理 | 静置回合：漂移、倾斜、开局接触 |
| s8 参考解 | 通用动作原语 + genie 逆解，回合结果 `*_summary.json` |
| s9 判定自检 | 参考解必须判成功；站着不动 / 乱挥 / 开局宣布结束必须判对失败标签；t_max = 参考解最长用时（控制步数 / 30 Hz）× `T_MAX_FACTOR`，取整到 10 s，校验后写回判定卡（`artifacts/s9_judge/t_max.json`），没有成功的参考解时保留 s4 的估计 |
| s10 变体 | 每个 layout 的随机扰动，L4 留作评测集，评测集生成 genie 任务 |
| s11 冻结 | `manifest.json`（sha256）、`report.html`、真机摆放卡 |

失败修复循环（`bmkgen/repair.py`）：物理检查或逆解不通过的 layout 被拒并由 s5 重新采样；参考解回合失败时，大模型根据证据提出有边界的参数修改（代码限幅），s8 重跑；判定自检不一致只进人工审核，不自动改。最多 3 轮，记录在 `artifacts/repair/history.json`。修复轮是局部的：s5 输入不变时只重采样被拒的 layout（同名替换，其余保留），s6/s7/s8 可按 layout 的复用键（阶段代码 + 规则值 + 非逐 layout 的上游产物 + layout/计划内容）跳过没变的 layout，尚未在真实修复轮验证，默认关闭，`BMKGEN_REUSE=1` 打开。

## 4. 物理参数：范围与求解器（2026-11-28）

依据：直接让大模型给质量 / 摩擦数值不可靠；按参数分布随机化（BayesSim、DROPO）比单一取值好；先验按不确定度加权（Phys2Real）。

1. **大模型只判断材质（s1）**：同一个问题问 `physics.llm_votes` 次（并行，和类别问题同时发出），只回答材质类别（`rules.PHYS_MATERIALS`：塑料、玻璃、钢、铝、金属、纸、木、橡胶、陶瓷、水果）、结构（实心 / 装液体 / 空壳 / 框架 / 电器）和装液比例。质量 = 网格体积（水密网格体积，否则凸包）× 材质密度；空壳和装液体按凸包面积 × 壁厚算壳重；框架和电器用体积占比（`rules.PHYS_VOLUME_FRACTION`）。多数答案给标称值，各次答案和材质密度范围给上下限；一致率和相对范围写进 `AssetMeta.phys`，一致率低于 0.6 或范围超过标称值时进审核。资产自带的数值照旧优先；估计仍然算，用来给自带值定相对范围。对比命令：`python -m bmkgen.cli phys-compare <项目> [--ref <另一个输出目录>]` → `artifacts/s1_annotate/phys_compare.md`。
2. **参数给范围（s1b、s8、s10）**：物理卡里每个参数有 `range: [下限, 上限]`。s1b 先按标称值测试并调参，再把 `rules.PHYS_RANGE_TESTS`（静置、夹持、搬运、放置、推车）在下限组合和上限组合各跑一次；不通过就把那一侧向标称值收一半，最多 2 次，仍不通过就把那一侧定在标称值并进审核。s8 只在每个任务的第一个 layout 上多跑两回合参考解（质量、摩擦取下限 / 上限；同一个 Isaac 进程里接着跑；genie 换回合不重新加载场景，所以由 `bmkgen/sim_launch.py` 的 `BMKGEN_PHYS_EPISODES` 在每回合开始时在线改属性值（不加新的 API，下一回合恢复），日志 `phys episode k` 里有 PhysX 读回的质量）；失败进审核，s10 抽样时把那一侧截到标称值。s10 每个变体在范围内抽样（质量按对数均匀，摩擦均匀，动 / 静摩擦比不变），写进 `Layout.params.physics` 和评测变体的 genie 场景。
3. **求解器设置（s1b、s7）**：按物体类别（小刚体、大刚体、带轮容器、铰接体、机器人）取 `rules.SOLVER_BY_CLASS`（位置 / 速度迭代次数、连续碰撞检测、最大穿透恢复速度、接触偏移和静止偏移；数值和 maxinsights 的 `kosmo/physics/physics_overrides.usda` 一致），写进物理卡和 `physics.usda`，genie 任务场景通过引用拿到。机器人一项只记录（G2 的 USD 是 32 / 1，create_bmk 不改机器人 USD）。s1b 的测试改用项目实际的物理频率（genie 任务的 `physics_step`，G2 移动版是 60 Hz，原来固定 120 Hz）并记录底座模式；铰接体加“预热静置”测试（自由放在桌上，0.5 s 预热 + 1.5 s 静置，把手关节转动不超过 1°）。s7 报告记录 genie 任务的频率、底座模式和实测频率，和项目不一致时判失败。回归测试：`BMKGEN_ISAAC_CMD=tools/devbox_isaac.sh pytest bmkgen/tests/test_phys_ranges.py -k warmup`（K01 L0 场景里台面上的微波炉，200 Hz，机器人移除）：铰接体设置下门不动；PhysX 默认 1 次速度迭代时门会动（0.43°），但单独场景复现不出 genie 回合里的 32.7°，所以测试只断言前者小于后者。单独运行：`tools/devbox_isaac.sh -m bmkgen.physics_tests --warmup <场景> --obj /World/Objects/Microwave --hz 200 --vel-iters 1`。

## 5. 扩展

- **新模板**：在 `bmkgen/templates.py` 加一条（绑定、技能序列、指令模式、判定卡类型）；`stages/s4_tasks.py` 的 `build_card` 加对应判定卡；需要新动作时在 `primitives.py` 加原语。
- **新场景**：项目文件指向新的场景 USD 和碰撞层；资产团队若交付 `scene_meta.json`，s2 直接跳过。
- **新机器人**：项目文件给 URDF/USD；s3 先按关节名推断手臂链，推断不出时问大模型，再不行进审核；参考解执行器需要按机器人的动作接口适配（`oracle_server.py`）。
- **经验规则**：所有阈值在 `bmkgen/rules.py`，每条注明来自哪次事故；改阈值后 `regress` 会重跑受影响的阶段。

## 6. 已知限制（v0.1）

- 机器人只支持 G2 移动版；铰接物体只支持柜子和微波炉。
- 购物车没有轮子关节，滚动用低摩擦近似。
- 可达图只算运动学，没有完整自碰撞和平衡检查。
- 货架取货任务在茶水间场景里找不到站位，需要在商超场景验证。
