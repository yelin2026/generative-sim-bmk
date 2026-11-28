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

- `accept` 选项：`--slots N`（每卡槽位，默认 3）、`--host p110|mm-dev4`、`--mode worker|container`、`--no-probe-first`、`--probe-max N`、`--probe-continue success|infra`、`--gpus`、`--slot-ids`。日志和汇总在 `<out>/accept/<ts>/{run.log,status.json,summary.txt,summary.json}`。项目文件可加 `accept: {oracle: {...}}` 覆盖验收批量的 oracle 设置（默认 runs 1、三种空策略）。启动时自动恢复：state.json 解析失败就按产物重建；缓存键方案变化时只对上游阶段做一次 adopt（state.json 记 `_hash_scheme`）。重启后续跑只提供命令，不装 cron / systemd。
- 批量（`tools/p110_batch.py`，也可 `bmkgen.cli batch ...`）默认 **常驻 worker**：每个（GPU，槽位）一个长期容器，批量开始时同步一次代码和产物目录（`p110_run.sh --sync`），容器启动跳过 geniesim 入口脚本每次的 pip 重装（`tools/sim_entry.sh`），单元 = worker 队列里的一个任务文件（`tools/sim_worker.sh`），结束后只取回该 layout 的结果。`--mode container` 是原来的每单元一个容器。端口 / ROS 域 / 槽位锁和原来一样按（GPU，槽位）分配；`--slot-ids "3 4"` 可以和占着 0–2 槽的另一个批量并排跑。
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
| `llm` | `backend: gemini`（Vertex，工作站的 ADC 凭据）/ `claude_code` / `api` / `off`；`model`、`fallback_models` |
| `oracle` | `runs`（每个 layout 的参考解次数）、`pick`（只跑部分 layout）、`gpu_free_mb`、`port_base`；仿真提速开关（默认全开，见 `bmkgen/sim_launch.py`）：`no_render`（不建相机渲染、不出图）、`early_stop`（策略不再动且场景静止后，判定器在末帧上快进到它自己的结束）、`abort_on_drop`（参考解抓的物体脱手后停止规划）、`overlap_plan`（逆解规划和 Isaac 启动并行）、`persistent`（同一 layout 的 `runs` 次在一个 Isaac 进程里连跑）、`offline_nulls`（s9 的站着不动 / 开局宣布结束用 s7 静置回合的录制状态离线判定） |
| `layout` | s5 开关（默认值见 `bmkgen/stages/s5_layout.py` 的 `PLAN_DEFAULTS`）：`workers`（本机采样进程数，0 = CPU 数 - 2）、`host`（`local` 或 ssh 主机，如 `mm-dev4`：整个采样在那台机器上跑，结果写回本机 out 目录，见 `bmkgen/s5_remote.py`）、`verify_host`（genie 逆解复核在哪跑，默认同 `host`；`local` = 本机 geniesim4 容器）、`verify_procs`、`scene_cache`（场景点云缓存目录，按场景各层文件内容哈希，默认 `~/.cache/bmkgen/scene_cloud`）、`remote: {<主机>: {workers, verify_procs, python, root, path_map}}`、`irm_midline_w`（IRM 中线惩罚，默认关） |
| `variants` | `per_layout`、`build_eval`、`oracle_eval` |
| `repair` | `enabled`、`max_rounds` |
| `external` | `bmk_repo`、`bmk_mirror`、`genie_sim` |

## 3. 阶段与兜底

每一步都是“资产已提供 → 跳过；否则代码计算；代码算不准 → 大模型提议；仍不可靠 → 进审核队列”。

| 阶段 | 产物 |
|---|---|
| s0 接入 | `artifacts/s0_ingest/<id>/asset.usda`（Z 朝上、米制、刚体根、碰撞体） |
| s3 机器人 | `artifacts/s3_robot/robot_card.json`、可达图、官方规格表（大模型联网 + 审核） |
| s1 标注 | `artifacts/s1_annotate/<id>.json`：类别、质量、摩擦、抓取、稳定姿态、容器内腔、铰链 |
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

## 4. 扩展

- **新模板**：在 `bmkgen/templates.py` 加一条（绑定、技能序列、指令模式、判定卡类型）；`stages/s4_tasks.py` 的 `build_card` 加对应判定卡；需要新动作时在 `primitives.py` 加原语。
- **新场景**：项目文件指向新的场景 USD 和碰撞层；资产团队若交付 `scene_meta.json`，s2 直接跳过。
- **新机器人**：项目文件给 URDF/USD；s3 先按关节名推断手臂链，推断不出时问大模型，再不行进审核；参考解执行器需要按机器人的动作接口适配（`oracle_server.py`）。
- **经验规则**：所有阈值在 `bmkgen/rules.py`，每条注明来自哪次事故；改阈值后 `regress` 会重跑受影响的阶段。

## 5. 已知限制（v0.1）

- 机器人只支持 G2 移动版；铰接物体只支持柜子和微波炉。
- 购物车没有轮子关节，滚动用低摩擦近似。
- 可达图只算运动学，没有完整自碰撞和平衡检查。
- 货架取货任务在茶水间场景里找不到站位，需要在商超场景验证。
