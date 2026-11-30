# bmkgen 概览：功能、方法、环境、使用步骤

（使用说明报告的素材；细节以 `docs/USAGE.md` 为准。）

## 1. 功能

给定一个仿真场景、若干物体资产和机器人（第一版：智元 G2 移动版 crsB 90d），自动生成一套可复现、经过验证的机器人操作评测集（BMK）：

- **任务**：按模板（pick_place、put_in_container、open_articulated、open_then_pick、push_then_load、fetch_from_shelf）和场景组合出任务及判定卡（maxinsights bmk 规格），约 60% 的任务要求移动底盘加操作。
- **layout**：每个任务 5 个摆放（物体位姿、机器人起点和站位），每个都通过可达、路径、间距、开局判定、扰动 5 项检查，并用 genie 逆解复核。
- **genie_sim 任务文件**：可直接用 `geniesim benchmark run` 评测。
- **验证**：每个 layout 在 Isaac Sim 里跑静置物理检查（s7）、通用参考解（s8，证明任务可完成），以及判定自检（s9：参考解必须判成功；站着不动、乱挥、开局宣布完成必须判失败），并据参考解用时标定 t_max。
- **变体**：每个 layout 的随机扰动（位姿、物理参数在标定范围内抽样），分训练 / 评测集。
- **回放视频**：每个任务的参考解回合（1 个成功 + 全部失败）按记录的状态在 Isaac 里逐帧还原成 mp4（跟拍视角 + 机器人头部相机，标题栏写时间、夹爪开合、判定），`<out>/videos/index.html` 一页看完；不重新仿真，所以画面就是验收时那一回合。
- **冻结与报告**：manifest（所有依赖的 sha256、代码提交号、仿真器版本）、HTML 报告、真机摆放卡。
- **增量与无人值守**：改一处只重跑受影响的阶段；`accept` 一条命令跑完整验收（工作站阶段 → 云 GPU 批量仿真 → 变体 / 冻结 → 汇总），可断点续跑。

## 2. 方法

流水线 12 个阶段，每一步遵循“资产已提供 → 跳过；否则代码计算；代码算不准 → 大模型提议、代码校验；仍不可靠 → 进人工审核队列”：

| 阶段 | 做什么 | 方法要点 |
|---|---|---|
| s0 接入 | 资产归一化 | Z 朝上、米制、刚体根、碰撞体（有腔体的用盒子拼，否则凸包） |
| s3 机器人 | 能力卡 | 从 URDF 推断手臂链、可达图，和 genie 正运动学对比 |
| s1 标注 | 类别、抓取、稳定姿态、腔体、铰链、物理估计 | 大模型只判断材质 / 结构（多次投票），质量 = 网格体积 × 材质密度，给上下限 |
| s1b 物理 | 物理卡 + USD 覆盖层 | Isaac 里按标称值测试调参，再在上下限组合复测；求解器设置按物体类别 |
| s2 场景 | scene_meta | 光线投射找台面 / 层板、可放置区、可行走区、家具 |
| s4 任务 | 任务 + 判定卡 | 模板 × 场景；候选先过 IRM（逆可达图）预筛 |
| s5 layout | 5 个合格 layout / 任务 | 按种子并行抽样，IRM 选站位，5 项静态检查，genie 逆解复核；可放到 devbox 上跑 |
| s6 生成 | genie_sim 任务文件、manifest、contract、参考解计划 | 只写 `bmkgen_*` 文件 |
| s7 物理 | 静置回合 | 漂移、倾斜、开局接触；物理频率和项目一致 |
| s8 参考解 | 每个 layout 的参考解回合 | 通用动作原语 + genie 逆解；成功轨迹按物体坐标系存下供变体复用；每任务额外跑物理上下限两回合 |
| s9 判定自检 | 判定器校验 + t_max 标定 | 参考解 → 成功，空策略 → 指定失败标签；t_max = 最长参考解用时 × 系数 |
| s10 变体 / s11 冻结 | 扰动、分集、manifest、报告、摆放卡 | |

- 失败修复循环：物理或逆解不过的 layout 由 s5 重新采样；参考解失败时大模型提出有界的参数修改（代码限幅）后重跑；判定自检不一致只进人工审核。最多 3 轮。
- 缓存：每个阶段对输入（上游产物、本阶段代码及其 import 的模块、引用的规则值、项目配置、大模型开关）算哈希。
- 经验规则：所有阈值在 `bmkgen/rules.py`，每条注明来源事故。
- 仿真提速（默认开）：不渲染、策略静止后提前结束、同一 layout 的多次回合共用一个 Isaac 进程、判定钩子只在物体变换变化时重读、底盘到位等待的停滞出口（24 个任务配对 A/B：墙钟 −27%，逐任务判定相同）。
- 回放视频（`bmkgen/render_replay.py`、`bmkgen/videos.py`）：仿真时不渲染，事后回放出图。按判定钩子记的状态还原：20 Hz 的 `states.jsonl` 提供物体位姿、底盘 x/y/朝向、双臂和夹爪关节，1 Hz 的 `snapshots.jsonl` 补腰、头、轮子、铰接物体（线性插值）。场景按 genie 自己回放器的方式搭（背景在 /World、任务场景在 /Workspace、机器人重设根到 base_link），每帧只写状态、不走物理步，然后用 RTX 渲染两路相机，ffmpeg 编码。每个视频记一个回放误差：渲染出的夹爪中心和记录值的距离（首测平均 1.2 cm）。状态在哪台机器就在哪渲染（本机容器或 8 卡云 GPU 机），视频写进回合目录跟着结果同步回来。
- 批量：常驻 worker（每个 GPU 槽位一个长期容器），先探后跑（每个任务先跑一个 layout，成功才排其余），两台主机一个队列。

## 3. 环境与镜像包

| 组件 | 版本 / 位置 | 安装方式 |
|---|---|---|
| bmkgen 流水线环境 | Python 3.10.12，`requirements.txt`（numpy 2.2.6、scipy 1.15.3、shapely 2.1.2、trimesh 5.2.2、usd-core 26.8、google-genai 2.33.0 …） | `tools/setup_venv.sh`（`pip install -r requirements.txt`） |
| cuRobo 环境（可选） | cuRobo v0.7.8、torch 2.8.0 cu128、warp 1.8.1、numpy 1.26.4，`requirements-curobo.txt` | `tools/setup_venv.sh --curobo <目录>`（需 CUDA 12.x nvcc） |
| Isaac Sim 6.2 + genie_sim 运行环境 | geniesim4 镜像（工作站 docker 容器 `geniesim4`；8 卡云 GPU 机 上为 containerd 共享 rootfs；4 卡开发机 上为宿主机模式 rootfs，镜像 `usr-geniesim4@2`） | 不是 pip 包：按 genie_sim 文档构建 / 拉取镜像，挂载 genie_sim 源码到 `/workspace`、资产到 `/geniesim_assets` |
| genie_sim 源码 | `paths.genie_sim` | git checkout（s6 往里写 `bmkgen_*` 任务文件） |
| genie_sim 资产 | `paths.assets_root`（kosmo 场景、G2 机器人 USD、物体） | 资产包下载 / 同步 |
| evaluate_sim_bmk | `paths.bmk_repo`，容器里的副本 `paths.bmk_mirror` | git checkout + 同步到 `<genie_sim>/output/` |
| 大模型 | Gemini（Vertex AI，ADC）；可选 Claude Code CLI / Anthropic API / 关闭 | `gcloud auth application-default login` |
| 远程算力（内部可选） | 8 卡云 GPU 机（8×RTX PRO 6000，可用 GPU 0/2/3/6/7）、4 卡开发机（4 GPU devbox） | ssh 访问 + 远程 sim_root 下的镜像 / 资产副本；见 `docs/SITE.md` |

机器相关设置全部在站点文件（`~/.config/bmkgen/site.yaml` 或 `$BMKGEN_SITE`，模板 `sites/example.yaml`）。

## 4. 使用步骤

1. 准备 genie_sim 源码、资产、geniesim4 容器、evaluate_sim_bmk、ADC（README 第 1 节）。
2. `tools/setup_venv.sh --test`；新机器写站点文件，`python -m bmkgen.sitecfg check` 全部 ok。
3. 写项目文件（README 第 5 节；从 `projects/kosmo_teahouse.yaml` 改）。
4. `python -m bmkgen.cli run <项目> --until s5_layout`：看任务数、layout、`status` 和 `review`。
5. `python -m bmkgen.cli run <项目> --yes`，或无人值守 `python -m bmkgen.cli accept <项目> --detach`（站点有 8 卡云 GPU 机 / 4 卡开发机 时走批量，否则本机容器）。
6. 看 `<out>/videos/index.html`（每个任务的回放视频，`python -m bmkgen.cli videos <项目>`，accept 自动生成）、`<out>/report.html`、`<out>/accept/<时间>/summary.txt`、`s8_oracle/*/L*_summary.json` 的失败标签；处理审核项后 `regress` 重跑受影响的阶段。
7. 交付：`<out>/manifest.json` + genie_sim 任务文件（`<out>/genie_files.json` 列出）+ 判定卡 + 摆放卡。

## 5. 当前状态与限制（2026-11-29）

- 场景：Kosmo 茶水间；机器人：G2 移动版。11-29 全量验收（`accept/20261129_005459`，代码 abec8c8）：44 个任务 / 220 个 layout，参考解 201/218 成功（92%；11-28 为 150/208），44 个任务都至少有一个成功、31 个全部成功，空策略判定自检全部通过。剩余失败：运输中掉落 11、没抓住 3、翻倒 3。
- 茶水间里保留的任务全是 pick_place：推购物车（push_then_load）找不到站位，开微波炉只有 1 个合格 layout（要 5 个），货架取货找不到站位。铰接物体只支持柜子和微波炉；购物车没有轮子关节（低摩擦近似）；可达图只算运动学。
- 少数 layout 伸手时手臂卡住，原因未明（rules.py 里有记录），参考解退回后换路线重试。
- 机器相关的设置（主机、GPU 白名单、远程目录、容器、版本目录）都在站点文件里（`docs/SITE.md`）；没有远程主机时 `accept` 走本机容器（`--host local`），但不支持先探后跑，所有 layout 都会跑。
- 完整报告（HTML）：`docs/REPORT.html`。
