# [generative-sim-bmk](https://github.com/yelin2026/generative-sim-bmk)

> Python 包名是 `bmkgen`。

> **先看这里：使用说明报告**（主要功能、主要方法、环境镜像包、使用步骤、验收结果）
> - 在 GitHub 上直接看：[docs/OVERVIEW.md](docs/OVERVIEW.md)
> - 排版版本：[docs/REPORT.html](docs/REPORT.html)（GitHub 不渲染 HTML，clone 后用浏览器打开）
> - 在线版：https://claude.ai/artifact/RyZHKnt7MpjTF4g8AXfEFK （需要分享权限）

`bmkgen`：从仿真资产自动建立并验证机器人操作评测集（BMK）。目标机器人：智元 G2 移动版（crsB 90d）；仿真：genie_sim（Isaac Sim 6.2）；判定与运行器：evaluate_sim_bmk 的 bmk 规格和 hook。评测被测策略在 evaluate_sim_bmk 里跑：`bmkgen.cli export` 导出评测包交给它（第 8 节）。

输入一个项目文件（场景 USD + 物体资产 + 机器人），输出：任务和判定卡、每个任务 5 个经过检查的 layout、genie_sim 任务文件、每个 layout 的参考解回合和判定自检结果、训练 / 评测变体、带 sha256 的 manifest、HTML 报告和真机摆放卡。

- 使用说明报告（功能、方法、环境镜像包、使用步骤、验收结果）：`docs/REPORT.html`
- 学习梳理（过程树、每步方法与要解决的问题、遇到的问题和解决办法）：`docs/LEARNING.html`
- 功能、方法、环境概览：`docs/OVERVIEW.md`
- 参考手册（全部命令、项目字段、各阶段产物）：`docs/USAGE.md`
- 设计（架构、阶段接口、数据结构）：`docs/design.html`
- 本机配置（主机、路径、容器、GPU）：`docs/SITE.md`
- 机器人插件（宇树 G1、星海图 R1 Pro、智元 G2 灵巧手，submodule `robots/`；默认 G2 夹爪不需要插件）：`docs/ROBOT_PLUGINS.md`
- 开发约定：`CONTRIBUTING.md`

## 1. 前提

pip 装不了、需要事先准备的东西：

| 依赖 | 用途 | 说明 |
|---|---|---|
| Linux + NVIDIA GPU（RTX 5090 / RTX PRO 6000 验证过；每个仿真回合约 7 GB 显存） | s1b / s7 / s8 / s9 仿真阶段 | s0–s5 主要是 CPU |
| Python 3.10 | 流水线本身（`.venv`） | 工作站用的是 Ubuntu 自带的 3.10.12 |
| genie_sim 源码（[genie_sim_maxinsights](https://github.com/yelin2026/genie_sim_maxinsights)） | 机器人 URDF / 配置、genie 逆解、benchmark 运行器；s6 往里写 `bmkgen_*` 任务文件 | 嵌套子模块 `evaluate_sim_bmk/genie_sim_maxinsights/`，`--recurse-submodules` 一起拉下来，版本由 evaluate_sim_bmk 钉住（建 BMK 和评测用同一份 genie_sim）；也可以单独 `git clone https://github.com/yelin2026/genie_sim_maxinsights.git`。站点键 `paths.genie_sim`（`sites/example.yaml` 默认指向嵌套子模块），容器里是 `/workspace` |
| genie_sim 资产目录（含 kosmo 场景、G2 机器人 USD、物体） | 场景和物体 | 站点键 `paths.assets_root`，容器里是 `/geniesim_assets`；输出目录也放在它下面，宿主机和容器都能看到 |
| geniesim4 镜像（Isaac Sim 6.2 + genie_sim 运行环境） | 仿真阶段 | 公司镜像 `registry.maxinsights.ai/internal/robot-learning/geniesim4:v2`，拉取和起容器见下面“拉取仿真镜像”。工作站：一个正在运行的 docker 容器（默认名 `geniesim4`，用户 `isaac-sim`，挂载上面两个目录）；没有 docker 的机器（例如多卡开发机）：解开的 rootfs + `geniesim-host-env.sh`，见 `tools/devbox_isaac.sh` |
| evaluate_sim_bmk（git 子模块 `evaluate_sim_bmk/`，[github.com/yelin2026/evaluate_sim_bmk](https://github.com/yelin2026/evaluate_sim_bmk)）及其镜像副本 | bmk 规格格式、校验器、判定 hook、runner | `paths.bmk_repo`（默认就是子模块）；容器里运行的副本 `paths.bmk_mirror`（默认 `<genie_sim>/output/evaluate_sim_bmk`） |
| 大模型（默认 Gemini，可换任意模型，见第 6 节） | s1 / s3 / s8 修复里的大模型提议 | 默认 Gemini：`gcloud auth application-default login --no-launch-browser`（Vertex AI），或设 `GEMINI_API_KEY`；没有凭据时大模型自动关闭，相应条目进审核队列 |
| 可选：多卡 GPU 仿真机的 ssh 访问 | 批量并行跑 s7 / s8 / s9（`accept`）、s5 远程采样 | 在站点文件 `hosts:` 里配置（ssh 目标、远程目录、可用 GPU，见 docs/SITE.md）；没有也行，全部在本机容器里跑 |
| 可选：CUDA 12.x nvcc | cuRobo GPU 逆解（`requirements-curobo.txt`） | 目前只有 `tools/bench_reach.py` 和测试用到，没有它不影响流水线 |

### 拉取仿真镜像

**公司内部镜像（首选）**：

```bash
docker login registry.maxinsights.ai          # 公司镜像仓库账号（只需登录一次）
docker pull registry.maxinsights.ai/internal/robot-learning/geniesim4:v2
```

起容器（名字、两个挂载和站点文件 `sites/maxinsights_ws.yaml` 的 `container` 一节一致）：

```bash
docker run -d --name geniesim4 --gpus all --network host \
  -v <genie_sim 源码>:/workspace -v <genie_sim 资产目录>:/geniesim_assets \
  registry.maxinsights.ai/internal/robot-learning/geniesim4:v2 sleep infinity
.venv/bin/python -m bmkgen.sitecfg check      # 检查容器、路径是否就绪
```

没有 docker 的机器（多卡开发机）用解开的 rootfs（CPFS `$SIM/rootfs`），见 docs/SITE.md 和 `tools/devbox_isaac.sh`。

公司仓库访问不了时的备用（genie_sim 官方运行环境，不含公司镜像里加的依赖）：

| 镜像 | 大小 | 说明 |
|---|---|---|
| `registry.agibot.com/genie-sim/geniesim4:latest` | 31.7 GB | 智元官方仓库 |
| `yonhdee/genie_sim:geniesim4` | 31.7 GB | Docker Hub 上的同名镜像，大小和官方相同（没有逐字节比对过） |

## 2. 安装

代码仓库的层级（两个 git 子模块，嵌套一层）：

```
generative-sim-bmk/                  github.com/yelin2026/generative-sim-bmk
└── evaluate_sim_bmk/                子模块，https://github.com/yelin2026/evaluate_sim_bmk（判定 hook、runner、bmk 规格）
    └── genie_sim_maxinsights/       子模块，https://github.com/yelin2026/genie_sim_maxinsights（genie_sim 源码）
```

genie_sim 只放一份，放在 evaluate_sim_bmk 下面：evaluate_sim_bmk 本身就要钉住它评测用的 genie_sim 版本，generative-sim-bmk 再钉住 evaluate_sim_bmk，这样建 BMK 和评测 BMK 用的一定是同一个 genie_sim，也不会下载两份。要升级 genie_sim：先在 evaluate_sim_bmk 里更新子模块并提交，再在 generative-sim-bmk 里更新 evaluate_sim_bmk 的指向。

所有子模块都跟踪各自仓库的 **main 分支**（`.gitmodules` 里 `branch = main`）：evaluate_sim_bmk、它下面的 genie_sim_maxinsights /
g2_agent / unitree_g1_loco，以及 robots/ 下的机器人插件。git 子模块记录的是一个具体提交（GitHub 上显示成 `<子模块> @ <提交号>`），
这里钉的是验证过的、当时各仓库 main 的提交；之后哪个仓库的 main 又有新改动、这里的指向还没跟上时，一条命令把所有层级都换到各自 main 的最新提交：

```bash
make latest      # evaluate_sim_bmk（连同它的三个子模块，--recursive --remote）+ robots/*（私有，没有权限时跳过）都到各自 main 的最新提交
```

之后 `git status` 会显示有新提交的子模块；要让别人也用上，提交这些指向（`git add evaluate_sim_bmk robots && git commit`）再推送。
evaluate_sim_bmk 里面的三个子模块指向也要在 evaluate_sim_bmk 仓库里提交推送（它的 README 第 2 节）。

```bash
git clone --recurse-submodules git@github.com:yelin2026/generative-sim-bmk.git && cd generative-sim-bmk
# 已经 clone 过（没带子模块）：git submodule update --init --recursive
# 所有子模块都换到各自 main 的最新提交（不只是这里钉住的提交）：make latest
# 机器人插件是私有子模块（robots/unitree_g1、robots/galaxea_r1pro、robots/agibot_g2）：没有权限时跳过它们，默认 G2 夹爪照常可用
# 拉下来的是 evaluate_sim_bmk/（评测代码）和它里面的 evaluate_sim_bmk/genie_sim_maxinsights/（genie_sim 源码）
tools/setup_venv.sh --test            # 建 .venv，pip install -r requirements.txt，跑全部单元测试（约 1 分钟）
cp sites/example.yaml ~/.config/bmkgen/site.yaml   # 新机器：写上本机的 genie_sim / 资产 / 容器（见 docs/SITE.md）
.venv/bin/python -m bmkgen.sitecfg check           # 检查路径、容器、ADC 是否就绪
```

- 依赖版本都钉在 `requirements.txt`（取自工作站 `.venv`）；`make venv` / `make test` / `make site-check` 是同样的事。
- MaxInsights 工作站不需要站点文件：内置默认值就是 `sites/maxinsights_ws.yaml`。
- 没有 genie_sim / 资产的机器上，依赖它们的测试会自动跳过。

## 3. 跑一个项目（3 条命令）

```bash
.venv/bin/python -m bmkgen.cli run projects/kosmo_teahouse.yaml --until s5_layout   # s0–s5：资产、标注、物理、场景、任务、layout
.venv/bin/python -m bmkgen.cli run projects/kosmo_teahouse.yaml --yes               # 其余阶段：s6 生成 genie 任务，s7–s9 在 Isaac 里跑，s10 变体，s11 冻结
.venv/bin/python -m bmkgen.cli status projects/kosmo_teahouse.yaml                  # 各阶段状态 + 待审核数（review 子命令列出审核项）
```

- s0–s5 在本机 `.venv` 里跑，但其中三处会进 geniesim4 容器：s1b 物理测试（`physics: {sim: false}` 可关）、s3 和 genie 正运动学对比、s5 的 genie 逆解复核（`layout.verify_expand`）。
- 已完成且输入没变的阶段自动跳过（按代码 + 用到的规则值 + 项目配置 + 上游产物算哈希）。
- 仿真阶段第一次会写出 `<out>/run_manifest.json`（回合数、预计 GPU 小时）并停下等确认，`--yes` 表示确认。
- 默认仿真走本机容器（项目 `isaac.cmd: tools/run_in_isaac.sh`）。
- 回放视频：`.venv/bin/python -m bmkgen.cli videos <项目>`（每个任务 1 个成功回合 + 全部失败回合，`--all` 全部；`accept` 最后一步自动做，`--no-videos` 跳过）。按 s8 记录的状态在 Isaac 里逐帧还原（不重新仿真），左边跟拍、右边机器人头部相机，标题栏是时间、夹爪开合和判定；入口 `<out>/videos/index.html`。
- 无人值守验收（代替第 2 条）：`.venv/bin/python -m bmkgen.cli accept <项目> --detach`（`--resume --detach` 续跑；见 USAGE 1.1）。站点里配置了多卡 GPU 仿真机时，s7–s9 在这些机器上批量并行跑（`--host <主机名>`，多台用逗号连起来共用一个队列，例如 `--host gpu8,gpu4`；默认取站点的 `accept_host`）；站点没有远程主机时默认 `--host local`，s7–s9 在本机容器里跑。

## 4. 输出在哪

`<out>` = 项目文件里的 `out`（放在资产目录下，例如 `<assets_root>/bmkgen_out/<项目名>`）。

| 路径 | 内容 |
|---|---|
| `<out>/report.html` | 总报告：每个任务的判定卡、layout 和检查结果、参考解 / 判定自检、变体统计、阶段表、待审核项 |
| `<out>/videos/index.html` | 回放视频总览（视频本体在各回合目录 `runs/<genie 任务>/<时间>_oracle*/bmkgen_video.mp4`，旁边 `bmkgen_video.json` 记录帧数、回放误差、耗时） |
| `<out>/manifest.json` | 冻结清单：所有依赖文件的 sha256、仿真器版本、代码提交号 |
| `<out>/manifest_g2m.json` | 流水线内部的任务清单：每个（任务, layout）一条，路径是本机绝对路径，还带参考解的规划和路线（被测策略不该看到），所以不直接交给评测 |
| `<out>/eval_package_<项目>.tar.gz` | 评测包（`bmkgen.cli export` 生成）：交给 evaluate_sim_bmk 跑被测策略，见第 8 节 |
| `<out>/placement_cards/<任务>/<layout>.md` | 真机摆放卡 |
| `<out>/artifacts/<阶段>/...` | 每个阶段的产物（s4 判定卡 `s4_tasks/cards/*.yaml`，s5 layout `s5_layout/<任务>/L*.json`，s8 回合结果 `s8_oracle/<任务>/L*_summary.json`，s9 `s9_judge/report.json`） |
| `<out>/state.json`、`pipeline.log`、`review.json` | 阶段缓存状态、日志、人工审核队列 |
| `<out>/accept/<时间>/summary.txt` | `accept` 的汇总（参考解成功数、≥1 成功的任务数、判定自检） |
| `<genie_sim>/source/geniesim_benchmark/src/geniesim_benchmark/{config,benchmark/config}/…bmkgen_<项目>_*` | s6 写进 genie_sim 的任务文件（清单在 `<out>/genie_files.json`） |

## 5. 给新场景 / 新资产写项目文件

复制 `projects/kosmo_teahouse.yaml` 改下面几项（字段全表见 USAGE 第 2 节）：

```yaml
name: my_scene_g2m
out: "{assets_root}/bmkgen_out/my_scene_g2m"      # 必须在 path_map 的某个宿主机前缀下面，容器才能看到
# path_map / external 不写时取站点值（container.path_map、paths.bmk_repo / bmk_mirror / genie_sim）
scene:
  usd: "{assets_root}/background/my_scene/scene.usda"
  collision_usd: "{assets_root}/background/my_scene/collision.usdc"
  genie_scene_dir: background/my_scene/genie_g2   # genie_sim 的 scene_info_dir（相对资产根）
  # provided: {scene_meta: <scene_meta.json>, hold: {stable: true}}   # 场景自带的信息（第 7 节）
assets:                                           # USD 或 obj / glb / stl / ply
  - {id: mug, path: "{assets_root}/objects/.../mug/Aligned.usda"}   # 可加 provided: {...}（第 7 节）
robot:                                            # G2 移动版保持不变
  id: g2_crsb_90d
  platform: g2_crsb_90d
  robot_cfg: G2_crsB_90d_wbc.json
  urdf: "{genie_sim}/source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf"
  usd: "{assets_root}/robot/G2_crsB_90d/robot_full_body_collision.usda"
  mobile: true
tasks: {templates: [pick_place, put_in_container, open_articulated], max_tasks: 40, require_mobile_share: 0.6}
# llm: {backend: openai, model: deepseek-chat}   # 不写就用站点设置（默认 Gemini gemini-4-argon）；换模型见第 6 节
isaac: {cmd: tools/run_in_isaac.sh}
```

- `{assets_root}`、`{genie_sim}`、`{bmk_repo}`、`{bmk_mirror}`、`{home}` 由 `Project.load` 换成本机站点值（docs/SITE.md）；以 `{` 开头的值要加引号。写绝对路径也可以。
- 先 `--until s5_layout --llm off` 看场景解析（`artifacts/s2_scene/scene_meta.json`）和 layout 是否合理，再开大模型和仿真。
- `layout.host` / `physics.host` 不写就是本机；写站点里某台多卡 GPU 仿真机的名字，s5 采样 / s1b 物理测试就放到那台机器上跑。
- 新任务模板、新机器人：USAGE 第 5 节。

## 6. 大模型：默认 Gemini，也可以换成别的模型

大模型只做提议（物体类别、材质投票、场景面命名、机器人参数查证、参考解失败时的参数修改），由代码校验后才采用；没有大模型也能跑完（`--llm off`），相应条目进审核队列。

| `llm.backend` | 用什么 | 凭据 | 默认模型 |
|---|---|---|---|
| `gemini`（默认） | Google Gemini，Vertex AI 或 Gemini API | ADC 文件（`gcloud auth application-default login`），或环境变量 `GEMINI_API_KEY` / `GOOGLE_API_KEY` | `gemini-4-argon`，失败时换 `gemini-4-hydrogen` |
| `openai` | 任何 OpenAI 兼容接口：OpenAI、DeepSeek、通义千问（DashScope）、Kimi、智谱、OpenRouter，以及本机 vLLM / Ollama / LM Studio | `llm.openai.api_key_env` 指定的环境变量（默认 `OPENAI_API_KEY`；本机服务可以不要） | 无，必须写 `model` |
| `api` | Anthropic API（Claude） | `ANTHROPIC_API_KEY` | `claude-opus-5-5` |
| `claude_code` | 本机 Claude Code 命令行（`claude -p`） | Claude Code 自己的登录 | `claude-opus-5-5` |
| `off` | 不用大模型 | — | — |

**在哪里设**（优先级从高到低，模型只从写了同一个 backend 的那一级继承）：

1. 环境变量，临时换一次：`BMKGEN_LLM_BACKEND`、`BMKGEN_LLM_MODEL`、`BMKGEN_LLM_FALLBACK`（逗号分隔）
2. 项目文件的 `llm:`
3. 站点文件的 `llm:`（一台机器上所有项目共用，推荐写这里）
4. 上表里各 backend 的默认模型

```yaml
# 站点文件 ~/.config/bmkgen/site.yaml 里，换成 DeepSeek：
llm:
  backend: openai
  model: deepseek-chat
  openai: {base_url: "https://api.deepseek.com/v1", api_key_env: DEEPSEEK_API_KEY}

# 通义千问（看图要用 VL 模型）：
#   model: qwen-vl-max
#   openai: {base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1", api_key_env: DASHSCOPE_API_KEY}
# 本机 vLLM：
#   model: Qwen2.5-VL-72B-Instruct
#   openai: {base_url: "http://localhost:8000/v1"}
```

```bash
BMKGEN_LLM_BACKEND=openai BMKGEN_LLM_MODEL=gpt-5 .venv/bin/python -m bmkgen.cli run projects/my_scene.yaml   # 只这一次
.venv/bin/python -m bmkgen.sitecfg check      # 显示当前用哪个 backend / 模型，凭据在不在
```

注意：

- s1、s1b、s2 要看渲染图，`openai` 下请选支持图像输入的模型。
- `openai` 没有联网搜索，s3 查机器人参数时不带搜索直接问。
- 结构化输出默认用 `json_schema`，接口不支持时自动退到 `json_object`；也可以写 `llm.openai.json_mode: prompt`（只在提示里给 schema）。`llm.openai.extra` 会原样并进每个请求（例如 `{temperature: 0}`）。
- 每次回答按（模型、提示、图片）缓存在 `<out>/llm_cache/`，所以换模型会重新提问；换成非默认模型时，用到大模型的阶段会重跑。

## 7. 资产自带的信息：直接用，跳过对应环节

资产、场景或机器人如果已经带了某个环节的结果，流水线直接用这些信息，跳过相应的计算；没给的部分照常自动算出来。可以只给一部分，比如只给质量和抓取点，其余字段仍然自动算。

**放在哪里**（后者覆盖前者，按字段合并）：

1. 和资产文件放在一起的 `<文件名>.bmk_provided.json`，或同目录下的 `bmk_provided.json`。里面的相对路径相对这个 JSON 文件。
2. 项目文件里该资产 / `scene:` / `robot:` 下的 `provided:`，可以直接写内容，也可以写一个 JSON 文件的路径。

| 环节 | 写在哪一节 | 可以给什么 | 给了以后 |
|---|---|---|---|
| s0 资产归一化 | 资产 `normalized` | `usd`（已经 Z 朝上、米制、刚体根节点、带碰撞体），以及 `size_m`、`origin`、`bottom_offset_m`、`collider`、`mass_kg`、`com`、摩擦、`joints` 等 | 给了 `usd` 就原样使用，不再包一层、不再生成碰撞体；其余字段直接采用 |
| s3 机器人能力卡 | 机器人 `card` | 完整的 RobotCard（路径或内容，含手臂、夹爪、可达图） | 跳过 s3 |
| s1 物体标注 | 资产 `annotation` | `category`、`name_zh`、`aliases`、`grasps`、`stable_poses`、`container_inner`、`com`、`mass_kg`、摩擦、`restitution` | 给了类别 / 名称就不问大模型；给了抓取点就不采样；给了稳定姿态 / 腔体就不计算；质量、两个摩擦系数和恢复系数都给了就不做材质投票 |
| s1b 物理卡与 USD 覆盖层 | 资产 `physics` | `params`（每个参数一个值，或 `{value, range}`）、`verified: true`、`usd`（现成的物理覆盖层） | 参数直接采用；`verified` 或给了 `usd` 时这个资产不做 Isaac 物理测试；给了 `usd` 就用它当覆盖层 |
| s2 场景解析 | 场景 `scene_meta` | SceneMeta（路径或内容，至少有台面） | 跳过 s2 |
| s7 静置物理 | 场景和资产的 `hold` | `{stable: true}` | 场景和某个 layout 里摆的所有物体都声明了稳定，这个 layout 就不跑静置回合（报告记为 provided） |

例：`objects/mug/Aligned.bmk_provided.json`

```json
{
  "annotation": {"category": "cup", "name_zh": "马克杯",
                 "grasps": [{"pos": [0.045, 0, 0.05], "approach": [0, 0, -1], "closing": [1, 0, 0],
                             "width_m": 0.012, "kind": "top", "score": 1.0}]},
  "physics": {"params": {"mass_kg": 0.32, "static_friction": 0.6, "dynamic_friction": 0.5}, "verified": true},
  "hold": {"stable": true}
}
```

- 每个产物里的 `source` 字段会把这些值标成 `provided`，报告和审核项能看出哪些是资产给的、哪些是算的。
- 给出的内容（包括引用文件的内容）算进阶段的缓存键：改了 JSON，对应阶段会重跑；什么都没给时缓存键和以前一样。
- 旧写法仍然有效：`assets[].meta`（等同 `normalized`）、`scene.scene_meta`、`robot.card`。
- 字段格式见 `bmkgen/provided.py` 开头的说明和 `bmkgen/schema.py`（AssetMeta、SceneMeta、RobotCard、Grasp）。


### 7.1 SimReady 资产库（内部资产浏览器）的输入（2026-12-08）

内部资产浏览器（例如 `http://192.168.30.56:8796/`，索引 `/api/assets`，下载 `/api/download?name=<id>` 得到 ZIP）的条目格式和 bmkgen 原来的输入不一样。`bmkgen/simready.py` 把它转换成 bmkgen 的输入，不改资产本身：

```bash
# 能访问资产库的机器上：下载 + 解包 + 转换（保持资产库的目录结构：<dest>/scenes/..., <dest>/objects/...）
.venv/bin/python -m bmkgen.simready fetch --server http://192.168.30.56:8796 --dest ~/codes/genie_sim_assets/simready \
    scenes/real2sim/real2sim_f2b7e02130594369a6872b74d59cae57/scene.usda objects/real2sim/real2sim_8147f64c59c24de396c0e792ea8473c5/asset.usda
# 工作站访问不了资产库（403）：在别的机器下载 ZIP，拷过来后
.venv/bin/python -m bmkgen.simready unpack --dest ~/codes/genie_sim_assets/simready --id <资产库 id> <ZIP>
.venv/bin/python -m bmkgen.simready import <条目目录> ...       # 只重新生成转换结果
```

| 资产库给的 | 和 bmkgen 的差别 | 转换 |
|---|---|---|
| 物体 `asset.json`：中英文名、类别、别名、尺寸、质量、摩擦、恢复系数、质心、刚体 / 关节 / 碰撞体路径 | 类别很粗（beverage / appliance / food），bmkgen 要自己的类别（bottle / microwave / fridge …）；没有 sidecar | 在 `asset.usda` 旁写 `bmk_provided.json`（第 7 节）：`annotation`（按名称映射类别，铰接类在前，“瓶”在“可乐 → 罐”名字规则之前；英文别名，`name_en` 在前）+ `physics.params`。手写的 sidecar（没有 `simready` 一节）不覆盖 |
| 场景 `scene.json` / `objects.json` / `objects/<id>/` | real2sim 场景保留采集坐标系，地面不在 z = 0（酒店客房 -1.32 m）；genie 机器人出生、判定钩子、导航都假设地面在 0 | `bmk/scene.usda`：引用场景的 `/World` 并整体平移到地面 z = 0（地面 = 水平碰撞面面积直方图最低的大面，地板做成盒子时取顶面）；地面已在 0 的场景直接 sub-layer |
| 3DGS 场景里家具没有碰撞体，只有每个物体下面一小块支撑面（办公走廊：8 块 `*WorktopSupport`） | s2 找不到台面（只剩几块小面），导航图上台面不存在，机器人会开进台面 | 把同高度、相邻的支撑块合成一个不可见的家具盒（`/World/BmkSupportProxy/Furniture_NN`，box Mesh 碰撞体，从地面到支撑块底下 2 mm；顶面按支撑块顶面拟合平面，扫描台面不水平时仍是一个连续台面） |
| 刚体 | 判定钩子在回合开始时再加 PhysX 接触报告会让铰接体重建 | `bmk/genie_g2/background.usda`：sub-layer `bmk/scene.usda`，给 `/World/Objects` 下所有刚体预先加 `PhysxContactReportAPI`（genie 场景目录 = `bmk/genie_g2`） |
| 场景物体实例 → 资产库 id | | `bmk/simready_import.json`：实例路径、资产 id、名称、类别、sidecar、地面平移量、家具盒 |

项目文件（例：`projects/simready_hotel_coke.yaml`、`projects/simready_hallway_mw.yaml`）：

```yaml
scene:
  usd: "{assets_root}/simready/scenes/<...>/bmk/scene.usda"
  genie_scene_dir: simready/scenes/<...>/bmk/genie_g2
  genie_scene_usd: simready/scenes/<...>/bmk/genie_g2/background.usda
assets:
  - {id: coke, path: "{assets_root}/simready/objects/real2sim/<id>/asset.usda"}     # sidecar 自动读到
```

为这类资产在流水线里补的处理（12-08）：

- s0：铰接体上比 `rules.ART_DOOR_MIN_SIZE_M`（10 cm）小的限位转动关节是旋钮，不当门（不找把手、不加门铰链摩擦、不做 door_force；SimReady 微波炉两个旋钮的把手是 Cylinder 碰撞体，door_force 曾因此崩溃）。
- s1b：资产提供了估计里没有的参数（铰接体的 restitution）时也给 `bounds`（原来 KeyError）。
- s1b door_force：把手路径下没有几何体时记失败、继续测别的关节，不再崩溃。
- s5 场景点云：USDZ 包里的图层（`x.usdz[inner.usda]`）按包文件算哈希。
- s5 微波炉摆放：台面空闲多边形是射线格子拼成的，斜放的台面边缘是锯齿，容差放宽到 0.75 格。
- `layout.art_in_place: true`：场景自带的铰接体留在原位（扫描 / 3DGS 场景里它就在那儿），layout 只变机器人站位和起点。
- `tasks.force_mobile: true`：所有任务都从别处开过去（open_articulated 原来永远不移动；微波炉固定时 layout 几乎相同，全被判重复）；台面上的铰接体移动任务也会按 `start_for` 选起点了。

### 7.2 RoboDojo 物体库的输入（2026-12-10）

rax 用的 RoboDojo 资产库（`Assets/Object/RoboDojo/<Rigid|Geometry|Articulation|Clutter>/<类别>/<编号>/`，每个实例一份 `object.usdz` + `metadata.json` + `description.json`）。USD 本身是 Z 轴朝上、米制、原点在中心，但没有质量，名称和物理参数在旁边的 JSON 里，目录结构也和 genie_sim 资产库不同。`bmkgen/robodojo.py` 一次性转换成 bmkgen 的物体条目：

```bash
.venv/bin/python -m bmkgen.robodojo import --src <RoboDojo 资产库>/Assets/Object/RoboDojo \
    --dest ~/codes/genie_sim_assets/objects/robodojo --kinds Rigid,Geometry,Articulation,Clutter
```

- 每个条目 `objects/robodojo/<kind>/<类别>/robodojo_<类别>_<编号>/`：复制的 `object.usd[z]`、`Aligned.usda`（`/World/entity` 引用它，补上库里的质量和摩擦）、`bmk_provided.json`（类别、英文名、质量、摩擦，s1 不再问大模型）。
- `index.json` 每行一个条目：路径、尺寸、质量、名称、刚体 / 碰撞 / 关节数，`check` = `ok` | `axes`（尺寸一样、轴的顺序不同）| `scale`（USD 和库里的尺寸对不上，先别用）。12-10 转换 737 个：ok 699、axes 7、scale 30（相框、部分工具）。
- 项目里直接写 `path: "{assets_root}/objects/robodojo/rigid/bottle/robodojo_bottle_00000/Aligned.usda"`；用到的条目要同步到 devbox 的 CPFS 资产目录。
- RoboDojo 的 Room 只是空房间（没有家具），不转换；物体放进已有的 genie 场景。例子：`projects/rd_tabletop.yaml`（Kosmo 茶室：可乐放进收纳筐、果汁盒换桌）。
- 太大的碗（16 cm）超出 G2 夹爪、也没有识别出内腔，不适合作被抓物体。

## 8. 评测：交给 evaluate_sim_bmk 跑

建 BMK（本仓库）和评测 BMK（[evaluate_sim_bmk](https://github.com/yelin2026/evaluate_sim_bmk)）分在两个仓库，用的是同一套判定和同一个仿真：

- **genie_sim 是仿真器和任务加载器**：`geniesim benchmark run <任务>` 加载场景、机器人，被测策略通过它的接口控制机器人。它不负责判成败，也不负责批量组织评测。
- **evaluate_sim_bmk 是评测代码**：批量起回合（`tools/bmk.sh run`）、在 genie_sim 里挂判定钩子按判定卡判成败、汇总成功率和报告。
- **本仓库建 BMK 时就用 evaluate_sim_bmk 的判定钩子**：s7–s9 跑 genie_sim 时挂的是它的 `bmk/adapters/geniesim_launch.py`（本仓库的 `bmkgen/sim_launch.py` 只在外面加了提速选项）。所以参考解成功率和之后被测策略的成功率是同一把尺子量出来的。

两边的交接物是**评测包**。建 BMK 的机器上也要评测时，一条命令就够，不用自己找评测包、也不用手写 `MANIFEST`：

```bash
.venv/bin/python -m bmkgen.cli eval projects/my_scene.yaml            # 评测包 -> 装进 evaluate_sim_bmk 子模块 -> bmk.sh run
.venv/bin/python -m bmkgen.cli eval projects/my_scene.yaml --report   # 最近一次评测的报告（也可以给 run id）
#   它从项目文件自己找：结果目录（out:）、最近一次验收导出的评测包 <out>/eval_package/（没有就按最近一次验收选的 layout 导出）、
#   evaluate_sim_bmk（external.bmk_repo）、MANIFEST（评测包 BMK_PACKAGE.json 里记的 configs/bmkgen/<项目>/manifest.json）；
#   同一个评测包只装一次；每次评测的 run id 记在 <out>/eval_runs.json
#   常用参数：--policy（被测方，默认 Agent2Act + Gemini）、--filter（任务正则）、--site（BMK_SITE）、--hours / --deadline、--dry-run
```

在别的机器上评测（或想一步步来）时，按下面手动交接：

```bash
# 本仓库（建 BMK 的机器）
.venv/bin/python -m bmkgen.cli tmax projects/my_scene.yaml      # 把 s9 标定的时限写进判定卡（s9 跑完会自动做，一般不用；没写进去 export 会提醒）
.venv/bin/python -m bmkgen.cli export projects/my_scene.yaml    # → <out>/eval_package_my_scene.tar.gz
#   默认只收参考解成功的 layout（任务确定能做成）；--select all 全收；--variants 加上 s10 的评测变体
#   --install：直接装进本机的 evaluate_sim_bmk 子模块、genie_sim 和资产目录

# evaluate_sim_bmk（跑评测的机器，在它的检出目录里；站点配置见它的 docs/INSTALL.md）
bash tools/bmk.sh install-bmk eval_package_my_scene.tar.gz
MANIFEST=configs/bmkgen/my_scene/manifest.json bash tools/bmk.sh run "2026-12-01 06:00"     # 缺省被测方 Agent2Act + Gemini，可换
MANIFEST=configs/bmkgen/my_scene/manifest.json bash tools/bmk.sh report my_scene <run_id>  # summary.md：每个任务的成功数 + 参考解成功的 layout 数
```

评测包里有什么：

| 包里 | 装到评测机器的 | 内容 |
|---|---|---|
| `repo/configs/bmkgen/<项目>/manifest.json` | evaluate_sim_bmk 仓库 | 评测清单（`run` 的 `MANIFEST`）：每个（任务, layout）一条，`task`、`layout`、`spec`（判定卡）、`contract`（资产契约）、`bindings`、`platform`、`robot`、`instruction`、`gripper_force`、`stepout_scale`、`ref`（本仓库参考解在这个 layout 上的结果）、`source: generative-sim-bmk`。路径相对 evaluate_sim_bmk 根目录；不含参考解的规划和路线 |
| `repo/configs/bmkgen/<项目>/cards/`、`contract.yaml` | 同上 | 判定卡；资产契约（生成物体的类别和 prim 路径，判定器靠它找到物体） |
| `genie_sim/…` | 站点的 genie_sim | s6 写的 genie_sim 任务文件 `bmkgen_<项目>_*` |
| `genie_sim_registry/robot_init_states.block.py` | 站点 genie_sim 的 `robot_init_states.py` | s6 在 genie_sim 任务登记表里写的这个项目的一段（每个任务的机器人初始状态）；安装时同名旧段先删再追加 |
| `genie_sim_assets/bmkgen_out/<项目>/…` | 站点的资产目录（容器里 `/geniesim_assets`） | 任务场景 USD、物体物理覆盖层和它引用的标注 / 归一化层（顺着 USD 引用自动收齐） |
| `BMK_PACKAGE.json`、`SHA256SUMS` | — | 包说明（任务数、参考解成功率、代码和仿真版本、`requires`：场景引用但不在包里的基础资产，评测机器上必须有）；校验和，安装时核对 |

- 生成任务的参考解只在本仓库跑（s8）。evaluate_sim_bmk 的 `POLICY=ref` 对生成任务只支持站着不动（`REF_ARGS="--task idle"`），用来检查任务能加载、判定能出结果。
- evaluate_sim_bmk 的五层报告目前只认它自己的 K01–K03；生成任务的 `report` 出按在线判定汇总的成功率（`summary.md` / `summary.json`）。
- 实测（11-30，feas3 项目，第二台 4 卡 GPU 开发机，host 模式）：导出 3 个任务 9 个 layout（参考解都成功），`install-bmk` 装上后用 `bmk.sh run` 把 9 个 layout 并行跑在 3 块 GPU 上（每块 3 个回合，约 33 分钟），被测方是站着不动的策略：9 个回合都正常加载、判定卡和资产契约生效、录像齐全，全部判超时失败（never_grasped，和 s9 判定自检的预期一致），`report` 汇总 0/9。这次还查出并修好了一个漏项：genie_sim 任务登记表 `robot_init_states.py` 里的项目段现在随包带走（没有它别的机器上回合会起不来）。真被测模型（Agent2Act + Gemini）的回合还没在生成任务上跑过。

## 9. 常见问题（来自 docs/NEXT.md 和 USAGE 里记录的事故）

| 现象 | 原因 / 处理 |
|---|---|
| `[llm] Gemini unavailable ...; LLM off` | ADC 过期或没有：`gcloud auth application-default login --no-launch-browser`，或设 `GEMINI_API_KEY`；站点 `llm.gcp` 指定凭据文件和项目；也可以换模型（第 6 节） |
| 仿真阶段停在 “needs confirmation” | 第一次跑或回合清单变了：看 `<out>/run_manifest.json`，加 `--yes` |
| `state.json` 解析失败（磁盘满 / 同步中断截断过） | `python -m bmkgen.cli state rebuild <项目>`；`accept` 启动时会自动做 |
| 改了缓存键方案 / 合并了只改搬运层的代码后整条流水线要重跑 | 产物没变时 `python -m bmkgen.cli state adopt <项目> <阶段...>`（会掩盖真实的代码变化，只在确认无关时用） |
| 批量里没有我刚改的代码 | 批量只取 git HEAD（`git archive`）；未提交的改动用 `--patch-dir` 带上，见 USAGE 1.1 |
| 停掉一次 `accept`（`--detach` 启动的） | `python -m bmkgen.cli accept <项目> --stop`：停整个进程组（含 s5 / s1b 工作进程）和远程批量；只 kill accept 的 pid 会留下孤儿工作进程。之后 `--resume --detach` 续跑 |
| Isaac 启动崩溃：`Resource temporarily unavailable` / `can't start new thread` / `vkCreateDevice failed` | 机器的 pid / 线程上限被打满（例如多卡开发机上同时有别的批量，load > 150）：减少槽位（`--slots`、`--host-slots`），s5 远程进程数已限到 64 / 48 |
| Isaac 不出图 / 找不到图形设备 | 不要设 `CUDA_VISIBLE_DEVICES`；多卡机器用 `BMKGEN_GPU=<卡号>`（`sim_launch.patch_gpu`） |
| devbox 重启后 `/isaac-sim missing` | `sudo $SIM/bin/geniesim-host-links.sh` |
| s5 / s1b 远程跑完又在本机重跑 | 远程镜像（资产 / genie_sim 副本）和本机内容不一致，按设计退回本机；先同步镜像 |
| 新机器上物体掉穿桌面 | 选择性同步漏了 USD 引用的 out 目录文件（s1b `physics.usda` → `asset.usda`），已修；仍出现时检查同步列表 |
| `bmkgen.cli status` 的 s7–s9 行只反映最后一个批量单元 | 已知限制；逐 layout 结果和 `s9_judge/report.json` 是完整的 |
| `review.json` 偶尔丢条目 | 并发写的已知问题，未修 |
| `videos` 里某个回合“无视频（状态记录不在本机 / 仿真机）” | 该回合的 `states.jsonl` 已被清理；重跑那个 layout 的 s8 后再 `videos` |
| 仿真机报 “GPU belongs to other people” | 这台机器只允许用站点里列出的 GPU（`hosts.<主机名>.gpus` / `forbidden_gpus`），别的卡是别人的 |
| 开局或开车途中机器人翻倒 | 历史参考解约 2–3%，不是 bug 时重跑；`settle_stall_s` 不要再缩短（0.5 s 试过会翻） |
