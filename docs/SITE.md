# 站点配置（本机 / 主机相关的设置）

所有和某台机器有关的值（genie_sim 和资产在哪、Isaac 容器、远程仿真主机、GPU 白名单、槽位、cuRobo 环境、大模型凭据）集中在一个站点文件里，代码通过 `bmkgen/sitecfg.py` 读取。

## 查找顺序

1. 环境变量 `BMKGEN_SITE`（YAML 文件；相对路径按仓库根解析，例如 `sites/maxinsights_ws.yaml`）
2. `~/.config/bmkgen/site.yaml`
3. 都没有：用 `bmkgen/sitecfg.py` 里的内置默认值 = MaxInsights 工作站当前的值（和 `sites/maxinsights_ws.yaml` 相同，`test_sitecfg.py` 保证两者一致），所以工作站上不放站点文件时行为和以前完全一样。

站点文件按键深合并到默认值上（字典逐键合并，列表和标量整体替换），只需写和默认不同的键；`hosts: {p110: null}` 删除一个继承来的主机。字符串里可以用 `{home}`、`{repo}`（本仓库 generative-sim-bmk 的根目录）、`{genie_sim}`、`{assets_root}`，主机条目里还可以用 `{sim_root}`；开头的 `~` 会展开。

```bash
python -m bmkgen.sitecfg show        # 用的是哪个文件、合并后的值
python -m bmkgen.sitecfg check [-s]  # 路径是否存在、容器是否在跑、ADC 文件、(-s) 各主机 ssh 是否可达
python -m bmkgen.sitecfg env         # 给 tools/*.sh 用的 export（tools/site_env.sh 会自动调用）
python -m bmkgen.sitecfg get hosts.p110.gpus
python -m bmkgen.sitecfg sim-host p110 # tools/p110_run.sh 用的主机变量
```

shell 脚本（`tools/run_in_isaac.sh`、`devbox_isaac.sh`、`devbox_run.sh`）在开头 source `tools/site_env.sh`：有站点文件时把站点值导出成脚本原本就读的环境变量（`BMKGEN_CONTAINER`、`BMKGEN_CONTAINER_USER`、`BMKGEN_SIM`、`BMKGEN_P110`、`BMKGEN_MMDEV4`、`BMKGEN_DEVBOX_GPUS`、`BMKGEN_CTR_TO_WS`、`BMKGEN_GENIE_SIM`），已经设置的环境变量优先；没有站点文件时什么都不做。

站点文件不是阶段输入：改站点 YAML 不会让任何阶段重跑（阶段哈希只算 `bmkgen/` 下的 `.py`）。

## 键

| 键 | 含义 | 工作站的值 |
|---|---|---|
| `paths.genie_sim` | genie_sim 源码（容器里 `/workspace`）；新机器用嵌套子模块 `{repo}/evaluate_sim_bmk/genie_sim_maxinsights`（[genie_sim_maxinsights](https://github.com/yelin2026/genie_sim_maxinsights)） | `/home/yelin/codes/genie_sim`（工作站多个窗口共用的开发副本） |
| `paths.assets_root` | genie_sim 资产根（容器里 `/geniesim_assets`）；s1b 远程用它定位输出目录 | `/home/yelin/codes/genie_sim_assets` |
| `paths.bmk_repo` | evaluate_sim_bmk 仓库 | `{repo}/evaluate_sim_bmk`（git 子模块） |
| `paths.bmk_mirror` | 容器里运行的 bmk 副本 | `{genie_sim}/output/evaluate_sim_bmk` |
| `paths.curobo_python` | 可选 cuRobo 环境的 python | `/home/yelin/codes/venvs/curobo_bmk/bin/python` |
| `paths.scene_cache` | 场景点云缓存 | `~/.cache/bmkgen/scene_cloud` |
| `container.name` / `user` | 本机 Isaac 容器 | `geniesim4` / `isaac-sim` |
| `container.path_map` | 本机目录 → 容器挂载点 | 资产 → `/geniesim_assets`，genie_sim → `/workspace` |
| `llm.backend` | 默认大模型后端（说明用；项目 `llm.backend` 仍是实际开关） | `gemini` |
| `llm.gcp.credentials` / `project` / `location` | Vertex ADC 文件、项目（null = ADC 的 quota_project_id）、区域；项目文件 `llm.gcp` 覆盖 | `~/.config/gcloud/application_default_credentials.json` / null / `global` |
| `hosts.<名>.ssh` | ssh 目标 | p110 `root@47.85.126.110`，mm-dev4 `mm-dev4`（~/.ssh/config 别名） |
| `hosts.<名>.kind` | `ctr`（containerd + 共享 rootfs）/ `hostenv`（镜像 rootfs 直接在宿主机跑） | p110 ctr，mm-dev4 hostenv |
| `hosts.<名>.sim_root` | 远程工作根目录 | p110 `/mnt/data/yelin/sim`，mm-dev4 `/mnt/training/robot_learning/users/yelin/sim` |
| `hosts.p110.rootfs` / `image_config` | geniesim4 rootfs 和镜像 config.json | `/mnt/data/yelin/geniesim4/{rootfs,config.json}` |
| `hosts.<名>.host_python` | 远程宿主机自己的 python | p110 `/mnt/data/conda/bin/python3.10`，mm-dev4 `python3` |
| `hosts.<名>.chown` | 同步后文件属主 | p110 `1234:1234` |
| `hosts.<名>.bmkgen_python` | 远程 bmkgen venv（有它的主机才能做 s5 / s1b 远程） | mm-dev4 `{sim_root}/venvs/bmkgen/bin/python` |
| `hosts.<名>.isaac_python` / `host_env` | 远程镜像 python / 环境脚本 | `{sim_root}/bin/geniesim-host-env.sh [python3]` |
| `hosts.<名>.tmp_root` | s5 / s1b 远程作业目录 | `{sim_root}/tmp` |
| `hosts.<名>.path_map` / `isaac_path_map` | 本机路径 → 远程目录（和 `container.path_map` 一起推出容器挂载点 → 远程目录）/ 远程容器路径 | 见 `sites/maxinsights_ws.yaml` |
| `hosts.<名>.gpus` / `forbidden_gpus` | 可用 GPU / 绝不能用的 GPU | p110 `[0,2,3,6,7]` / `[1,4,5]`，mm-dev4 `[0,1,2,3]` / `[]` |
| `hosts.<名>.max_slots_per_gpu` | 批量里 `--host-slots` 没写时的每卡槽位上限 | mm-dev4 3（p110 用 `--slots`） |
| `hosts.<名>.genie_versions` | genie_sim 版本目录（`p110_run.sh --genie-sync`、s5 远程复核） | `{sim_root}/genie_sim_versions` |
| `accept_host` | `bmkgen.cli accept --host` 默认；站点里没有这台主机时为 `local`（本机容器） | `p110` |
| `hosts.<名>.s5_workers` / `s5_verify_procs` | s5 远程采样进程数 / genie 复核进程数 | mm-dev4 64 / 48 |

## 第一阶段已替换

行号是 `integ` 上原来的位置。

| 文件:行 | 原来的硬编码 | 现在读的键 |
|---|---|---|
| `bmkgen/s5_remote.py:37-56` | `_SIM = /mnt/training/.../yelin/sim`，`REMOTE_DEFAULTS["mm-dev4"]`（python、isaac_python、root、path_map、isaac_path_map、workers 64、verify_procs 48） | `sitecfg.remote_defaults()` ← `hosts.<名>.{bmkgen_python, isaac_python, tmp_root, path_map, isaac_path_map, s5_workers, s5_verify_procs}` |
| `bmkgen/s1b_remote.py:32` | `ASSETS_HOST = /home/yelin/codes/genie_sim_assets` | `paths.assets_root` |
| `bmkgen/s1b_remote.py:37` | `HOST_ENV = {"mm-dev4": .../geniesim-host-env.sh}` | `hosts.<名>.host_env` |
| `bmkgen/llm.py:101-104` | ADC 路径、项目、区域只来自项目 `llm.gcp` 或写死的默认 | `llm.gcp.*`（项目 `llm.gcp` 优先） |
| `tools/run_in_isaac.sh:11` 及 3 处 `-u isaac-sim` | 容器名 / 用户 | `container.name` / `container.user`（经 `site_env.sh`）；顺带 tar 时排除 `.venv` |
| `tools/run_in_isaac.sh:8`、`tools/devbox_isaac.sh:14` | `BMKGEN_SIM` 默认 `/mnt/training/.../yelin/sim` | `hosts.mm-dev4.sim_root`（经 `site_env.sh`；脚本默认值保留） |
| `tools/devbox_run.sh` | 同上（开头 source `site_env.sh`） | 同上 |
| `bmkgen/tests/test_kin.py:10`、`test_irm.py:11`、`test_gpu_reach.py:11`、`test_reach_check.py:10`、`test_s5_speed.py:56` | G2 URDF 绝对路径 | `paths.genie_sim` |
| `bmkgen/tests/test_scene_layout.py:15, 118` | kosmo 场景目录、真实输出目录 | `paths.assets_root` |
| `bmkgen/tests/test_phys_ranges.py:355` | 微波炉回归场景 | `paths.assets_root` |
| `bmkgen/tests/test_sim_speed.py:11` | maxinsights 仓库 | `paths.bmk_repo` |
| `bmkgen/tests/test_sim_speed_hook.py:10, 67` | bmk 副本、genie_sim | `paths.bmk_mirror`、`paths.genie_sim` |

第二阶段把 `s5_remote.py`、`sitecfg.py` 放进了 `pipeline._NOT_INPUTS`，缓存影响见下面“合并后的缓存影响”。

## 项目文件里的站点变量

`pipeline.Project.load`（以及 `tools/p110_batch.py`、`bmkgen.accept` 读项目的地方）先用 `sitecfg.expand_project` 展开：

- 字符串里的 `{assets_root}`、`{genie_sim}`、`{bmk_repo}`、`{bmk_mirror}`、`{home}` 换成本机站点值；别的 `{...}` 原样保留。YAML 里以 `{` 开头的值要加引号：`out: "{assets_root}/bmkgen_out/x"`。
- 没写 `path_map` 时用站点 `container.path_map`；`external.bmk_repo / bmk_mirror / genie_sim` 没写时用站点 `paths`。
- 展开后的项目才进入阶段哈希和 `<out>/project.used.json`（容器 / 远程主机拿到的都是绝对路径，不需要那边有站点文件）。`projects/kosmo_teahouse.yaml` 和夹具 `g2m_orange/project.yaml` 已改成变量，用默认站点展开后和原来的绝对路径逐字相同（`test_sitecfg.py` 检查），所以阶段哈希不变。
- 写绝对路径的项目文件照常可用。

## 第二阶段（已完成）

| 位置 | 原来 | 现在 |
|---|---|---|
| `bmkgen/pipeline.py` `_NOT_INPUTS` | 只有 `s1b_remote.py` 等编排模块 | 加 `s5_remote.py`、`sitecfg.py`（搬运层 / 站点，不是阶段逻辑） |
| `bmkgen/pipeline.py` `Project.load` | 原样读 YAML | `sitecfg.expand_project`：变量展开，`path_map` / `external` 缺省取站点 |
| `projects/kosmo_teahouse.yaml`（20 处）、`bmkgen/tests/fixtures/g2m_orange/project.yaml`、`make_fixture.py` | `/home/yelin/...` | `{assets_root}` / `{genie_sim}` / `{bmk_repo}` / `{bmk_mirror}`，`make_fixture.py` 用 `sitecfg.path` |
| `tools/p110_run.sh` 主机块 | `case p110 / mm-dev4`：ssh、SIM、RPY、CHOWN、默认 GPU、挂载映射、`ROOTFS`、镜像 `config.json`、`1|4|5` 别人的 GPU、`CTR_TO_WS` 默认、`$SIM/genie_sim_versions` | `python -m bmkgen.sitecfg sim-host <名>` 输出这些变量（任意站点主机名，按 `kind` 分支）；`BMKGEN_P110` / `BMKGEN_MMDEV4` 仍可覆盖 ssh 目标；版本目录 = `hosts.<名>.genie_versions` |
| `tools/p110_batch.py` | `DEFAULT_GPUS`、`DEFAULT_HOST_SLOTS`、主机名校验、`"0 1 2 3"`、`GPUs 1, 4, 5 of P110` | `sitecfg.batch_gpus()` / `batch_max_slots()` / `forbidden_gpus()` / `devbox_host()`；`load_project` 展开变量；子进程带 `BMKGEN_PY`（快照里没有 `.venv`，`p110_run.sh` 用它读站点） |
| `bmkgen/s5_remote.py` | integ 新增的 `genie_versions` 写死 | `hosts.<名>.genie_versions` |
| `bmkgen/accept.py` | `--host` 默认 `p110`，只能走批量 | 默认 `sitecfg.accept_host()`（站点 `accept_host`，工作站 `p110`；站点里没有这台主机时 = `local`）；`--host local`：s7–s9（和回归探针的 s7 / s8）用项目自己的 `isaac.cmd`（默认 `tools/run_in_isaac.sh`）在本机容器里跑，不经批量；写给远程的 `p110_accept.yaml` 是展开后的项目 |
| `bmkgen/stages/s3_robot.py:335` | 容器名默认 `"geniesim4"` | 项目 `isaac.container`，否则站点 `container.name` |
| `bmkgen/gpu_reach.py:2, 26` | 文档里的 cuRobo venv 路径 | `site paths.curobo_python` |
| `tools/devbox_run.sh` | `P110_GPUS` 默认 `"0 1 2 3"` | 否则 `BMKGEN_DEVBOX_GPUS`（站点 devbox 的 `gpus`，经 `site_env.sh`），再否则 `"0 1 2 3"` |
| `bmkgen/tests/test_s1b_remote.py:54` | mm-dev4 路径 | 站点 `sim_root` |
| `tools/accept_unattended.sh`、`tools/rehash_stages.py`、`tools/rebuild_state.py` | 转调 cli 的旧包装 | 删除；用 `python -m bmkgen.cli accept ... --detach` / `state adopt` / `state rebuild` |

站点键的变化：`hosts.p110` 增加 `path_map`（推出 P110 的挂载映射）和 `genie_versions`；`slots_per_gpu` 改名为 `max_slots_per_gpu`（批量里 `--host-slots` 没写时的每卡上限，只有 mm-dev4 = 3）；新增顶层 `accept_host`。

### 合并后的缓存影响（和 integ 比，按阶段代码 + 规则值算）

- 不变：s0、s1、s1b、s2、s6、s7、s8、s9、s11。
- 变了：s3（容器名默认值那一行）、s4 / s5 / s10（`s5_remote.py` 移出代码闭包）。产物不受影响，合并后跑一次 `python -m bmkgen.cli state adopt projects/kosmo_teahouse.yaml s3_robot s4_tasks s5_layout s10_variants`；如果同时合入主 worktree 的抓取修复（`primitives.py`），s5 及下游本来就要重跑，就不要 adopt s5 之后的阶段。

### 仍保留的写死值（有意的）

- `tools/run_in_isaac.sh:9`、`tools/devbox_isaac.sh:15` 的 `BMKGEN_SIM` 默认值：devbox 上没有站点文件和 `.venv` 时的兜底，和内置默认一致；有站点文件时 `site_env.sh` 覆盖。
- `bmkgen/tests/fixtures/g2m_orange/artifacts/*.json` 里的路径：夹具数据（由 `make_fixture.py generate` 生成），测试不按这些路径读文件。
- `bmkgen/sim_version.py describe <项目>` 独立运行时不展开站点变量（它要能在没有 bmkgen 的仿真主机上用系统 python 跑，也在 s5–s9 的代码闭包里，改它会让这些阶段重跑）：对变量写法的项目用 `<out>/project.used.json`。
- `docs/design.html:56`、`docs/NEXT.md` 里的路径和 IP：交接 / 设计记录，重新发布设计页时再改。
