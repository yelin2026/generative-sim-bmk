# 站点配置（本机 / 主机相关的设置）

所有和某台机器有关的值（genie_sim 和资产在哪、Isaac 容器、远程仿真主机、GPU 白名单、槽位、cuRobo 环境、大模型凭据）集中在一个站点文件里，代码通过 `bmkgen/sitecfg.py` 读取。

## 查找顺序

1. 环境变量 `BMKGEN_SITE`（YAML 文件；相对路径按仓库根解析，例如 `sites/maxinsights_ws.yaml`）
2. `~/.config/bmkgen/site.yaml`
3. 都没有：用 `bmkgen/sitecfg.py` 里的内置默认值 = MaxInsights 工作站当前的值（和 `sites/maxinsights_ws.yaml` 相同，`test_sitecfg.py` 保证两者一致），所以工作站上不放站点文件时行为和以前完全一样。

站点文件按键深合并到默认值上（字典逐键合并，列表和标量整体替换），只需写和默认不同的键；`hosts: {p110: null}` 删除一个继承来的主机。字符串里可以用 `{home}`、`{genie_sim}`、`{assets_root}`，主机条目里还可以用 `{sim_root}`；开头的 `~` 会展开。

```bash
python -m bmkgen.sitecfg show        # 用的是哪个文件、合并后的值
python -m bmkgen.sitecfg check [-s]  # 路径是否存在、容器是否在跑、ADC 文件、(-s) 各主机 ssh 是否可达
python -m bmkgen.sitecfg env         # 给 tools/*.sh 用的 export（tools/site_env.sh 会自动调用）
python -m bmkgen.sitecfg get hosts.p110.gpus
```

shell 脚本（`tools/run_in_isaac.sh`、`devbox_isaac.sh`、`devbox_run.sh`）在开头 source `tools/site_env.sh`：有站点文件时把站点值导出成脚本原本就读的环境变量（`BMKGEN_CONTAINER`、`BMKGEN_CONTAINER_USER`、`BMKGEN_SIM`、`BMKGEN_P110`、`BMKGEN_MMDEV4`、`BMKGEN_CTR_TO_WS`、`BMKGEN_GENIE_SIM`），已经设置的环境变量优先；没有站点文件时什么都不做。

站点文件不是阶段输入：改站点 YAML 不会让任何阶段重跑（阶段哈希只算 `bmkgen/` 下的 `.py`）。

## 键

| 键 | 含义 | 工作站的值 |
|---|---|---|
| `paths.genie_sim` | genie_sim checkout（容器里 `/workspace`） | `/home/yelin/codes/genie_sim` |
| `paths.assets_root` | genie_sim 资产根（容器里 `/geniesim_assets`）；s1b 远程用它定位输出目录 | `/home/yelin/codes/genie_sim_assets` |
| `paths.bmk_repo` | maxinsights_sim_self 仓库 | `/home/yelin/codes/maxinsights_sim_self` |
| `paths.bmk_mirror` | 容器里运行的 bmk 副本 | `{genie_sim}/output/maxinsights_sim_self` |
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
| `hosts.<名>.path_map` / `isaac_path_map` | 本机路径 → 远程镜像目录 / 远程容器路径 | 见 `sites/maxinsights_ws.yaml` |
| `hosts.<名>.gpus` / `forbidden_gpus` | 可用 GPU / 绝不能用的 GPU | p110 `[0,2,3,6,7]` / `[1,4,5]`，mm-dev4 `[0,1,2,3]` / `[]` |
| `hosts.<名>.slots_per_gpu` | 每卡默认槽位 | p110 1，mm-dev4 3 |
| `hosts.<名>.s5_workers` / `s5_verify_procs` | s5 远程采样进程数 / genie 复核进程数 | mm-dev4 64 / 48 |

## 已替换（第一阶段，分支 handover）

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

注意：`s5_remote.py` 在 s5 的代码闭包里（`s5_layout` 里 `from .. import s5_remote`），改它会让 s5 及下游的阶段哈希变化。另一窗口对 `primitives.py`（也在 s5 闭包里）的抓取修复同样会让 s5 重跑，所以合并时一起处理；如果只想保留现有 s5 产物，见下面第 1 条。

## 第二阶段清单（这些文件正被别的窗口修改，本阶段没动）

1. `bmkgen/pipeline.py:134` `_NOT_INPUTS` 加上 `"s5_remote.py"`、`"sitecfg.py"`（和已在里面的 `s1b_remote.py` 一样是搬运层，远程结果按设计等于本地）。合并后对没有真实变化的阶段跑一次 `python -m bmkgen.cli state adopt <项目> s5_layout ...`。
2. `bmkgen/pipeline.py:51-79` `Project.load`：项目文件里展开 `{genie_sim}`、`{assets_root}`、`{bmk_repo}`、`{bmk_mirror}`（取站点值），`path_map` 缺省用 `sitecfg.container_path_map()`，`external` 缺省用站点 `paths`。展开后的值和现在一样时阶段哈希不变（哈希用的是展开后的 `raw`）。之后把下面的项目 / 夹具文件改成变量。
3. `projects/kosmo_teahouse.yaml:5-40`（20 处 `/home/yelin/...`）→ `{assets_root}` / `{genie_sim}` / `{bmk_repo}`；依赖第 2 条。
4. `bmkgen/tests/fixtures/g2m_orange/project.yaml:7-33`、`fixtures/g2m_orange/make_fixture.py:27, 48, 50`、`fixtures/g2m_orange/artifacts/{s1_annotate/orange.json:3-4, s2_scene/scene_meta.json:3, s3_robot/robot_card.json:3}` → 同上（JSON 夹具由 make_fixture 重新生成）。
5. `tools/p110_run.sh`：
   - `:25, 46` `BMKGEN_P110` 默认 `root@47.85.126.110` → `hosts.p110.ssh`（`site_env.sh` 已导出 `BMKGEN_P110`，只差在开头 source 它）
   - `:46` `SIM=/mnt/data/yelin/sim`、`RPY=/mnt/data/conda/bin/python3.10` → `hosts.p110.sim_root` / `host_python`
   - `:47` `CHOWN=1234:1234`、`DEF_GPUS="0 2 3 6 7"` → `hosts.p110.chown` / `gpus`
   - `:53-54` mm-dev4 的 `SIM`、`RPY`、`DEF_GPUS="0 1 2 3"` → `hosts.mm-dev4.*`
   - `:49, 55` `CTR_TO_P110`（容器挂载点 → 远程目录）→ 由 `sim_root` + `path_map` 推出
   - `:58` `ROOTFS=/mnt/data/yelin/geniesim4/rootfs` → `hosts.p110.rootfs`
   - `:67` `case $g in 1|4|5`（别人的 GPU）→ `hosts.p110.forbidden_gpus`
   - `:72` `CTR_TO_WS` 默认 → 已由 `site_env.sh` 导出 `BMKGEN_CTR_TO_WS`
   - `:160, 493` `/mnt/data/yelin/geniesim4/config.json` → `hosts.p110.image_config`
   - `:44-56` 主机列表 `p110 | mm-dev4` 写死 → 按 `hosts.<名>.kind` 分支，任意主机名
6. `tools/p110_batch.py`：
   - `:90` `DEFAULT_GPUS`、`:93` `DEFAULT_HOST_SLOTS` → `hosts.<名>.gpus` / `slots_per_gpu`
   - `:1172-1177` 主机名校验和 `"0 1 2 3"` → 站点 `hosts`
   - `:1197` “GPUs 1, 4, 5 of P110” → `hosts.p110.forbidden_gpus`
   - `:5-8` 文档里的 `cd /home/yelin/codes/create_bmk`、`.venv/bin/python` → `<repo>`
7. `bmkgen/accept.py:256` `--host` 默认 `p110` → 站点里第一个 `kind` 为 ctr 的主机，或新增站点键 `accept_host`；没有远程主机时 `accept` 应能走本机容器。
8. `bmkgen/stages/s3_robot.py:335` 容器名默认 `"geniesim4"` → `sitecfg.get("container.name")`（项目 `isaac.container` 仍优先）。s3 是阶段文件，改它会让 s3 及全部下游重跑，建议和其他 s3 改动一起做，或改完 adopt。
9. `bmkgen/gpu_reach.py:2, 26`（只是文档里的 cuRobo venv 路径）→ 写成 `site paths.curobo_python`；gpu_reach 在 s5 闭包里，同第 8 条的考虑。
10. `tools/devbox_run.sh:14` `P110_GPUS` 默认 `"0 1 2 3"` → `hosts.mm-dev4.gpus`（和 p110_batch 一起改，避免两处默认不一致）。
11. 文档：`docs/design.html:56`（已发布的设计页，重新发布时改）、`docs/NEXT.md:5, 31`（交接记录里的输出目录和工作站出口 IP）。`docs/USAGE.md:8`、`tools/accept_unattended.sh:4`、`tools/bench_reach.py:17` 第一阶段已改。
