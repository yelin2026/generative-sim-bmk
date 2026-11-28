# 下一步（2026-11-27 16:00 交接）

## 正在无人值守运行
- 当时的 `tools/accept_unattended.sh projects/kosmo_teahouse.yaml`（SLOTS=3；该脚本已删除，现在用 `python -m bmkgen.cli accept projects/kosmo_teahouse.yaml --slots 3 --detach`），16:11 启动（代码 acfabf7；前两次启动因 s1b、s5 重跑被我停掉）。
- 日志和汇总：`<out>/accept_unattended/20261127_161132/{run.log,summary.txt}`，out = `/home/yelin/codes/genie_sim_assets/bmkgen_out/kosmo_teahouse_g2m`。
- P110 进度：`.venv/bin/python tools/p110_batch.py status <out>/p110_accept.yaml`；停止：`... stop <同一个 yaml>`。
- 规模：43 个任务、215 个 layout 的参考解，加每个任务的判定自检（原地不动、开局宣布完成、乱挥）。先在工作站重跑 s5（约 1 小时，工作站负载高），再派到 P110（预计 2–4 小时），最后 s10/s11。
- 看结果先读 summary.txt：参考解成功数 / layout 数、≥1 成功的任务数、5/5 的任务数、各任务判定自检。和上一轮（11-26）33/50 比。

## 结果出来后要做
1. 看失败类别（`artifacts/s8_oracle/*/L*_summary.json` 的 failure_tags），留意跌倒比例（不渲染后有一次开局跌倒，未定论）。
2. `bmkgen.cli status` 的 s7–s9 行只反映最后一个批量单元（p110_batch 已知限制）；逐 layout 结果和 s9 report.json 是完整的。
3. 更新 docs/design.html 的进度表并重新发布（artifact EJ7BTfX2gXwqzqmWyujmk7）。

## 批量提速（11-28，常驻 worker + 先探后跑 + `bmkgen.cli accept`）
- 新的无人值守验收：`.venv/bin/python -m bmkgen.cli accept projects/kosmo_teahouse.yaml --detach`（重启后 `--resume --detach`；原来转调它的 `tools/accept_unattended.sh` 已删除）。详见 USAGE.md 1.1。
- 默认 `--probe-max 3`：11-28 批量里 12 个任务有 6 个 L0 参考解失败，其中 5 个别的 layout 成功；只探 1 个会丢掉这些任务。
- mm-dev4 后端（`--host mm-dev4`）：worker 启停已验证，真跑单元还要 s8 把 `BMKGEN_GPU` 传进仿真环境（另一窗口的 devbox 改动）并先把 genie 文件同步到 devbox。

## 未完成的开发
- 轨迹复用已做（`bmkgen/traj_reuse.py`，见 USAGE `oracle.reuse_trajectories`）：对 s10 变体有效（60 % 复用），对不同 layout 基本无效；变体的参考解回合（`oracle.variants`）还没在仿真里跑过。训练变体分层抽检未开始。
- mm-dev4 负载很高时（另一窗口 12 个仿真 + 我的 9 个 + CPU 任务，load 185）Isaac 启动报 `Resource temporarily unavailable` 直接崩（11-28 17:19 七个单元 no_result），原因未查。
- never_grasped 分析（11-28）：所谓“左侧目标”其实是右手卡住的位置，目标在基座 y -0.17..+0.03；这类（4 例）都是 IRM 之前的旧 layout，现在的 layout 里抓取点 y > -0.2 的占 0%，几何上也分不开，所以中线惩罚默认关（layout.irm_midline_w）。另一类（侧向够取，目标在机器人旁边）是接近段把夹爪扫过桌沿：primitives.expand 和 s5 计划检查现在都跳过手腕–夹爪轴离场景 < 3 cm 的分支（rules.APPROACH_AXIS_SCENE_CLEAR_M），按已执行轨迹算会换掉 4 个 never_grasped + 2 个其他失败的分支、成功的 0 个；新分支还没上仿真验证。
- push_then_load、open_articulated 没接 IRM；货架取货在茶水间没有站位（s4 预筛 48/48 筛掉）。
- 按 layout 复用（BMKGEN_REUSE）默认关闭，未端到端验证；打开后 p110_batch 的 `--consolidate` 才能补全 state.json，s9 还缺逐任务复用键。
- review.json 并发写会丢条目（原有问题）。
- mm-dev4 已接成 p110_batch 的第二个后端（`--host p110,mm-dev4`）；BMKGEN_GPU 绑卡仍是未提交的补丁，批量用 `--patch-dir` 带上，合进主线后可去掉。
- 一个进程同时跑多个环境（第 4 步），做商超场景之前。

## 仿真版本（11-28，`bmkgen/sim_version.py`，USAGE 1.3）
- 版本号 = genie 控制相关文件 + G2 机器人文件的内容哈希；s5–s9 的缓存键含它；批量导出已提交的 genie 树到每台仿真机的 `$SIM/genie_sim_versions/<id>`，校验哈希后才跑；验收在版本变化时先跑探测 layout 做回归比较。
- 未做 / 限制：mm-dev4 的机器人 USD 仍读共享目录（只校验，不能挂载替换）；s3（URDF FK 检查）不在版本键里；版本目录不自动清理；回归检查的探测 layout 在整批里会再跑一次；主机复刻一致性检查用的是工作站容器里的 genie 工作区，不是导出的版本目录。

## 环境
- 工作站→P110 用工作站自己的密钥（限源 IP 58.210.181.235）；Gemini 令牌由工作站每 45 分钟推到 P110，cron 看门狗守护。工作站 ADC 过期需手动 `gcloud auth application-default login --no-launch-browser`。
- P110 只用 GPU 0/2/3/6/7。
