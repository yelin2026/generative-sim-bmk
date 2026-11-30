# 开发约定

## 环境和测试

```bash
tools/setup_venv.sh            # .venv（requirements.txt，版本全部钉死）
make test                      # = .venv/bin/python -m pytest -q -p no:cacheprovider bmkgen/tests（约 1 分钟，不需要 GPU / Isaac）
```

- 每次提交前跑全部单元测试，保持全绿。依赖 genie_sim / 资产的测试在没有它们的机器上自动跳过；需要 Isaac 的回归测试只在设了 `BMKGEN_ISAAC_CMD` 时跑（例如 `BMKGEN_ISAAC_CMD=tools/devbox_isaac.sh pytest bmkgen/tests/test_phys_ranges.py -k warmup`）。
- 新增依赖：在工作站 `.venv` 里装好、确认能用后，把 `pip freeze` 里对应的版本写进 `requirements.txt`（bmkgen 直接 import 的放上半部分并注明用途，传递依赖放下半部分）。不要在 `pyproject.toml` 里另写版本。cuRobo 环境的依赖写在 `requirements-curobo.txt`。
- 机器相关的值（主机、路径、容器名、GPU、槽位、凭据位置）不要写进代码：加到 `bmkgen/sitecfg.py` 的 `DEFAULTS` 和 `sites/maxinsights_ws.yaml`（两者由 `test_sitecfg.py` 保持一致），代码里用 `sitecfg.get(...)` / `sitecfg.host(...)` / `sitecfg.path(...)` 读。见 `docs/SITE.md`。
- 仓库里不放任何令牌、密钥、密码；Gemini 用 ADC 文件（站点 `llm.gcp.credentials` 指向它，不进仓库）。
- 实验不用 Claude 令牌（项目 `llm.backend: gemini` 或 `off`）。

## 经验规则（`bmkgen/rules.py`）

- 所有阈值、默认值都放在 `rules.py`，不要写在阶段文件里。
- 每个常量的注释写明它来自哪次事故或测量（日期、任务 / 场景、现象、数值），例如：
  `MIN_HINGE_STATIC_FRICTION_NM = 1.5   # hinge static friction 0.654 N*m let the microwave door drift open 4-9 deg on a slightly tilted counter`
- 阶段的缓存键只包含它引用的那些规则常量的值，改一个常量只重跑引用它的阶段；`python -m bmkgen.cli regress <项目>` 重跑受影响的阶段并和基线比较。
- 改阈值前后的对比（成功率、受影响的 layout 数）写进提交信息或 `docs/USAGE.md` 对应条目。

## 阶段代码和缓存

- 阶段 `bmkgen/stages/sN_*.py` 的文档字符串就是接口约定（输入、输出、跳过条件）。
- 阶段哈希 = 阶段文件 + 它（传递地）import 的包内模块 + 用到的规则值 + 项目里的相关字段 + 上游产物。改了一个被 s5 import 的模块，s5 及下游都会重跑；纯搬运 / 编排模块放进 `pipeline._NOT_INPUTS`。
- 只改了搬运层、产物确实不变时，用 `python -m bmkgen.cli state adopt <项目> <阶段...>` 接受现有产物（会掩盖真实变化，慎用）。

## 提交

- 多个窗口 / 多人同时在一个仓库里工作：只 `git add` 自己改的文件（不要 `git add -A` / `git commit -a`），提交前 `git status` 和 `git diff --cached` 看一遍。
- 较大的改动用自己的 worktree 和分支（`git worktree add ../generative-sim-bmk_<名> -b <分支> <基线>`），做完由负责人合并；不要在别人的 worktree 里改文件。
- 批量（`p110_batch` / `accept`）只取已提交的代码（`git archive HEAD`），要带上未提交的改动用 `--patch-dir`。
- 提交信息说清改了什么、为什么、怎么验证的（测试、仿真回合数和结果）。
