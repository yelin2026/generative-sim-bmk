# create_bmk

从仿真资产自动建立并验证机器人操作评测集（BMK）的开发包 `bmkgen`。

- 设计（架构、阶段接口、数据结构、经验规则、待确认问题）：`docs/design.html`
- 阶段：`bmkgen/stages/s0_ingest.py` … `s11_freeze.py`（每个文件的文档字符串即接口约定）
- 经验规则：`bmkgen/rules.py`
- 运行：`tools/run_in_isaac.sh -m bmkgen.cli run projects/kosmo_teahouse.yaml`

状态：骨架与接口（v0.1.0），各阶段待实现。
