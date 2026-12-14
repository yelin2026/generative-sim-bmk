"""Write the L2 / L3 layout variants of the push / sweep BMKs (12-12).

Same poses as L1 (the rule for these batches: a BMK's layouts keep the start positions and swap the assets), so
each variant is its L1 file with the asset block, the names and the port changed.

  python3 tools/mk_variants.py
"""
import pathlib
import re

P = pathlib.Path("projects/push")


def write(name: str, src: str, subs):
    s = (P / src).read_text()
    for a, b in subs:
        if a not in s:
            raise SystemExit(f"{name}: pattern not found: {a[:70]!r}")
        s = s.replace(a, b)
    s = re.sub(r"^name: \w+$", f"name: {name}", s, flags=re.M)
    s = re.sub(r'out: "\{assets_root\}/bmkgen_out/20261211_push/\w+"',
               f'out: "{{assets_root}}/bmkgen_out/20261211_push/{name}"', s)
    (P / f"{name}.yaml").write_text(s)
    print("wrote", name)


# ---------------------------------------------------------------- PSH-1 L3: toy road T junction + document packet
write("psh1_l3", "psh1_l1.yaml", [
    ('- {id: t_red, path: "{assets_root}/objects/push_sweep/t_red/asset.usda", keep_colliders: true}',
     '# SimReady 玩具路 T 形块，厚度 1.3 cm 拉高到 2.6 cm（太薄手指会蹭到桌面）\n'
     '  - {id: t_red, path: "{assets_root}/objects/push_sweep/toy_t/asset.usda", keep_colliders: true}'),
    ('''  # SimReady 办公桌垫 0.60 × 0.26 × 0.004 m（薄片，嵌平在桌面里，固定不动）
  - {id: desk_mat, path: "{assets_root}/simready/rw_scene16_installedassets_manager_desk_mat/asset.usdz",
     provided: {annotation: {category: mat, name_zh: 黑色桌垫, aliases: [desk mat, mat]}}}''',
     '''  # SimReady 文件夹 0.31 × 0.22 × 0.006 m（薄片，嵌平在桌面里，固定不动）
  - {id: desk_mat, path: "{assets_root}/simready/rw_scene16_taskprops_document_packet/asset.usdz",
     provided: {annotation: {category: mat, name_zh: 文件夹, aliases: [document folder, folder]}}}'''),
    ("goal_offset: [0.0, -0.15]   # 垫子中心偏左 15 cm：推 31 cm 就落在垫上（判定按中心在垫内）",
     "goal_offset: [0.0, -0.12]   # 文件夹比桌垫窄"),
    ("accept: {oracle: {port_base: 24020}}", "accept: {oracle: {port_base: 24080}}"),
    ('zh: ["把红色 T 形块推到黑色桌垫上，不要把它拿起来"]', 'zh: ["把玩具路块推到文件夹上，不要把它拿起来"]'),
    ('en: ["Slide the red T block onto the black desk mat. Do not pick it up."]',
     'en: ["Slide the toy road piece onto the document folder. Do not pick it up."]'),
    ('report: {name_zh: "PSH-1 T 形块滑推上垫（L1 红色 T + 黑色桌垫）"}',
     'report: {name_zh: "PSH-1 T 形块滑推上垫（L3 玩具路块 + 文件夹）"}'),
    ("physics: {host: gpu4}", "physics: {host: gpu8b}"),
])

# ---------------------------------------------------------------- TSW-1 L2 / L3: other brooms, pans and debris
SWEEP_ASSETS = '''  # 扫帚原始资产是立着的（长轴 25 cm 在 z 上），tools/push_assets.py 把它躺平烘成 broom_flat
  - {id: broom, path: "{assets_root}/objects/push_sweep/broom_flat/asset.usda", keep_colliders: true}
  - {id: pan, path: "{assets_root}/objects/robodojo/rigid/broom_shovel/robodojo_broom_shovel_00000/Aligned.usda", keep_colliders: true,
     provided: {annotation: {category: container, name_zh: 簸箕, aliases: [dustpan], mass_kg: 1.0,
                             container_inner: {lo: [-0.08, -0.07, 0.0], hi: [0.08, 0.07, 0.07]}}}}
  - {id: chip, path: "{assets_root}/simready/robowild_poker_chip_025/asset.usdz",
     provided: {annotation: {category: other, name_zh: 筹码, aliases: [poker chip, chip]}}}'''

write("tsw1_l2", "tsw1_l1.yaml", [
    (SWEEP_ASSETS,
     '''  # BEHAVIOR 木柄扫帚 0.27 m / 铁皮簸箕 0.29 m（本来就是躺平的）/ 方糖 2 cm
  - {id: broom, path: "{assets_root}/objects/behavior1k_dec/broom/tpyvbt/usd/tpyvbt.usd", keep_colliders: true,
     provided: {annotation: {category: tool, name_zh: 扫帚, aliases: [broom, brush]}}}
  - {id: pan, path: "{assets_root}/objects/behavior1k_dec/dustpan/espzwv/usd/espzwv.usd", keep_colliders: true,
     provided: {annotation: {category: container, name_zh: 簸箕, aliases: [dustpan], mass_kg: 1.0,
                             container_inner: {lo: [-0.09, -0.06, 0.0], hi: [0.09, 0.06, 0.06]}}}}
  - {id: chip, path: "{assets_root}/objects/behavior1k_dec/sugar_cube/xqhxqy/usd/xqhxqy.usd",
     provided: {annotation: {category: other, name_zh: 方糖, aliases: [sugar cube, cube]}}}'''),
    ("accept: {oracle: {port_base: 24030}}", "accept: {oracle: {port_base: 24090}}"),
    ('zh: ["用扫帚把桌上的筹码扫进簸箕里，不要用手去拿筹码"]', 'zh: ["用扫帚把桌上的方糖扫进簸箕里，不要用手去拿方糖"]'),
    ('en: ["Sweep the poker chips on the table into the dustpan with the broom. Do not pick the chips up by hand."]',
     'en: ["Sweep the sugar cubes on the table into the dustpan with the broom. Do not pick the cubes up by hand."]'),
    ('report: {name_zh: "TSW-1 扫进簸箕（L1 黄扫帚 + 黄簸箕 + 筹码）"}',
     'report: {name_zh: "TSW-1 扫进簸箕（L2 木柄扫帚 + 铁簸箕 + 方糖）"}'),
    ("physics: {host: gpu4}", "physics: {host: gpu8b}"),
])

write("tsw1_l3", "tsw1_l1.yaml", [
    (SWEEP_ASSETS,
     '''  # SimReady 白板擦当扫具 + RoboDojo 簸箕 + BEHAVIOR 木骰子 4 cm
  - {id: broom, path: "{assets_root}/simready/real2sim_7b382cae1a8785d9a982f7faddbcfc19/asset.usdz",
     provided: {annotation: {category: tool, name_zh: 白板擦, aliases: [whiteboard eraser, eraser]}}}
  - {id: pan, path: "{assets_root}/objects/robodojo/rigid/broom_shovel/robodojo_broom_shovel_00000/Aligned.usda", keep_colliders: true,
     provided: {annotation: {category: container, name_zh: 簸箕, aliases: [dustpan], mass_kg: 1.0,
                             container_inner: {lo: [-0.08, -0.07, 0.0], hi: [0.08, 0.07, 0.07]}}}}
  - {id: chip, path: "{assets_root}/objects/behavior1k_dec/toy_dice/akguod/usd/akguod.usd",
     provided: {annotation: {category: other, name_zh: 骰子, aliases: [dice, die]}}}'''),
    ("accept: {oracle: {port_base: 24030}}", "accept: {oracle: {port_base: 24100}}"),
    ('zh: ["用扫帚把桌上的筹码扫进簸箕里，不要用手去拿筹码"]', 'zh: ["用白板擦把桌上的骰子扫进簸箕里，不要用手去拿骰子"]'),
    ('en: ["Sweep the poker chips on the table into the dustpan with the broom. Do not pick the chips up by hand."]',
     'en: ["Sweep the dice on the table into the dustpan with the eraser. Do not pick the dice up by hand."]'),
    ('report: {name_zh: "TSW-1 扫进簸箕（L1 黄扫帚 + 黄簸箕 + 筹码）"}',
     'report: {name_zh: "TSW-1 扫进簸箕（L3 白板擦 + 簸箕 + 骰子）"}'),
    ("physics: {host: gpu4}", "physics: {host: gpu8b}"),
])

# ---------------------------------------------------------------- PSH-3 L2 / L3: other set squares
for name, aid, zh, port, title in (("psh3_l2", "tri_xs_wood", "木纹三角尺", 24110, "L2 木纹三角尺"),
                                   ("psh3_l3", "tri_be_xs", "透明三角尺", 24120, "L3 BEHAVIOR 三角尺")):
    write(name, "psh3_l1.yaml", [
        ('  - {id: tri, path: "{assets_root}/objects/push_sweep/tri_xs_green/asset.usda", keep_colliders: true}',
         f'  - {{id: tri, path: "{{assets_root}}/objects/push_sweep/{aid}/asset.usda", keep_colliders: true}}'),
        ("accept: {oracle: {port_base: 24040}}", f"accept: {{oracle: {{port_base: {port}}}}}"),
        ('report: {name_zh: "PSH-3 三角尺推转入角（L1 绿色三角尺 + 三棱尺挡边）"}',
         f'report: {{name_zh: "PSH-3 三角尺推转入角（{title} + 三棱尺挡边）"}}'),
    ])
