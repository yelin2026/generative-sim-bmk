"""sr33: project yamls for the original 33-task table (run on the WS in the create_bmk worktree)."""
import subprocess
from pathlib import Path

ROOT = Path("projects/sr33")
tpl = open("projects/simready_hotel_coke.yaml").read()
ROBOT = "robot:" + tpl.split("robot:", 1)[1].split("tasks:", 1)[0]
A = "{assets_root}/simready"
O = A + "/objects"
R = O + "/real2sim"
U = O + "/usdcraft/261125"
K = O + "/kosmo/kosmo_5_tea_room_20261125_1/display"
SC = {"meet": "kosmo/5_meeting_room", "tea": "kosmo/kosmo_5_tea_room_20261125_1", "wh": "nvidia/warehouse_workcell_001",
      "hall": "qiyu/8_office_hallway", "lobby": "real2sim/real2sim_3661b2fc1810463097fc1cd329c9887f",
      "laundry": "real2sim/real2sim_4e4b1f132b427c2f1333ec04c126887f", "m8": "real2sim/real2sim_7f3c995f49474c7da9655813392612e1",
      "gym": "real2sim/real2sim_d5c8c802f333d2a79a802a2ac4a5e528", "room": "real2sim/real2sim_f2b7e02130594369a6872b74d59cae57",
      "store": "real2sim/real2sim_fdc99e84f730e368670a552b61dc0b0b", "dining": "robowild/dining_room_001"}
LOCAL = "/home/yelin/codes/genie_sim_assets/simready/scenes/"
DIN = A + "/scenes/" + SC["dining"] + "/objects"
PERSON = ('{id: person, path: "{assets_root}/objects/bmkgen_human/mannequin_receive_right/receiving.usda",\n'
          '     pose: {from: "{assets_root}/objects/behavior1k_dec/mannequin/nphsfp/usd/standing.usda", kind: receive, side: right},\n'
          '     provided: {annotation: {category: person, name_zh: 顾客, aliases: [person, customer]}, physics: {verified: true}}}')
TOWEL = ('{id: towel, path: "{assets_root}/objects/bmkgen_cloth/towel_blue/proxy.usda",\n'
         '     cloth: {usd: "{assets_root}/objects/bmkgen_cloth/towel_blue/cloth.usda"},\n'
         '     provided: {annotation: {category: towel, name_zh: 毛巾, aliases: [towel]},\n'
         '                physics: {params: {mass_kg: 0.05, static_friction: 0.8, dynamic_friction: 0.6}}}}')


def hide(scene, tag, prims):
    if prims:
        subprocess.run([".venv/bin/python", "tools/sr33_hide.py", LOCAL + SC[scene], tag] + prims, check=True)
        return f"bmk_{tag}"
    return "bmk"


def proj(name, scene, assets, tasks=None, host="gpu8b", port=24000, title="", hidden=(), tag=None, robot_extra="",
         tasks_raw=None, layout_extra="", scene_extra="", n_try=3000):
    v = hide(scene, tag or name.split("_", 1)[1], list(hidden))
    sc = f"{A}/scenes/{SC[scene]}"
    al = []
    for a in assets:
        if a.startswith("{"):
            al.append("  - " + a)
        else:
            i, p = a.split("=", 1)
            al.append(f'  - {{id: {i}, path: "{p}"}}')
    if tasks_raw is None:
        tasks_raw = "  templates: []\n  require_mobile_share: 0.0\n  capability:\n" + "\n".join("    - " + t for t in tasks) + "\n"
    y = f"""# sr33 ({title}): SimReady internal assets (http://192.168.30.56:8796, 12-09), G2, 1 layout per task
name: {name}
out: "{{assets_root}}/bmkgen_out/20261209_sr33/{name}"
path_map:
  - ["{{assets_root}}", /geniesim_assets]
  - ["{{genie_sim}}", /workspace]
scene:
  usd: "{sc}/{v}/scene.usda"
  genie_scene_dir: simready/scenes/{SC[scene]}/{v}/genie_g2
  genie_scene_usd: simready/scenes/{SC[scene]}/{v}/genie_g2/background.usda
  sim_support: false
  freeze_props: true
  flat_supports: true
{scene_extra}assets:
{chr(10).join(al)}
{ROBOT}{robot_extra}tasks:
{tasks_raw}layout: {{host: {host}, per_task: 1, min_layouts: 1, n_try: {n_try}{layout_extra}}}
physics: {{host: {host}}}
accept: {{oracle: {{port_base: {port}}}}}
llm: {{enabled: true, backend: gemini, model: gemini-4-argon, fallback_models: [gemini-4-hydrogen], effort: high}}
isaac:
  cmd: tools/run_in_isaac.sh
external:
  bmk_repo: "{{bmk_repo}}"
  bmk_mirror: "{{bmk_mirror}}"
  genie_sim: "{{genie_sim}}"
report: {{name_zh: "{title}"}}
"""
    (ROOT / f"{name}.yaml").write_text(y)


def t(i, tmpl, src, bind, zh, en, name_zh, dst=None):
    d = f", dst: {dst}" if dst else ""
    return f'{{id: {i}, template: {tmpl}, src: {src}{d}, bind: {bind}, name_zh: "{name_zh}", zh: ["{zh}"], en: ["{en}"]}}'


def art(name, scene, aid, path, zh, en, title, host, port, arm="left", prov="", hidden=(), tag=None, lx="", joint=None):
    sc = SC[scene]
    tr = (f'  templates: [open_articulated]\n  require_mobile_share: 0.0\n  force_mobile: true\n  max_tasks: 1\n'
          f'  name_zh: "{title}"\n  zh: ["{zh}"]\n  en: ["{en}"]\n' + (f'  art_joint: {joint}\n' if joint else ''))
    proj(name, scene, [f'{{id: {aid}, path: "{path}"{prov}}}'], tasks_raw=tr, host=host, port=port, title=title,
         robot_extra=f"  arm: {arm}\n", layout_extra=", art_in_place: true" + lx, hidden=hidden, tag=tag)


LIQ_ROBOT = "  physics_step: 120           # PBD fluid (GPU dynamics) needs a finer step than the G2m default 60 Hz\n"
CLOTH_ROBOT = ("  init_state: {body_state: [-0.6981123166979405, 1.3523379066598955, -0.45, 0.0, 0.0]}   # waist leant forward (top-down towel reach)\n"
               "  posture: false\n")

# ---------------------------------------------------------------- hotel room (ART-1, HRI-1, FRC-1)
# 12-09: the hotel room is too tight for the G2 (counters <= 0.4 m2, 2-15 stances; the 43 x 39 cm mini fridge does not
# fit on them). User: put the mini fridge on the water bar -> hallway pantry counter S03 (2.5 m2, 34 stances), the
# tissue push there too; the handover needs open floor for the person -> hotel lobby (S04). The room keeps GRS-7.
# ART-1 mini fridge dropped 12-09 (user): no handle geometry (plain door slab; the 'handle' was the inner bottle ledge)
proj("sr33_hall_frc", "hall", [f"tissue={R}/real2sim_f3779b9f030d1d6848f69fc0d05107c9/asset.usda"],
     [t("frc1_push_tissue", "nph_push_slide", "S03", "{obj: tissue, push_m: 0.18}", "不要拿起来，把纸巾盒推到标记的位置",
        "Without picking it up, push the tissue box to the marked spot.", "FRC-1 办公走廊：推纸巾盒到标记处")],
     host="gpu8b", port=24150, title="FRC-1 办公走廊 推纸巾盒")
# 12-09: lobby S04 reach 0/1500 (the person has no open floor next to the table) -> dining table S01 (open floor round it)
# 12-09 21:00: dining S01 grasp IK 0/1353 -> hallway counter, the person in the corridor
# sr33_hall_hri1: removed 12-10 (see the replacement below)
proj("sr33_room_cap", "room", [f'{{id: iron, path: "{R}/real2sim_385b44c65b4986b8b6240c04014e560e/asset.usda", rigid: true}}'],
     [t("grs7_iron", "pick_lift", "S06", "{obj: iron}", "把台面上的熨斗拿起来", "Pick up the iron from the counter.",
        "GRS-7 酒店客房：拿起熨斗")],
     host="gpu4", port=24100, title="GRS-7 酒店客房 拿熨斗")
# ---------------------------------------------------------------- office hallway (ART-2, GRS-1, LIQ-1)
# ART-2 hallway fridge dropped 12-09 (user): the door has no handle geometry (only the skin + door racks)
proj("sr33_hall_grs", "hall", [f"milk={R}/real2sim_0caa94e752b24f5daaa2369a3e01a126/asset.usda",
                              f"pepsi={R}/real2sim_2eae73447cfb4bc498f940169de88a25/asset.usda"],
     [t("grs1_milk", "pick_lift", "S03", "{obj: milk, distractors: [pepsi]}", "把台面上的鲜牛奶拿起来",
        "Pick up the carton of fresh milk from the counter.", "GRS-1 办公走廊：拿起鲜牛奶")],
     host="gpu8b", port=24300, title="GRS-1 办公走廊 拿起鲜牛奶")
# 12-09: the small white cup is graspable only by its handle (body 8.7 cm > G2 9 cm - margin): receiver only.
# LIQ-1 = pour the smoky glass (also LIQ-3's carry glass) into the small white cup, on the hallway's small table S02
GL = R + "/real2sim_1a695864fd71415ea469effeac11c272/generated"
proj("sr33_hall_liq", "hall", [f'{{id: glass_water, path: "{GL}/asset_fluid.usda", keep_colliders: true, '
                              f'provided: {{annotation: {{category: cup, name_zh: 烟色玻璃杯, aliases: [glass of water, smoky glass]}}}}}}',
                              f'{{id: white_cup, path: "{U}/revo_small_white_cup/small_white_cup_fluid.usda", keep_colliders: true, '
                              f'provided: {{annotation: {{category: cup, name_zh: 小白杯, aliases: [small white cup]}}}}}}'],
     tasks_raw=(f'  templates: [pour]\n  require_mobile_share: 0.0\n  max_tasks: 1\n  pour:\n'
                f'    template: "{GL}/asset_fluid_tpl.usda"\n'
                f'    sources: [glass_water]\n    receivers: [white_cup]\n    surfaces: [S03, S02]\n    min_in: 0.6\n    max_spill: 0.15\n'
                f'    grasp: body\n    put_back: false\n    name_zh: "LIQ-1 办公走廊：玻璃杯的水倒进小白杯"\n'
                f'    zh: ["把玻璃杯里的水倒进小白杯里"]\n    en: ["Pour the water from the glass into the small white cup."]\n'),
     host="gpu8b", port=24400, title="LIQ-1 办公走廊 倒水", robot_extra=LIQ_ROBOT)
# ---------------------------------------------------------------- 8th floor meeting room (FINE-1, CNT-1, HRI-2)
proj("sr33_m8_cap", "m8", [f"marker={R}/real2sim_34d15c7db1cbd3df7029cf084f8678b8/asset_upright.usda",
                          f"organizer={R}/real2sim_3ba4b796f341c2db3b9e2141adfb6e95/asset.usda",
                          f"tangerine={R}/real2sim_91d548b296976d13850d7927fd2b3d2b/asset.usda",
                          f"remote_round={R}/real2sim_0dba4d560e849d3bd607f162bf2323a1/asset.usda",
                          f"remote_black={R}/real2sim_e9a60cdafff44f2ba3373910e68d6c72/asset.usda",
                          f"eraser_black={R}/real2sim_edef2561f647bd02f2752aea3a055a49/asset.usda",
                          f"eraser_green={R}/real2sim_7b382cae1a8785d9a982f7faddbcfc19/asset.usda",
                          f"cutter={R}/real2sim_c95b39648f14f34017053f0afc42de05/asset.usda",
                          f"dongle={R}/real2sim_53793f190723a83c1790e904ba857ef0/asset.usda"],
     [t("grs5_eraser", "pick_lift", "S03", "{obj: eraser_black}", "把桌上的黑色白板擦拿起来",
        "Pick up the black whiteboard eraser from the table.", "GRS-5 8楼会议室：拿起黑色白板擦"),
      t("grs6_cutter", "pick_lift", "S03", "{obj: cutter}", "把桌上的蓝色美工刀拿起来",
        "Pick up the blue utility knife from the table.", "GRS-6 8楼会议室：拿起美工刀"),
      t("plc8_eraser_green", "place_move", "S03", "{obj: eraser_green}", "把绿边白板擦挪到桌上标记的位置",
        "Move the green-edged whiteboard eraser to the marked spot on the table.", "PLC-8 8楼会议室：绿边白板擦放到标记处", dst="S03"),
      t("plc9_dongle", "place_move", "S03", "{obj: dongle}", "把黑色投屏器挪到桌上标记的位置",
        "Move the black screen-casting dongle to the marked spot on the table.", "PLC-9 8楼会议室：投屏器放到标记处", dst="S03"),
      t("fine1_marker_organizer", "place_in_upright", "S03", "{objs: [marker], container: organizer}", "把黑帽白板笔竖着插进分格收纳盒里",
        "Put the black-cap marker upright into the compartment organizer.", "FINE-1 8楼会议室：白板笔竖插收纳盒"),
      t("cnt1_tangerines", "rep_count_report", "S03", "{count_obj: tangerine, count: [2, 4], objs: []}", "桌上有几个小橘子？",
        "How many tangerines are on the table?", "CNT-1 8楼会议室：数小橘子"),
      t("hri2_ambiguous_remote", "lng_ambiguous", "S03", '{objs: [remote_round, remote_black], clarify_text: "您要哪一个遥控器？"}',
        "把遥控器拿给我", "Bring me the remote control.", "HRI-2 8楼会议室：两个遥控器，先问清楚")],
     host="gpu8b", port=24500, title="sr33 8楼会议室 白板擦/美工刀/投屏器/插笔/数橘子/问遥控器", scene_extra="  min_walkable_m2: 0.6\n", hidden=["Object_09", "Object_13", "Object_07", "Object_15", "Object_03", "Object_04", "Object_16", "Object_14"], tag="cap")
# 12-09: 8F room S03 has too few stances for these 4 (0/4 layouts each) -> same 8F assets on the hotel lobby S05 (20 stances)
proj("sr33_lobby_m8x", "lobby", [f"marker={R}/real2sim_34d15c7db1cbd3df7029cf084f8678b8/asset_upright.usda",
                               f"organizer={R}/real2sim_3ba4b796f341c2db3b9e2141adfb6e95/asset.usda",
                               f"remote_round={R}/real2sim_0dba4d560e849d3bd607f162bf2323a1/asset.usda",
                               f"remote_black={R}/real2sim_e9a60cdafff44f2ba3373910e68d6c72/asset.usda",
                               f"eraser_green={R}/real2sim_7b382cae1a8785d9a982f7faddbcfc19/asset.usda",
                               f"dongle={R}/real2sim_53793f190723a83c1790e904ba857ef0/asset.usda"],
     [t("plc8_eraser_green", "place_move", "S05", "{obj: eraser_green}", "把绿边白板擦挪到桌上标记的位置",
        "Move the green-edged whiteboard eraser to the marked spot on the table.", "PLC-8 酒店大厅：绿边白板擦放到标记处", dst="S05"),
      t("plc9_dongle", "place_move", "S05", "{obj: dongle}", "把黑色投屏器挪到桌上标记的位置",
        "Move the black screen-casting dongle to the marked spot on the table.", "PLC-9 酒店大厅：投屏器放到标记处", dst="S05"),
      t("fine1_marker_organizer", "place_in_upright", "S05", "{objs: [marker], container: organizer}", "把黑帽白板笔竖着插进分格收纳盒里",
        "Put the black-cap marker upright into the compartment organizer.", "FINE-1 酒店大厅：白板笔竖插收纳盒"),
      t("hri2_ambiguous_remote", "lng_ambiguous", "S05", '{objs: [remote_round, remote_black], clarify_text: "您要哪一个遥控器？"}',
        "把遥控器拿给我", "Bring me the remote control.", "HRI-2 酒店大厅：两个遥控器，先问清楚")],
     host="gpu8b", port=25960, title="sr33 酒店大厅 白板擦/投屏器/插笔/问遥控器（8楼资产）")
# ---------------------------------------------------------------- tea room (ART-3, PLC-1, SPA-1)
# 12-09: the base cabinet run has 12 hinged doors (knobs), no drawer; its first door sits at the wall end and the
# derived front was -x (no pull prim) -> Bay05 left door, knob + front given (assets[].art_handle, tasks.art_joint)
art("sr33_tea_drawer", "tea", "base_cabinets", f"{A}/scenes/{SC['tea']}/objects/real2sim_9297ed64317d755f3959e290d8cb41fe/asset.usda",
    "打开地柜的柜门", "Open a door of the base cabinet.", "ART-3 茶水与展示区：打开地柜柜门", "gpu8b", 24600, arm="right",
    prov=", art_handle: {handle: [4.028, -0.012, 0.741], front: [0.0, -1.0], sweep: {hinge: [3.61, -0.012], width: 0.45}}",
    joint="Bay05_Left", lx=", robust_perturb_deg: 10, door_handle_x: [0.65, 0.80]")   # sweep: the bay's door, not the 5.4 m run; the run never turns 30 deg
proj("sr33_tea_cap", "tea", [f"kraft_box={O}/kosmo/kosmo_5_tea_room_20261125_1/display/KraftBox/asset.usda",
                            f"white_box={O}/kosmo/kosmo_5_tea_room_20261125_1/display/WhiteBox/asset.usda",
                            f"aruco_cube={O}/usdcraft/261125/aruco_cube_1x1x1_56/aruco_cube_1x1x1_56.usd",
                            f"blue_info={K}/BlueInfo/asset.usda", f"catalogue={K}/Catalogue/asset.usda",
                            f"price_blue={K}/PriceBlue/asset.usda", f"price_kraft={K}/PriceKraft/asset.usda",
                            f"price_white={K}/PriceWhite/asset.usda"],
     # 12-10 user: flat display items never grasped (GRS-4 QR sign, PLC-4 catalogue sign, PLC-1 kraft box) -> assets
     # dropped, no BMK; PLC-5/6/7 price tags moved to sr33_meet_price
     [t("spa1_cube_on_box", "phy_stack", "S03", "{objs: [aruco_cube], container: white_box}", "把小方块放到白色盒子的上面",
        "Put the small cube on top of the white box.", "SPA-1 茶水与展示区：方块放到白盒上面")],
     host="gpu8b", port=24700, title="sr33 茶水区 展示牌/价签/牛皮纸盒/方块叠放",
     hidden=["BlueInfo", "Catalogue", "PriceBlue", "PriceKraft", "PriceWhite"], tag="cap")
# tea-room chiller dropped 12-09 (user): no protruding handle (5 mm lip under the door edge)
# ---------------------------------------------------------------- storeroom 2 (GRS-2, SPA-2, CNT-2)
# 12-09: the price tags in sr33_tea_cap found no IRM stance (1322-1498 of 1500) -> own project, random stances + IK check
# 12-09 21:50: storeroom 2 is too cramped (S07 0 stances, S09 2, deep shelf S11 no reachable front goal)
proj("sr33_dining_store", "dining", [f"sprite={R}/real2sim_250924c628a04bf59e77a87e3c4a1b58/asset.usda"],
     [t("cnt2_sprite", "rep_count_report", "S01", "{count_obj: sprite, count: [2, 4], objs: []}", "这里有几罐雪碧？",
        "How many cans of Sprite are here?", "CNT-2 四人餐厅：数雪碧罐")],
     host="gpu4", port=24800, title="sr33 四人餐厅 数雪碧（库房2资产）", layout_extra=", irm: false")
# 12-09 22:00: GRS-2 on the 0.93 m dining table: IK 1499/1500 (hand into the basket at ~1.2 m) -> lobby table S05 (0.75 m, 20 stances)
# sr33_lobby_grs2: removed 12-10 (see the replacement below)
proj("sr33_lobby_spa2", "lobby", [f"coke={R}/real2sim_52c006b9514a11782bf00c2f0bde0f68/asset.usda"],
     [t("spa2_pull_front_coke", "pull_front", "S08", "{obj: coke}", "把货架这一层里面的可乐拿到这一层的最前面",
        "Bring the Coke from the back of this shelf layer to its front edge.", "SPA-2 酒店大厅：可乐从货架深处拉到前沿", dst="S08")],
     host="gpu8b", port=24850, title="SPA-2 酒店大厅 可乐拉到前沿", layout_extra=", shelf_headroom_m: 0.85")
# LIQ-3: storeroom 2 had no IRM stance at S07 -> hallway pantry counter S03 -> side table S01
proj("sr33_hall_liq3", "hall", [f'{{id: glass_water, path: "{GL}/asset_fluid.usda", keep_colliders: true, '
                                f'provided: {{annotation: {{category: cup, name_zh: 烟色玻璃杯, aliases: [glass of water, smoky glass]}}}}}}'],
     [t("liq3_carry_glass", "liq_carry", "S03",
        f'{{obj: glass_water, fluid: {{template: "{GL}/asset_fluid_tpl.usda", max_spill: 0.15}}}}',
        "把这杯水端到另一张桌子上放下，别洒出来", "Carry the glass of water to the other table and put it down without spilling.",
        "LIQ-3 办公走廊：端一杯水不洒", dst="S01")],
     host="gpu4", port=25900, title="LIQ-3 端水", robot_extra=LIQ_ROBOT, tag="liq", layout_extra=", irm: false")
# 12-09 21:50: tea tables S06 / S07 had no goal spot (1214-1245 of 1500) -> dining table; PLC-6 table to table in the hallway
# sr33_dining_price: removed 12-10 (see the replacement below)
# sr33_hall_price: removed 12-10 (see the replacement below)
# ---------------------------------------------------------------- warehouse workcell (NAV-1, FRC-2, SPA-3)
proj("sr33_wh_cap", "wh", [f"beer={R}/real2sim_1e9c7af50f674a17b8db11151c656068/asset.usda",
                          f"stool={R}/real2sim_907a48d6594fe56185508402e6d10cb0/asset.usda",
                          f"belvita={R}/real2sim_9b2a3b3714344859a76ecdae08cc706e/asset.usda",
                          f"milkduds={R}/real2sim_617cc30a85a54299b65434e48b5f8abe/asset.usda",
                          f"pudding={R}/real2sim_6a7d28a757dc44bca3f9bec5df386c6a/asset.usda"],
     [t("nav1_avoid_stool", "nav_avoid", "S01", "{landmark: beer, obstacles: [stool], start_m: [2.0, 4.0]}",
        "走到工作台前，面朝台上的啤酒罐停下；路上有凳子，别碰到", "Go to the workbench and stop facing the beer can; there is a stool in the way, do not touch it.",
        "NAV-1 仓储工作站：绕开凳子到工作台"),
      t("frc2_push_contact", "nph_push_contact", "S01", "{obj: belvita, anchor: milkduds, push_m: 0.18}",
        "把饼干盒推过去，刚好碰到糖果盒就停，别把糖果盒推动", "Push the biscuit box until it just touches the candy box, without moving the candy box.",
        "FRC-2 仓储工作站：推到接触但不推动"),
      t("spa3_pudding_spot", "place_move", "S01", "{obj: pudding}", "把布丁杯挪到台面上标记的位置",
        "Move the pudding cup to the marked spot on the bench.", "SPA-3 仓储工作站：布丁杯放到标记处", dst="S01")],
     host="gpu8b", port=24900, title="sr33 仓储工作站 避障/推接触/放标记")
# ---------------------------------------------------------------- hotel lobby (NAV-2, HRI-3, CNT-3)
proj("sr33_lobby_cap", "lobby", [f"walkers={R}/real2sim_2f7b53725a124b1d8098c0a29616e52d/asset.usda",
                                f"sprite_tea={R}/real2sim_5ce1f88e0dc44bdf9c41d1026b1f5bb9/asset.usda",
                                f"yili_milk={R}/real2sim_8a79ba13f2004f37b37cacfa8078e401/asset.usda",
                                f"coconut={R}/real2sim_8885fc1c28ce47daa9562783bda678b6/asset.usda",
                                f'{{id: tray, path: "{R}/real2sim_d6645b5064bc3a452651e19e7459d115/asset.usda", provided: {{annotation: {{container_inner: {{lo: [-0.14, -0.105, 0.005], hi: [0.14, 0.105, 0.10]}}}}}}}}',
                                f"pepsi_dubai={R}/real2sim_362681142af048d2b5e1af7002d1a9a8/asset.usda"],
     [t("nav2_goto_walkers", "nav_goto", "S03", "{landmark: walkers}", "走到放黄油酥饼盒的那张桌子前，面朝它停下",
        "Go to the table with the box of shortbread and stop facing it.", "NAV-2 酒店大厅：走到放酥饼的桌前"),
      t("hri3_indirect_fizzy", "lng_indirect", "S05", "{objs: [sprite_tea], container: tray, distractors: [yili_milk, coconut]}",
        "我想喝点带气的，帮我放到托盘上", "I'd like something fizzy; put it on the tray for me.", "HRI-3 酒店大厅：想喝带气的→汽水放托盘"),
      t("cnt3_pepsi_dubai", "rep_count_report", "S04", "{count_obj: pepsi_dubai, count: [2, 4], objs: []}",
        "桌上有几罐巧克力饮料？", "How many cans of the chocolate drink are on the table?", "CNT-3 酒店大厅：数巧克力饮料罐")],
     host="gpu4", port=25000, title="sr33 酒店大厅 导航/间接指令/数罐")
# 12-09: S03 has no stance, S05 (cluttered) no free placing sector -> NAV-2 on the S08 shelf, HRI-3 / HRI-2 on S04
# (the failed copies stay in sr33_lobby_cap / sr33_lobby_m8x with 0 layouts: their accepts were already running)
proj("sr33_lobby_b", "lobby", [f"walkers={R}/real2sim_2f7b53725a124b1d8098c0a29616e52d/asset.usda",
                              f"sprite_tea={R}/real2sim_5ce1f88e0dc44bdf9c41d1026b1f5bb9/asset.usda",
                              f"yili_milk={R}/real2sim_8a79ba13f2004f37b37cacfa8078e401/asset.usda",
                              f"coconut={R}/real2sim_8885fc1c28ce47daa9562783bda678b6/asset.usda",
                              f'{{id: tray, path: "{R}/real2sim_d6645b5064bc3a452651e19e7459d115/asset.usda", provided: {{annotation: {{container_inner: {{lo: [-0.14, -0.105, 0.005], hi: [0.14, 0.105, 0.10]}}}}}}}}',
                              f"remote_round={R}/real2sim_0dba4d560e849d3bd607f162bf2323a1/asset.usda",
                              f"remote_black={R}/real2sim_e9a60cdafff44f2ba3373910e68d6c72/asset.usda"],
     [t("nav2_goto_walkers", "nav_goto", "S08", "{landmark: walkers}", "走到放黄油酥饼盒的那个架子前，面朝它停下",
        "Go to the shelf with the box of shortbread and stop facing it.", "NAV-2 酒店大厅：走到放酥饼的架子前"),
      t("hri3_indirect_fizzy", "lng_indirect", "S04", "{objs: [sprite_tea], container: tray, distractors: [yili_milk, coconut]}",
        "我想喝点带气的，帮我放到托盘上", "I'd like something fizzy; put it on the tray for me.", "HRI-3 酒店大厅：想喝带气的→汽水放托盘"),
      t("hri2_ambiguous_remote", "lng_ambiguous", "S04", '{objs: [remote_round, remote_black], clarify_text: "您要哪一个遥控器？"}',
        "把遥控器拿给我", "Bring me the remote control.", "HRI-2 酒店大厅：两个遥控器，先问清楚")],
     host="gpu8b", port=25980, title="sr33 酒店大厅 导航/间接指令/问遥控器")
# 12-09: lobby S04 / S05 are cluttered (no free placing sector for 2-4 items) -> HRI-3 / HRI-2 on the hallway counter
proj("sr33_hall_hri", "hall", [f"sprite_tea={R}/real2sim_5ce1f88e0dc44bdf9c41d1026b1f5bb9/asset.usda",
                              f"yili_milk={R}/real2sim_8a79ba13f2004f37b37cacfa8078e401/asset.usda",
                              f"coconut={R}/real2sim_8885fc1c28ce47daa9562783bda678b6/asset.usda",
                              f'{{id: tray, path: "{R}/real2sim_d6645b5064bc3a452651e19e7459d115/asset.usda", provided: {{annotation: {{container_inner: {{lo: [-0.14, -0.105, 0.005], hi: [0.14, 0.105, 0.10]}}}}}}}}',
                              f"remote_round={R}/real2sim_0dba4d560e849d3bd607f162bf2323a1/asset.usda",
                              f"remote_black={R}/real2sim_e9a60cdafff44f2ba3373910e68d6c72/asset.usda"],
     [t("hri3_indirect_fizzy", "lng_indirect", "S03", "{objs: [sprite_tea], container: tray, distractors: [yili_milk, coconut]}",
        "我想喝点带气的，帮我放到托盘上", "I'd like something fizzy; put it on the tray for me.", "HRI-3 办公走廊：想喝带气的→汽水放托盘"),
      t("hri2_ambiguous_remote", "lng_ambiguous", "S03", '{objs: [remote_round, remote_black], clarify_text: "您要哪一个遥控器？"}',
        "把遥控器拿给我", "Bring me the remote control.", "HRI-2 办公走廊：两个遥控器，先问清楚")],
     host="gpu8b", port=25990, title="sr33 办公走廊 间接指令/问遥控器", n_try=12000)
# 12-09: the hallway counter item sector is too shallow for the 15 cm remote (no free spot 1500/1500) and the black
# remote scan stands on its end -> asset_flat.usda (rotateX 90); HRI-2 on the dining table
proj("sr33_dining_hri2", "dining", [f"remote_round={R}/real2sim_0dba4d560e849d3bd607f162bf2323a1/asset.usda",
                                   f"remote_black={R}/real2sim_e9a60cdafff44f2ba3373910e68d6c72/asset_flat.usda"],
     [t("hri2_ambiguous_remote", "lng_ambiguous", "S01", '{objs: [remote_round, remote_black], clarify_text: "您要哪一个遥控器？"}',
        "把遥控器拿给我", "Bring me the remote control.", "HRI-2 四人餐厅：两个遥控器，先问清楚")],
     host="gpu4", port=25995, title="HRI-2 四人餐厅 问遥控器", layout_extra=", irm: false, zone_r: [0.40, 0.92]")   # long remotes: the 0.49 m stance leaves 0.2 m of table in the default zone
# ---------------------------------------------------------------- hotel gym (NAV-3, FINE-2, GRS-3)
# 12-09: both gym tables stand against the wall (0 / 1 stances): NAV-3 stops on open floor 0.8-1.8 m from the table
# facing it (bind.face_dist); GRS-3 (orange juice) and FINE-2 (battery) -> the dining table (user: 换个地方)
# 12-09: the gym's two tables are too small for the landmark (0.06 / 0.11 m2 free) -> the small lobby table S06 (user: 换个地方)
proj("sr33_lobby_nav3", "lobby", [f"orange2={U}/revo_orange2/orange2.usd"],
     [t("nav3_point_rack", "nav_goto", "S04", "{landmark: orange2}", "走到放着橙子的桌子旁边，面朝它停下",
        "Go to the table with the orange on it and stop facing it.", "NAV-3 酒店大厅：走到放橙子的桌旁")],
     host="gpu8b", port=25100, title="NAV-3 酒店大厅 走到小桌旁")
# 12-09 21:00: dining S01 IK 0/937 (OJ), 0/789 (battery) -> hallway counter (milk pick, 2 pours pass there)
proj("sr33_hall_gym", "hall", [f"battery={O}/real2sim_eval/put_battery/battery_v1/model_simready.usdc",
                                   f"holder={O}/real2sim_eval/put_battery/holder_v4/model_simready.usdc",
                                   f"oj={R}/real2sim_1a47f770de744fa3a4a4212179715061/asset.usda"],
     [t("fine2_battery", "place_in_upright", "S03", "{objs: [battery], container: holder}", "把电池竖着插进电池座",
        "Insert the battery upright into the battery holder.", "FINE-2 办公走廊：电池插进电池座"),
      t("grs3_oj", "pick_lift", "S03", "{obj: oj}", "把桌上的橙汁瓶拿起来", "Pick up the bottle of orange juice from the table.",
        "GRS-3 办公走廊：拿起橙汁")],
     host="gpu4", port=25970, title="sr33 办公走廊 插电池/拿橙汁（健身房资产）",
     layout_extra=", irm: false", n_try=12000)   # 12-09: IRM finds no stance for the 25 cm OJ bottle; random stances + the IK plan check do
# ---------------------------------------------------------------- meeting room (PLC-3, FINE-3, FRC-3)
proj("sr33_meet_cap", "meet", [f"yogurt={R}/real2sim_b4b8f762fbfa7734b1c485922d100f66/asset.usda",
                              f"saucer={U}/revo_saucer/saucer.usd",
                              f"pen_white={R}/real2sim_330a3d7a2ffb43c0a677a37199f23bce/generated/asset.usda",
                              f"paper_cup={R}/real2sim_31d1e7d1350f4d53a5c8ca807b34ada2/asset.usda",
                              f"tissue_box={R}/real2sim_53809b04efefff739dda7630ece61a52/asset.usda"],
     [t("plc3_yogurt_saucer", "place_in", "S03", "{objs: [yogurt], container: saucer}", "把酸奶杯放到白色杯托上",
        "Put the yogurt cup on the white saucer.", "PLC-3 会议室：酸奶杯放到杯托上"),
      t("fine3_pen_cup", "place_in_upright", "S03", "{objs: [pen_white], container: paper_cup}", "把白色笔竖着插进黄色纸杯",
        "Put the white pen upright into the yellow paper cup.", "FINE-3 会议室：白色笔竖插纸杯"),
      t("frc3_bim_tissue", "bim_box_lift", "S03", "{obj: tissue_box}", "用两只手夹住纸巾盒两侧，把它抬起来放到旁边",
        "Hold the tissue box by both sides with both hands, lift it and set it down beside.", "FRC-3 会议室：双手夹抬纸巾盒")],
     host="gpu8b", port=25200, title="sr33 会议室 放杯托/插笔/双手夹抬")
# ---------------------------------------------------------------- dining room (LIQ-2, PLC-2, DFM-3)
# 12-09: dining S01 reach 0/2464 (cup + bowl not both in reach from the table edge) -> hallway counter (LIQ-1 pour 4/4 there)
proj("sr33_hall_liq2", "hall", [f'{{id: dark_cup, path: "{DIN}/robowild_dark_handleless_cup/model_fluid.usda", keep_colliders: true, '
                                  f'provided: {{annotation: {{category: cup, name_zh: 深色杯子, aliases: [dark cup, cup of water]}}}}}}',
                                  f'{{id: bowl, path: "{DIN}/robowild_white_serving_bowl/model_fluid.usda", keep_colliders: true, '
                                  f'provided: {{annotation: {{category: bowl, name_zh: 白色餐碗, aliases: [white bowl, serving bowl]}}}}}}'],
     tasks_raw=(f'  templates: [pour]\n  require_mobile_share: 0.0\n  max_tasks: 1\n  pour:\n'
                f'    template: "{DIN}/robowild_dark_handleless_cup/model_fluid_tpl.usda"\n'
                f'    sources: [dark_cup]\n    receivers: [bowl]\n    surfaces: [S03]\n    min_in: 0.6\n    max_spill: 0.15\n'
                f'    grasp: body\n    put_back: false\n    name_zh: "LIQ-2 办公走廊：深色杯的水倒进白色餐碗"\n'
                f'    zh: ["把深色杯子里的水倒进白色餐碗里"]\n    en: ["Pour the water from the dark cup into the white bowl."]\n'),
     host="gpu4", port=25300, title="LIQ-2 办公走廊 倒水", robot_extra=LIQ_ROBOT)
proj("sr33_dining_plc", "dining", [f"apple={U}/revo_apple/apple.usd", f'{{id: plate, path: "{U}/revo_plate/plate.usd", provided: {{annotation: {{container_inner: {{lo: [-0.10, -0.10, 0.0], hi: [0.10, 0.10, 0.10]}}}}}}}}'],
     [t("plc2_apple_plate", "phy_stack", "S01", "{objs: [apple], container: plate}", "把苹果放到白色圆盘上",
        "Put the apple on the white plate.", "PLC-2 四人餐厅：苹果放到圆盘上")],
     host="gpu4", port=25400, title="PLC-2 四人餐厅 苹果放盘")
# 12-09: the dining table (0.93 m, chairs all round) leaves no stance <= 0.4 m from its edge -> meeting room S03 (0.76 m)
proj("sr33_meet_dfm", "meet", [TOWEL, f"rice_box={R}/real2sim_891254d063e6428ab4025b06b24fc55f/asset.usda"],
     [t("dfm3_cover_box", "dfm_cloth_cover", "S03", "{obj: towel, container: rice_box}", "用毛巾把桌上的保鲜盒盖住",
        "Cover the food container on the table with the towel.", "DFM-3 会议室：毛巾盖住保鲜盒")],
     host="gpu8b", port=25500, title="DFM-3 会议室 毛巾盖盒", robot_extra=CLOTH_ROBOT, layout_extra=", cloth_fwd_max: 0.68")
print("written:", sorted(p.name for p in ROOT.glob("sr33_*.yaml")))

# ---------------------------------------------------------------- 12-09 laundry has no free top (dryers stacked on washers):
# laundry -> washer door (ART-7); DFM-1 -> hotel lobby, DFM-2 + LIQ-3 -> storeroom 2
art("sr33_laundry_washer", "laundry", "washer", f"{A}/scenes/{SC['laundry']}/objects/real2sim_ca49945078927bb1f503d30f9caef561/asset.usda",
    "打开洗衣机的门", "Open the door of the washing machine.", "ART-7 酒店洗衣房：开洗衣机门", "gpu4", 25600)
# 12-09: the lobby tables (<= 0.9 m2 free, stance >= 0.47 m from the edge) fit the towel or the 40 x 35 cm hamper, not
# both -> the dining table (1.86 m2, 63 stances); layout.cloth_fwd_max 0.68 (towel centre ahead, default 0.62)
# sr33_dining_dfm1: removed 12-10 (see the replacement below)
# 12-09: storeroom 2 S05 has no stance (cramped shelves, 0-2 stances except a 1.53 m shelf) -> dining table
proj("sr33_dining_dfm2", "dining", [TOWEL],
     [t("dfm2_fold_towel", "dfm_cloth_fold", "S01", "{obj: towel}", "把铺平的毛巾对折", "Fold the spread-out towel in half.",
        "DFM-2 四人餐厅：毛巾对折")],
     host="gpu8b", port=25800, title="DFM-2 毛巾对折", robot_extra=CLOTH_ROBOT, tag="dfm", layout_extra=", cloth_fwd_max: 0.68")
GL = R + "/real2sim_1a695864fd71415ea469effeac11c272/generated"

# ---------------------------------------------------------------- 12-10 moves (user: unreachable -> a reachable place)
# DFM-1 hamper dropped 12-10 (user). PLC-5/6/7 price tags (30 cm boards, top grasp): dining S01 had no goal spot, the
# hallway kraft failed s1b grasp_hold once -> the 2.8 m2 meeting table (PLC-3 passed there). PLC-6 is a marked-spot move now.
PG = "provided: {annotation: {grasps: [{pos: [0.0, 0.0, 0.125], approach: [0.0, 0.0, -1.0], closing: [1.0, 0.0, 0.0], width_m: 0.012, kind: top, score: 0.9, source: provided}, {pos: [0.0, 0.05, 0.125], approach: [0.0, 0.0, -1.0], closing: [1.0, 0.0, 0.0], width_m: 0.012, kind: top, score: 0.85, source: provided}, {pos: [0.0, -0.05, 0.125], approach: [0.0, 0.0, -1.0], closing: [1.0, 0.0, 0.0], width_m: 0.012, kind: top, score: 0.85, source: provided}]}}"
proj("sr33_meet_price", "meet", [f'{{id: price_blue, path: "{K}/PriceBlue/asset.usda", ' + PG + '}',
                                 f'{{id: price_kraft, path: "{K}/PriceKraft/asset.usda", ' + PG + '}',
                                 f'{{id: price_white, path: "{K}/PriceWhite/asset.usda", ' + PG + '}'],
     [t("plc5_price_blue", "place_move", "S03", "{obj: price_blue}", "把蓝盒款价签挪到桌上标记的位置",
        "Move the blue-box price tag to the marked spot on the table.", "PLC-5 会议室：蓝盒价签放到标记处", dst="S03"),
      t("plc6_price_kraft", "place_move", "S03", "{obj: price_kraft}", "把牛皮纸盒款价签挪到桌上标记的位置",
        "Move the kraft-box price tag to the marked spot on the table.", "PLC-6 会议室：牛皮纸盒价签放到标记处", dst="S03"),
      t("plc7_price_white", "place_move", "S03", "{obj: price_white}", "把白盒款价签挪到桌上标记的位置",
        "Move the white-box price tag to the marked spot on the table.", "PLC-7 会议室：白盒价签放到标记处", dst="S03")],
     host="gpu8b", port=26300, title="sr33 会议室 价签放到标记处", layout_extra=", irm: false, zone_r: [0.40, 0.66], oriented_place: true")
# GRS-2: dining / lobby tables had no stance with room for the basket -> the empty meeting table
proj("sr33_meet_grs2", "meet", [f'{{id: basket, path: "{R}/real2sim_045067700e6af67312083e392493dec7/asset.usda", rigid: true}}',
                               f"shake_caramel={R}/real2sim_601ea1ec843e400aa8ec87d04e6c4656/asset.usda",
                               f"shake_choc={R}/real2sim_b60e52355c774b5586990d56816c5061/asset.usda",
                               f"shake_berry={R}/real2sim_de0d62db2b3740239ec5294bbdb70ec8/asset.usda"],
     [t("grs2_pick_out_shake", "pick_out", "S03", "{obj: shake_caramel, container: basket, others: [shake_choc, shake_berry]}",
        "从购物篮里拿出焦糖味的蛋白奶昔", "Take the caramel protein shake out of the shopping basket.", "GRS-2 会议室：从购物篮拿出焦糖奶昔")],
     host="gpu8b", port=26350, title="GRS-2 会议室 从购物篮拿奶昔", layout_extra=", irm: false, zone_r: [0.40, 0.85], oriented_place: true")
# 12-10: meeting table 0.76 m: lifting the shake out of the 33 cm basket needs the hand at ~1.25 m, where the G2 reaches
# <= 0.50 m (edge at 0.49) -> the 0.60 m tea table S02 (hand ~1.1 m, reach ~0.60 m)
proj("sr33_tea_grs2", "tea", [f'{{id: basket, path: "{R}/real2sim_045067700e6af67312083e392493dec7/asset.usda", rigid: true}}',
                               f"shake_caramel={R}/real2sim_601ea1ec843e400aa8ec87d04e6c4656/asset.usda",
                               f"shake_choc={R}/real2sim_b60e52355c774b5586990d56816c5061/asset.usda",
                               f"shake_berry={R}/real2sim_de0d62db2b3740239ec5294bbdb70ec8/asset.usda"],
     [t("grs2_pick_out_shake", "pick_out", "S02", "{obj: shake_caramel, container: basket, others: [shake_choc, shake_berry]}",
        "从购物篮里拿出焦糖味的蛋白奶昔", "Take the caramel protein shake out of the shopping basket.", "GRS-2 茶水与展示区：从购物篮拿出焦糖奶昔")],
     host="gpu8b", port=26700, title="GRS-2 茶水与展示区 从购物篮拿奶昔", layout_extra=", irm: false, zone_r: [0.40, 0.66], oriented_place: true")
# HRI-1: lobby / dining / hallway failed (reach / plan) -> tea-room table and meeting table, open floor for the person;
# the first that passes is kept (one water BMK)
for nm, sc, sup, port, room in (("sr33_tea_hri1", "tea", "S06", 26400, "茶水与展示区"), ("sr33_meet_hri1", "meet", "S03", 26450, "会议室")):
    proj(nm, sc, [f"water={R}/real2sim_cac08325136228959dc7cd59defc8881/asset.usda", PERSON],
         [t("hri1_handover_water", "hri_handover", sup, "{obj: water, person: person}", "把矿泉水递给那边站着的人",
            "Hand the bottle of water to the person standing over there.", f"HRI-1 {room}：递矿泉水给人")],
         host="gpu8b", port=port, title=f"HRI-1 {room} 递水", layout_extra=", irm: false", n_try=6000)
# ART-5 storeroom fridge (0.59 x 0.59 x 0.89 m, handles 0.55 / 0.63 m above its base): on the floor the G2 bends ->
# on a 0.6 m table (handles at 1.1-1.2 m). User 12-10: if it still needs bending, drop the asset.
FR = f"{A}/objects/real2sim/real2sim_e8fe076d6b59424a76cd7662af213cb9/asset.usda"
for nm, sc, sup, port, room in (("sr33_room_art5", "room", "S02", 26500, "酒店客房"), ("sr33_tea_art5", "tea", "S02", 26550, "茶水与展示区")):
    art(nm, sc, "fridge_small", FR, "打开桌上那台米白色小冰箱的门", "Open the door of the off-white fridge on the table.",
        f"ART-5 {room}：开桌上的米白色冰箱", "gpu8b", port, lx=f", art_on_counter: true, art_support: {sup}, robust_perturb_deg: 5")

# sr33_room_price removed 12-10: room S02 has no stance with a free placing sector (1500/1500)

# 12-10: PLC-6 kraft tag failed s1b grasp_hold (close push 12.1 mm > 10) -> own project (blue / white: accept running)
# the tags are a base block + a thin (~4 mm) leaning board whose top edge sits off x = 0 (USD points: kraft -16 mm,
# blue / white -7 mm); the x = 0 pinch pushed the kraft tag 12 mm -> kraft grasps at x = -0.016
PGK = PG.replace("pos: [0.0,", "pos: [-0.016,")
proj("sr33_meet_price6", "meet", [f'{{id: price_kraft, path: "{K}/PriceKraft/asset.usda", ' + PGK + '}'],
     [t("plc6_price_kraft", "place_move", "S03", "{obj: price_kraft}", "把牛皮纸盒款价签挪到桌上标记的位置",
        "Move the kraft-box price tag to the marked spot on the table.", "PLC-6 会议室：牛皮纸盒价签放到标记处", dst="S03")],
     host="gpu8b", port=26750, title="PLC-6 会议室 牛皮纸价签放到标记处", layout_extra=", irm: false, zone_r: [0.40, 0.66], oriented_place: true")
