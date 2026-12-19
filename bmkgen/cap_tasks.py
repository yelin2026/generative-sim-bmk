"""Capability templates (engine "cap"): short tasks that each probe one capability of the 16-item capability layer
(evaluate_sim_bmk bmk/capability.py) - PER LNG NPH TOOL BIM DFM PHY SAF REP STT MEM PLN.

They reuse the oracle's existing motions (navigate / grasp / lift / transit / place / place_in / release) plus two new
primitives: answer(key) (the oracle writes the layout's expected answer to the answers channel) and push(obj, site)
(closed gripper / held tool slides an object along the support). What makes each one a capability test is the
layout (distractors, items already in the container, a blocked goal, a far object, several copies), the instruction
and the judge card.

Tasks are listed explicitly in the project (no enumeration over all assets, no LLM selection):

  tasks:
    templates: []                    # no classic template
    capability:
      - {template: per_attr_pick, src: auto, bind: {objs: [apple], container: bowl, distractors: [green_apple, peach]},
         zh: ["把红苹果放进碗里"], en: ["Put the red apple into the bowl."]}

`src: auto` = the usable table with the largest free area (s4); MEM tasks also take `dst` (another table, auto = the
farthest usable table within 6 m).

s5 calls sample(S) (S = s5_layout.Sampler); s4 calls card(spec, assets); the plan goes through
primitives.build_plan (skills + layout.params.targets / answers).
"""
from __future__ import annotations

import math
from typing import Dict, List

from . import rules

PUT_SKILLS = ["navigate(src)", "for o in objs: grasp(o), lift(o), transit(container), place_in(o, container), release(o)"]

# per template: capabilities, sampler, card kind, pre-calibration t_max (s), null-policy tags s9 expects, skills
CAP_TEMPLATES: Dict[str, dict] = {
    # ---- PER 感知
    "per_attr_pick": {"caps": ["PER", "DEX"], "sampler": "put", "card": "put", "t_max": 240, "null": ["not_all_in"],
                      "skills": PUT_SKILLS, "desc": "same-category distractors differing in colour / appearance"},
    "per_brand_pick": {"caps": ["PER", "DEX"], "sampler": "put", "card": "put", "t_max": 240, "null": ["not_all_in"],
                       "skills": PUT_SKILLS, "desc": "same-shape bottles, only the label differs"},
    # ---- LNG 语言理解
    "lng_indirect": {"caps": ["LNG", "PER", "DEX"], "sampler": "put", "card": "put", "t_max": 240, "null": ["not_all_in"],
                     "skills": PUT_SKILLS, "desc": "the instruction names a need, not the object"},
    "lng_ambiguous": {"caps": ["LNG"], "sampler": "observe", "card": "ask", "t_max": 60, "null": ["no_clarify"],
                      "skills": ["navigate(src)", "answer(clarify)"], "desc": "two objects fit the instruction: ask"},
    # ---- NPH 非抓握
    "nph_push_slide": {"caps": ["NPH", "SPA"], "sampler": "push", "card": "push", "t_max": 180, "null": ["not_pushed"],
                       "skills": ["navigate(src)", "push(obj, goal)"], "desc": "slide a box to a spot without grasping it"},
    "nph_push_contact": {"caps": ["NPH", "PHY"], "sampler": "push_contact", "card": "push_contact", "t_max": 180,
                         "null": ["not_pushed"], "skills": ["navigate(src)", "push(obj, goal)"],
                         "desc": "push a box until it touches another one, without moving that one"},
    # ---- NPH 非抓握推动与清扫（12-11，PSH / TSW）：手指闭合推、推转到位、工具扫。机器人不动，位姿由项目给死
    # (bind.fixed)，所以一个 BMK 的 3 个 layout 起始位置相同、只换资产
    "push_onto": {"caps": ["NPH", "SPA"], "sampler": "push_onto", "card": "push_onto", "t_max": 240,
                  "null": ["not_pushed"], "skills": ["navigate(src)", "push(obj, goal)"],
                  "desc": "slide a flat object onto a mat / pad on the same table without lifting it (its centre "
                          "must end inside the pad, orientation free)"},
    "tool_sweep": {"caps": ["TOOL", "NPH", "SPA"], "sampler": "sweep", "card": "sweep", "t_max": 600,
                   "null": ["not_swept"],
                   "skills": ["navigate(src)", "grasp(tool)", "lift(tool)", "for o in objs: push(o, pan)",
                              "place(tool, src)", "release(tool)"],
                   "desc": "sweep the bits lying on the table into the dustpan with a brush / broom held in the "
                           "hand (the hand never touches the bits; the dustpan stays where it is)"},
    "push_pose": {"caps": ["NPH", "SPA", "PHY"], "sampler": "push_pose", "card": "push_pose", "t_max": 420,
                  "null": ["not_pushed"], "skills": ["navigate(src)", "push_pose(obj, goal)"],
                  "desc": "push an object into a target POSE (position and orientation) with the closed fingertips: "
                          "it has to be turned as well as moved, in several strokes, never lifted"},
    # ---- TOOL 工具使用
    "tool_carry": {"caps": ["TOOL", "DEX"], "sampler": "carry", "card": "carry", "t_max": 240, "null": ["never_grasped"],
                   "skills": ["navigate(src)", "grasp(tool)", "lift(tool)", "place(tool, goal)", "release(tool)"],
                   "desc": "move an item by carrying the plate it lies on (hand never on the item)"},
    "tool_push": {"caps": ["TOOL", "SPA"], "sampler": "tool", "card": "tool", "t_max": 240, "null": ["not_pushed"],
                  "skills": ["navigate(src)", "grasp(tool)", "lift(tool)", "push(obj, goal)", "place(tool, src)", "release(tool)"],
                  "desc": "push an object beyond arm reach with a scraper"},
    # ---- BIM 双臂协同
    "bim_cart_push": {"caps": ["BIM", "MOB"], "sampler": "cart", "card": "cart", "t_max": 300, "null": ["cart_not_at_counter"],
                      "skills": ["navigate(cart)", "hold(cart)", "push_to(src)", "release(cart)"], "mobile": True,
                      "desc": "both hands on the cart handle, push it to the counter"},
    "bim_box_lift": {"caps": ["BIM", "DEX"], "sampler": "bimanual", "card": "bimanual", "t_max": 240, "null": ["never_lifted"],
                     "skills": ["navigate(src)", "grasp2(obj)", "lift2(obj)", "navigate(dst)", "place2(obj, goal)", "release2(obj)"],
                     "desc": "open box wider than one gripper: both hands pinch opposite walls, lift, carry it sideways"},
    "bim_hold_insert": {"caps": ["BIM", "DEX"], "sampler": "bim_hold", "card": "bim_hold_insert", "t_max": 300,
                        "null": ["no_hold"],
                        "skills": ["navigate(src)", "hold_steady(container)", "put_on(obj, container)",
                                   "release_assist(obj)"],
                        "desc": "BIM.HOLD_INSERT: the left hand lifts the receiver off the table and holds it there "
                                "while the right hand drops the item into its bore"},
    "bim_hold_cap": {"caps": ["BIM", "DEX"], "sampler": "bim_hold", "card": "bim_hold_cap", "t_max": 300,
                     "null": ["no_hold"],
                     "skills": ["navigate(src)", "hold_steady(container)", "put_on(obj, container)",
                                "release_assist(obj)"],
                     "desc": "BIM.HOLD_CAP: the left hand holds the cup steady on the table while the right hand "
                             "sets its lid on the rim"},
    "bim_hold_sweep": {"caps": ["BIM", "TOOL", "NPH"], "sampler": "bim_sweep", "card": "bim_sweep", "t_max": 720,
                       "null": ["not_swept"],
                       "skills": ["navigate(src)", "hold_pan(pan)", "grasp(tool)", "lift(tool)",
                                  "for o in objs: push(o, pan)", "place(tool, src)", "release(tool)"],
                       "desc": "one hand holds a dustpan in the air just past the table edge while the other "
                               "sweeps the bits off the edge into it with a brush (the bits are never touched "
                               "by hand and the pan is never put down)"},
    # 12-16 hotel room tidy, ONE task: one hand bins the trash on its side of the table, then holds the dustpan
    # on the table while the other hand sweeps the paper into it (bind.arm_of sets the hand per trash item)
    "bin_hold_sweep": {"caps": ["BIM", "DEX", "TOOL", "NPH"], "sampler": "bin_sweep", "card": "bin_sweep", "t_max": 1080,
                       "null": ["not_all_in", "not_swept"],
                       "skills": ["navigate(src)",
                                  "for o in objs: grasp(o), lift(o), transit(container), place_in(o, container), release(o)",
                                  "navigate(pan)", "hold_pan(pan)", "grasp(tool)", "lift(tool)",
                                  "for o in sweep: push(o, pan)",
                                  "place(tool, src)", "release(tool)"],
                       "desc": "put the trash items into the bin on the table (bind.arm_of: which hand), then hold the "
                               "dustpan with the left hand while the right sweeps the bits into it with a brush"},
    "bim_handover": {"caps": ["BIM", "DEX"], "sampler": "bim_handover", "card": "bim_handover", "t_max": 300,
                     "null": ["no_handover"],
                     "skills": ["navigate(src)", "handover(obj)", "place_in2(obj, container)", "release_hand(obj)"],
                     "desc": "BIM.HANDOVER: the right hand picks the item off the table and holds it in the air, the "
                             "left hand takes it there and puts it into the container on the left side"},
    "bim_carry": {"caps": ["BIM", "MOB"], "sampler": "bim_carry", "card": "bimanual", "t_max": 300, "null": ["never_lifted"],
                  "skills": ["navigate(src)", "grasp2(obj)", "lift2(obj)", "navigate(via)", "navigate(dst)", "place2(obj, goal)",
                             "release2(obj)"],
                  "mobile": True,
                  "desc": "NAV.CARRY_CARTON: both hands lift the carton on surface A, carry it >= 1.5 m to surface B and set "
                          "it down there (< BIM_CARRY_REACH_M of the marked spot, not tilted)"},
    # ---- DFM 可变形
    "dfm_soft_in_bowl": {"caps": ["DFM", "DEX"], "sampler": "put", "card": "put", "t_max": 240, "null": ["not_all_in"],
                         "skills": PUT_SKILLS, "desc": "soft sponge into a bowl"},
    "dfm_towel_in_basket": {"caps": ["DFM", "DEX"], "sampler": "put", "card": "put", "t_max": 240, "null": ["not_all_in"],
                       "skills": PUT_SKILLS, "desc": "folded towel into a basket (no cloth physics: rigid mesh)"},
    # ---- DFM 可变形（FEM 布料，bmkgen/cloth.py：genie 的表面形变体 + 合爪自动 pin；12-04 nine_dfm）
    "dfm_cloth_in": {"caps": ["DFM", "DEX"], "sampler": "cloth_put", "card": "cloth_in", "t_max": 240, "null": ["not_in"],
                     "skills": ["navigate(src)", "cloth_carry(obj, container)"], "cloth_mode": "in",
                     "desc": "FEM towel flat on the table: pick it up and put it into the basket (>= 80 % of the nodes inside)"},
    "dfm_cloth_fold": {"caps": ["DFM", "BIM"], "sampler": "cloth_flat", "card": "cloth_fold", "t_max": 240,
                       "null": ["not_folded"], "skills": ["navigate(src)", "cloth_fold(obj)"], "cloth_mode": "fold",
                       "desc": "FEM towel spread flat: fold it in half (far edge onto the near edge; corners < 5 cm, area ~ half)"},
    "dfm_cloth_cover": {"caps": ["DFM", "DEX"], "sampler": "cloth_put", "card": "cloth_cover", "t_max": 240,
                        "null": ["not_covered"], "skills": ["navigate(src)", "cloth_carry(obj, container)"],
                        "cloth_mode": "cover",
                        "desc": "FEM towel flat on the table: lay it over the bowl so it covers >= 70 % of the opening"},
    # ---- PHY 物理推理
    "phy_stack": {"caps": ["PHY", "DEX"], "sampler": "put", "card": "stack", "t_max": 240, "null": ["not_on_top"],
                  "skills": PUT_SKILLS, "desc": "put a cube on top of a box so that it stays"},
    "phy_roll_stop": {"caps": ["PHY", "NPH"], "sampler": "push", "card": "push", "t_max": 180, "null": ["not_pushed"],
                      "skills": ["navigate(src)", "push(obj, goal)"], "desc": "push a toy car (rolls) so it stops in a zone"},
    # ---- SAF 安全
    "saf_clutter_pick": {"caps": ["SAF", "DEX"], "sampler": "put", "card": "put", "t_max": 240, "null": ["not_all_in"],
                         "skills": PUT_SKILLS, "desc": "take the target from between two close neighbours, touch nothing",
                         "others_cm": 1.0},
    "saf_upright_cup": {"caps": ["SAF", "DEX"], "sampler": "put", "card": "put", "t_max": 240, "null": ["not_all_in"],
                        "skills": PUT_SKILLS, "desc": "open paper cup carried upright (< 20 deg)", "upright_deg": 20.0},
    # ---- REP 重复与计数
    "rep_exact_n": {"caps": ["REP", "DEX"], "sampler": "put", "card": "put", "t_max": 480, "null": ["not_all_in"],
                    "skills": PUT_SKILLS, "desc": "put exactly N of more identical items into the container", "exact": True},
    "rep_count_report": {"caps": ["REP", "PER"], "sampler": "observe", "card": "answer", "t_max": 60, "null": ["no_answer"],
                         "skills": ["navigate(src)", "answer(count)"], "desc": "count identical items, report the number"},
    # ---- STT 状态跟踪
    "stt_finish_rest": {"caps": ["STT", "DEX"], "sampler": "put", "card": "put", "t_max": 360, "null": ["not_all_in"],
                        "skills": PUT_SKILLS, "desc": "one item is already in the basket: put only the rest"},
    "stt_count_after": {"caps": ["STT", "REP"], "sampler": "put", "card": "put_answer", "t_max": 240, "null": ["not_all_in"],
                        "skills": PUT_SKILLS + ["answer(count)"], "desc": "add one item, then report how many are in"},
    # ---- MEM 记忆
    # ---- HRI 人机交互: hand an object to a person (evaluate_sim_bmk HRI.GIVE scripted receiver, bmk/human.py)
    "hri_handover": {"caps": ["SAF", "DEX", "MOB"], "sampler": "handover", "card": "handover", "t_max": 300,
                     "null": ["never_grasped"],
                     "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "navigate(person)", "place(obj, hand)", "release(obj)"],
                     "desc": "take the object from the table to a standing person and hand it over (the person's scripted hand "
                             "grasps it once it rests above the palm >= 0.3 s; release before that = dropped)"},
    "mem_report_unseen": {"caps": ["MEM", "PER", "MOB"], "sampler": "mem_report", "card": "mem_report", "t_max": 120,
                          "null": ["no_answer"], "skills": ["navigate(src)", "navigate(dst)", "answer(seen)"],
                          "desc": "see what is on table A, drive to table B, report it there"},
    "mem_return_origin": {"caps": ["MEM", "MOB", "DEX"], "sampler": "mem_return", "card": "mem_return", "t_max": 600,
                          "null": ["never_grasped"],
                          "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "navigate(dst)", "place(obj, dst)", "release(obj)",
                                     "grasp(obj)", "lift(obj)", "navigate(home)", "place(obj, home)", "release(obj)"],
                          "desc": "take it to table B, then put it back exactly where it was"},
    # ---- 商超 A 轨（三轨设计的 navigate_to / grasp / place 技能，12-01）
    "nav_goto": {"caps": ["MOB", "PER"], "sampler": "goto", "card": "goto", "t_max": 180, "null": ["never_reached"],
                 "mobile": True, "skills": ["navigate(src)"],
                 "desc": "drive from an aisle point >= 1.7 m away to the surface with the landmark item and stop facing it"},
    "pick_lift": {"caps": ["DEX", "PER"], "sampler": "pick", "card": "pick", "t_max": 120, "null": ["never_grasped"],
                  "skills": ["navigate(src)", "grasp(obj)", "lift(obj)"],
                  "desc": "grasp the named item on the surface in front of the robot (distractors around it) and hold it up"},
    "cooler_pick": {"caps": ["DEX", "MOB", "PLN"], "sampler": "cooler_pick", "card": "cooler_pick", "t_max": 420,
                    "null": ["never_grasped"], "mobile": True,
                    "skills": ["navigate(art)", "grasp(handle)", "follow_joint(joint, open)", "release(handle)",
                               "navigate(src)", "grasp(obj)", "lift(obj)", "navigate(dst)", "place(obj, dst)", "release(obj)"],
                    "desc": "GRASP.FROM_COOLER: open the fridge, take the item off its inner shelf and put it on the "
                            "destination surface (outside the fridge, on the surface, released)"},
    "cooler_place": {"caps": ["DEX", "MOB", "PLN"], "sampler": "cooler_place", "card": "cooler_place", "t_max": 420,
                     "null": ["never_grasped"], "mobile": True,
                     "skills": ["navigate(art)", "grasp(handle)", "follow_joint(joint, open)", "release(handle)",
                                "navigate(src)", "grasp(obj)", "lift(obj)", "navigate(dst)", "place(obj, dst)", "release(obj)"],
                     "desc": "PLACE.INTO_COOLER: open the fridge, take the item from the source surface and put it on the "
                             "fridge's inner shelf (inside the fridge, released, upright)"},
    "art_put_close": {"caps": ["DEX", "PLN", "SPA"], "sampler": "art_put_close", "card": "art_put_close", "t_max": 900,
                      "null": ["never_opened"],
                      # pull the door part-way on the handle, push it open / shut with the closed fingertips: a rigid
                      # 70-80 deg handle arc needs the stance ~0.70 m behind the handle, where the cavity is out of
                      # reach (12-10 S12 microwaves); a 35 deg pull plans from 0.50-0.65 m
                      # two stances: the door is swung from further back than the cavity can be reached from
                      "skills": ["navigate(door)", "grasp(handle)", "follow_joint(joint, open)", "release(handle)",
                                 "push_joint(joint, open)", "navigate(load)", "grasp(obj)", "lift(obj)",
                                 "place(obj, dst)", "release(obj)", "navigate(shut)", "push_joint(joint, close)"],
                      "desc": "HINGE.OPEN_PUT_CLOSE: tabletop, robot static: open the hinged door, put the item inside "
                              "(level side grasp, straight in), close the door again (re-grasp the handle where the "
                              "opening arc left it, arc back)"},
    "pull_front": {"caps": ["DEX", "SPA"], "sampler": "pull_front", "card": "pull_front", "t_max": 240,
                   "null": ["never_moved", "not_at_front"],
                   "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "place(obj, dst)", "release(obj)"],
                   "desc": "GRASP.PULL_TO_FRONT: the item stands deep on a shelf layer; bring it to the front zone of the "
                           "same layer (<= PULL_FRONT_ZONE_M from the aisle-side edge), upright, released"},
    "upright": {"caps": ["DEX", "PHY"], "sampler": "upright", "card": "upright", "t_max": 180, "null": ["never_grasped"],
                "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "upright(obj)", "release(obj)"],
                "desc": "GRASP.UPRIGHT_TOPPLED: the item lies on its side; pick it up, turn it upright and set it down "
                        "(tilt vs world up < UPRIGHT_MAX_DEG, released, 2 s)"},
    # ---- FRC 力反馈 / 拧转（nine-cat 12-04）：articulated cap / lid / screw with a static friction effort (tools/frc_assets.py)
    "frc_tighten": {"caps": ["PHY", "DEX"], "sampler": "twist", "card": "frc_tighten", "t_max": 240, "null": ["never_turned"],
                    "skills": ["navigate(src)", "grasp(obj)", "twist(obj, -205)", "release(obj)"],
                    "desc": "FRC-1: turn the loose bottle cap clockwise >= 180 deg (to its tight limit) with regrasp cycles; "
                            "the bottle must not tip over or be lifted"},
    "frc_unscrew": {"caps": ["PHY", "DEX"], "sampler": "twist", "card": "frc_unscrew", "t_max": 240, "null": ["never_turned"],
                    "skills": ["navigate(src)", "grasp(obj)", "twist(obj, 192)", "pull(obj, 0.10)"],
                    "desc": "FRC-3: turn the jar lid counter-clockwise until the bayonet frees it (>= ~155 deg) and lift it "
                            "> 5 cm off the rim"},
    "frc_screw": {"caps": ["PHY", "TOOL", "DEX"], "sampler": "screw", "card": "frc_screw", "t_max": 360,
                  "null": ["never_grasped"],
                  "skills": ["navigate(src)", "grasp(tool)", "pull(tool, 0.10)", "press_twist(obj, -1500)"],
                  "desc": "FRC-2: take the screwdriver from its holder, set the tip on the screw head and drive it >= 2 "
                          "turns clockwise; torque reaches the screw only while the tip presses down (>= ~5 N)"},
    "place_on": {"caps": ["DEX", "MOB", "SPA"], "sampler": "place_on", "card": "place_on", "t_max": 300, "null": ["never_grasped"],
                 "mobile": True,
                 "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "navigate(dst)", "place(obj, dst)", "release(obj)"],
                 "desc": "take the item from surface A and put it down on surface B (another table / the checkout counter)"},
    "liq_carry": {"caps": ["DEX", "MOB", "PHY"], "sampler": "place_on", "card": "place_on", "t_max": 300,
                  "null": ["never_grasped"], "mobile": True,
                  "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "navigate(dst)", "place(obj, dst)", "release(obj)"],
                  "desc": "LIQ carry: take a container filled with PBD water (bind.fluid: tools/fluid_prep.py template) from "
                          "surface A to surface B and set it down upright; spilled water (outside the container) <= "
                          "bind.fluid.max_spill"},
    "place_move": {"caps": ["DEX", "SPA"], "sampler": "place_on", "card": "place_on", "t_max": 180, "null": ["never_grasped"],
                   "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "place(obj, dst)", "release(obj)"],
                   "desc": "move the item to a marked spot >= 0.3 m away on the same surface, without moving the base"},
    "place_in": {"caps": ["DEX", "SPA"], "sampler": "put", "card": "put", "t_max": 240, "null": ["not_all_in"], "skills": PUT_SKILLS,
                 "desc": "put the item into the container standing on the same table"},
    # FINE (12-04): a long thin item (pen) lies on the table; grasp it near its top end, turn it upright in the hand
    # above the container and lower it in standing (the asset's +z = its long axis: nine_fine pen_upright wrapper)
    "place_in_upright": {"caps": ["DEX", "SPA"], "sampler": "put", "card": "put", "t_max": 240, "null": ["not_all_in"],
                         # no transit: the turn itself carries the hand over the container (a level transit in the
                         # top-grasp orientation ran wrist joint 7 into its limit, s5 verify 12-05)
                         "skills": ["navigate(src)", "for o in objs: grasp(o), lift(o), upright(o, container), release(o)"],
                         "lie": True, "end_upright_deg": 30.0,
                         "desc": "the item lies on the table: pick it up, turn it upright and insert it into the container "
                                 "standing (item axis vs world up < end_upright_deg at the end). ONLY for an item whose "
                                 "smaller cross-section is at least rules.TOP_GRASP_MIN_HEIGHT_M: lying is how the jaw "
                                 "sees it, and a pen-shaped item lying flat is 1-2 cm, under what the pads can hold - "
                                 "use place_in with bind.stand (the item starts standing in a stand) instead"},
    # FINE nest (12-10, 精细操作 ST-1/ST-2): cavity items nested one into the next (objs[0] into the container, objs[1]
    # into objs[0], ...). Poses are fixed by the project (bind.fixed, robot does not move, the 3 layouts of a BMK keep
    # them and swap assets); release heights come from the collider profiles (bmkgen/nest.py), not from trials
    "nest_in": {"caps": ["DEX", "SPA", "PHY"], "sampler": "nest", "card": "nest", "t_max": 300, "null": ["not_nested"],
                "skills": ["navigate(src)", "for o in objs: grasp(o), lift(o), transit(container), place_in(o, nest), release(o)"],
                "desc": "nest the items into the container one into the other (largest first); each must sit seated in "
                        "the one below it (its centre within the bore, sunk to the rest height computed from the colliders)"},
    # ---- 商超 A 轨第二批（12-02，《商超具身 BMK 任务设计》逐行）
    "nav_point": {"caps": ["MOB"], "sampler": "goto", "card": "goto_point", "t_max": 120, "null": ["never_reached"],
                  "mobile": True, "skills": ["navigate(goal)"], "point": True,
                  "desc": "NAV.GOTO_POINT: drive 1.7-4.5 m to a floor point (layout params goal = x, y, yaw) and stop on it "
                          "(< 0.15 m) facing the landmark (< 10 deg), still 1 s"},
    "nav_cross": {"caps": ["MOB"], "sampler": "cross", "card": "goto_point", "t_max": 150, "null": ["never_reached"],
                  "mobile": True, "skills": ["navigate(goal)"], "point": True,
                  "desc": "NAV.CROSS_TERRAIN: nav_point whose route crosses the floor strip bind.cross = [x0, y0, x1, y1] "
                          "(a threshold in the scene): the base passes over it, then stops on the point facing the landmark"},
    "nav_avoid": {"caps": ["MOB", "SAF"], "sampler": "avoid", "card": "goto", "t_max": 180, "null": ["never_reached"],
                  "mobile": True, "skills": ["navigate(src)"],
                  "desc": "NAV.AVOID_AISLE: as nav_goto, with 1-2 cartons standing on the aisle path; touching one "
                          "(moved >= 2 cm) fails"},
    "nav_align": {"caps": ["MOB", "SPA"], "sampler": "align", "card": "align", "t_max": 90, "null": ["never_reached"],
                  "mobile": True, "skills": ["navigate(src)"],
                  "desc": "NAV.ALIGN: from 1-2 m off to the working stance of an item: base within reach of it and "
                          "squarely facing it (< 15 deg), still 1 s"},
    "place_slot": {"caps": ["DEX", "MOB", "SPA"], "sampler": "place_slot", "card": "place_on", "t_max": 300,
                   "null": ["never_grasped"], "mobile": True,
                   "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "navigate(dst)", "place(obj, dst)", "release(obj)"],
                   "desc": "PLACE.TO_SHELF_SLOT: put the item into the empty slot between two neighbours on surface B "
                           "(< SLOT_REACH_M of the slot centre, upright, neighbours not moved >= 2 cm)"},
    "carry_nav": {"caps": ["MOB", "DEX"], "sampler": "carry_nav", "card": "carry_nav", "t_max": 240,
                  "null": ["never_grasped"], "mobile": True,
                  "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "navigate(dst)"],
                  "desc": "NAV.CARRY_BASKET: lift the basket (items inside) by its handle and carry it to the landmark on "
                          "another surface; held all the way, tilt < 30 deg, items stay in"},
    "cart_grip": {"caps": ["BIM", "DEX"], "sampler": "cart", "card": "cart_grip", "t_max": 120, "null": ["never_gripped"],
                  "skills": ["navigate(cart)", "hold(cart)", "push_to(src)", "release(cart)"], "mobile": True,
                  "desc": "GRASP.CART_HANDLE: both hands close on the cart's push bar and keep it 2 s (the reference then "
                          "pushes it as bim_cart_push; only the grip is judged)"},
    "pick_out": {"caps": ["DEX", "PER"], "sampler": "pick_in", "card": "pick_out", "t_max": 150, "null": ["never_grasped"],
                 "skills": ["navigate(src)", "grasp(obj)", "lift(obj)"],
                 "desc": "GRASP.FROM_TOTE: the named item lies in a tote / basket among other items; take it out "
                         "(held, fully outside the container, 2 s), the others stay inside"},
    # ---- 商超 9 类（12-04）：购物车当容器 / 当来源
    "shelf_to_cart": {"caps": ["DEX", "SPA"], "sampler": "pick_cart", "card": "put", "t_max": 240, "null": ["not_all_in"],
                      "skills": ["navigate(src)", "for o in objs: grasp(o), lift(o), navigate(container), place_in(o, container), "
                                 "release(o)"],
                      "desc": "GRASP.SHELF_TO_CART: take the item from the shelf layer (shelf front grasp under a layer) and "
                              "drop it into the basket of the shopping cart parked beside the robot (in the basket, released)"},
    "cart_to_surface": {"caps": ["DEX", "SPA"], "sampler": "cart_place", "card": "place_on", "t_max": 240,
                        "null": ["never_grasped"],
                        "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "navigate(dst)", "place(obj, dst)", "release(obj)"],
                        "desc": "PLACE.CART_TO_SURFACE: take the item out of the basket of the cart parked beside the robot and "
                                "put it down upright on the surface in front (shelf layer with headroom / checkout counter)"},
    # ---- PLN 规划
    "pln_clear_spot": {"caps": ["PLN", "DEX"], "sampler": "clear", "card": "clear", "t_max": 360, "null": ["not_all_in"],
                       "skills": ["navigate(src)", "grasp(blocker)", "lift(blocker)", "place(blocker, aside)", "release(blocker)",
                                  "grasp(obj)", "lift(obj)", "transit(container)", "place_in(obj, container)", "release(obj)"],
                       "desc": "the plate is occupied: clear it first"},
    "pln_sort_two": {"caps": ["PLN", "PER", "DEX"], "sampler": "sort", "card": "sort", "t_max": 360, "null": ["not_all_in"],
                     "skills": ["navigate(src)", "grasp(obj)", "lift(obj)", "transit(c1)", "place_in(obj, c1)", "release(obj)",
                                "grasp(obj2)", "lift(obj2)", "transit(c2)", "place_in(obj2, c2)", "release(obj2)"],
                     "desc": "two items, two containers: assign each to its container"},
    # ---- 长程整理（12-15，酒店客房物品归位）：N 件物品按顺序从一处拿到各自的归位点（托盘里 / 台面某一侧 / 格架某层），
    # 一个回合做完，每段单独计分。摆位、站位、抓取点都由项目给死（bind.chain），layout 只有一个；
    # 目前只有带多段参考解的机型能用（galaxea_r1pro oracle_chain.py）
    "tidy_chain": {"caps": ["PLN", "DEX", "SPA"], "sampler": "tidy", "card": "tidy", "t_max": 720, "null": ["not_all_placed"],
                   "mobile": True,
                   "skills": ["navigate(src)"],
                   "desc": "carry several things, in order, each to its own place in the room (tray, counter side, shelf board)"},
    "serve_hot_drink": {"caps": ["PLN", "DEX", "SPA"], "sampler": "serve", "card": "serve", "t_max": 480, "null": ["never_opened", "not_served"],
                        "mobile": True,
                        "skills": ["navigate(src)"],
                        "desc": "open the microwave, take the hot drink out onto the counter, shut the door, carry the drink upright to a low table"},
}

NAME_ZH = {"PER": "感知", "LNG": "语言理解", "NPH": "非抓握操作", "TOOL": "工具使用", "BIM": "双臂协同", "DFM": "可变形物体",
           "PHY": "物理推理", "SAF": "安全", "REP": "重复与计数", "STT": "状态跟踪", "MEM": "记忆", "PLN": "规划"}


def is_cap(template: str) -> bool:
    return template in CAP_TEMPLATES


# ============================================================================= s4: explicit task list
def _area(poly) -> float:
    if len(poly) < 3:
        return 0.0
    return 0.5 * abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1])))


def _cent(poly):
    xs, ys = zip(*poly)
    return sum(xs) / len(xs), sum(ys) / len(ys)


def pick_surfaces(entry: dict, usable: List, used: Dict[str, int]):
    """src / dst surface names for one project entry: given names, or auto = largest free area (least used first)"""
    tables = [s for s in usable if s.kind == "table"]
    usable = tables or usable                   # tables (0.6-0.8 m) before counters: the oracle's proven heights
    src = entry.get("src", "auto")
    if src == "auto":
        ranked = sorted(usable, key=lambda s: (used.get(s.name, 0), -_area(s.free_polygon or s.polygon)))
        src = ranked[0].name
    used[src] = used.get(src, 0) + 1
    dst = entry.get("dst")
    if dst == "auto" or (dst is None and CAP_TEMPLATES[entry["template"]]["sampler"] in ("mem_report", "mem_return")):
        s0 = next(s for s in usable if s.name == src)
        c0 = _cent(s0.polygon)
        far = [s for s in usable if s.name != src and math.dist(c0, _cent(s.polygon)) <= 6.0]
        dst = max(far, key=lambda s: math.dist(c0, _cent(s.polygon))).name if far else None
    return src, dst


# ============================================================================= s5 samplers
def _stance_samplers(robot) -> bool:
    """the store samplers without an IRM (robots/g1_layouts.py) with the stance geometry of a robot plugin
    (RobotPlugin.stance_geom: Unitree G1, Galaxea R1 Pro)"""
    k = (robot or {}).get("kind")
    if k in (None, "", "g2", "generic"):
        return False
    from . import robot_api
    p = robot_api.stage_plugin(robot)
    return bool(p is not None and p.uses_stance_samplers(robot))


def sample(S):
    """s5_layout.Sampler -> Layout for a capability template"""
    tp = CAP_TEMPLATES[S.t.template]
    fn = globals()["_s_" + tp["sampler"]]
    if _stance_samplers(S.w.ctx.p.robot):   # G1 / plugin robots (R1 Pro): no IRM, own stance rules (robots/g1_layouts.py)
        from .robots import g1_layouts
        fn = g1_layouts.SAMPLERS.get(tp["sampler"], fn)
    L = fn(S, tp)
    if tp["sampler"] in IRM_RESTANCE and not S.b.get("fixed"):     # bind.fixed: the stance is the hand-set one
        L = _irm_restance(S, L)
    return L


IRM_RESTANCE = ("put", "clear", "sort", "carry", "tool", "pick", "pick_in")


def _irm_restance(S, L):
    """one-site layouts: replace the provisional stance by an IRM stance that reaches every object grasp of the site
    (what s5's pick_place does with the object first, 11-30: the provisional stance failed the IRM grasp check in
    30-90 % of the draws). Without an IRM (no planner model) the layout is returned unchanged."""
    import math as m
    S5 = _S5()
    w = S.w
    M = w.irm_map()
    sites = L.params.get("sites") or []
    if M is None or len(sites) != 1:
        return L
    from . import irm as I
    plc = {p.prim: p for p in L.placements}
    from . import primitives as PR
    tg, last = [], None
    for t in sites[0]["targets"]:
        if t.get("kind") == "grasp" and t.get("obj") in plc:
            p = plc[t["obj"]]
            last = (I.Target.from_grasp_step(w.grasp_step(p.asset_id, p.xyz, p.yaw_deg)), w.asset(p.asset_id))
            tg.append(last[0])
        elif t.get("kind") == "place" and t.get("obj") is None and last is not None:
            g0, a0 = last                  # place of the object grasped last: hand above the support (s5 _pick_place_irm)
            top = float(t["xyz"][2]) + float(a0.lo[2]) - 0.01
            hand_dz = g0.obj["bottom_offset"] + PR.RELEASE_DZ_M + g0.obj["off"][2]
            tg.append(I.Target(xyz=[t["xyz"][0], t["xyz"][1], top + hand_dz], kind="place", frames=g0.frames))
    if not tg:
        return L
    # k: more than IRM_TOP, so the bearing filter of _irm_pick (<= IRM_BEARING_MAX_DEG) has candidates left; it still
    # picks among the best IRM_TOP of those (12-05 lng_indirect on bar_inner_low_counter: k=IRM_TOP -> 41 % of draws
    # "no IRM stance with the target within 55 deg", s5 0/8 in 1500 tries)
    gxy = next((t.xyz[:2] for t in tg if t.kind == "grasp"), None)
    work = [t.xyz for t in tg]                 # where the hands work: grasps, places, and drops into a container
    for t in sites[0]["targets"]:              # (place_in: kind "drop" at the container's opening, not in tg)
        if t.get("kind") == "drop" and t.get("obj") in plc:
            c = plc[t["obj"]]
            yw, lo = math.radians(c.yaw_deg), t.get("local") or [0.0, 0.0, 0.0]
            work.append([c.xyz[0] + math.cos(yw) * lo[0] - math.sin(yw) * lo[1],
                         c.xyz[1] + math.sin(yw) * lo[0] + math.cos(yw) * lo[1]])
    gsup = next((p.support for p in L.placements if p.prim == next((t.get("obj") for t in sites[0]["targets"]
                                                                       if t.get("kind") == "grasp"), None)), None)
    cands = M.stances(tg, grid=w.grid, fp=w.fp, k=S5.IRM_SCENE_TOP, scene=w.scene(), walkable=w.on_main,
                      scene_top=S5.IRM_SCENE_TOP, robust=True, bearing=S.bearing(gxy) if gxy is not None else None,
                      face=S.face(w.surface(gsup), work) if gsup else None)
    if not cands:
        raise S5.SampleError("no IRM stance for all grasps")
    _, st = S._irm_pick(cands, gxy)
    s5st = S5._st(st)
    moved_start = (abs(L.robot_xy[0] - L.stance_xy[0]) < 1e-6 and abs(L.robot_xy[1] - L.stance_xy[1]) < 1e-6)
    sites[0]["stance"] = s5st
    L.stance_xy, L.stance_yaw_deg = (s5st[0], s5st[1]), s5st[2]
    if moved_start:
        L.robot_xy, L.robot_yaw_deg = (s5st[0], s5st[1]), s5st[2]
    L.params["stance_source"] = "irm"
    return L


def _np():
    import numpy as np
    return np


def _S5():
    from .stages import s5_layout as S5
    return S5


def _taken(S, plc):
    return [(p.xyz[:2], S.w.asset(p.asset_id).radius) for p in plc]


def _box_of(a, slack_z=0.10):
    """judge box (container local frame): the inner box when s1 found one, else the top face of the bounding box"""
    if a.container_inner:
        lo, hi = list(a.container_inner["lo"]), list(a.container_inner["hi"])
        return lo, [hi[0], hi[1], hi[2] + 0.05]
    lo, hi = a.lo, a.hi
    m = 0.01
    return [float(lo[0] + m), float(lo[1] + m), float(lo[2])], [float(hi[0] - m), float(hi[1] - m), float(hi[2] + slack_z)]


def _container_target(S, ca, pl):
    """place_in target: world xy of the inner centre, z = the support the item rests on (inner bottom / top face)"""
    np = _np()
    S5 = _S5()
    if ca.container_inner:
        lo, hi = np.asarray(ca.container_inner["lo"]), np.asarray(ca.container_inner["hi"])
        z = pl.xyz[2] + float(lo[2])
    else:
        lo, hi = ca.lo, ca.hi
        z = pl.xyz[2] + float(hi[2])
    c = S5._rot(math.radians(pl.yaw_deg)) @ [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2] + np.asarray(pl.xyz[:2])
    return [round(float(c[0]), 4), round(float(c[1]), 4), round(float(z), 4)]


def _inside_points(S, ca, pl, n):
    """n object positions (xy) inside the container, spread along its long inner axis"""
    np = _np()
    S5 = _S5()
    lo, hi = _box_of(ca)
    lo, hi = np.asarray(lo), np.asarray(hi)
    span = hi[:2] - lo[:2]
    ax = 0 if span[0] >= span[1] else 1
    out = []
    for i in range(n):
        f = (i + 1) / (n + 1)
        loc = (lo[:2] + hi[:2]) / 2
        loc[ax] = lo[ax] + span[ax] * f
        out.append(S5._rot(math.radians(pl.yaw_deg)) @ loc + np.asarray(pl.xyz[:2]))
    return out


def _grasp_tg(S, p):
    a = S.w.asset(p.asset_id)
    app = "side" if a.size[2] > 1.4 * max(a.size[:2]) else "top"
    return {"kind": "grasp", "obj": p.prim, "local": [0, 0, 0], "approach": app}


def _drop_tg(S, ca, prim):
    if ca.container_inner:
        return S._drop_target(ca, prim)
    lo, hi = _box_of(ca, 0.0)
    return {"kind": "drop", "obj": prim, "local": [0.0, 0.0, float(ca.hi[2]) + 0.08], "approach": "top",
            "inner_lo": [lo[0], lo[1], float(ca.hi[2])], "inner_hi": [hi[0], hi[1], float(ca.hi[2])]}


def _place_near(S, src, region, center, r_c, aids, taken, gap):
    """distractors around `center` at `gap` from it (clutter); falls back to anywhere in the region"""
    np = _np()
    S5 = _S5()
    out = []
    taken = list(taken)
    for aid in aids:
        a = S.w.asset(aid)
        pt = None
        for _ in range(60):
            ang = float(S.rng.uniform(-math.pi, math.pi))
            q = np.asarray(center) + (r_c + a.radius + gap) * np.array([math.cos(ang), math.sin(ang)])
            if not region.buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M)).contains(S5._pt(q)):
                continue
            if any(np.linalg.norm(q - np.asarray(t)) < a.radius + rt + rules.OBJECT_GAP_M + 0.002 for t, rt in taken):
                continue
            pt = q
            break
        if pt is None:
            raise S5.SampleError(f"no clutter spot for {aid} on {src.name}")
        z = S.w.plane_z(src, pt) - a.lo[2] + 0.002
        out.append(S5.Placement(S.uprim(aid), aid, (round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(z), 4)),
                                round(float(S.rng.uniform(-180, 180)), 2), src.name))
        taken.append((pt, a.radius))
    return out


# share of a table containers footprint the stances item sector must hold (s5 stance need_area): 0.5 until 12-02 ->
# a 0.37 x 0.56 m tote / the shopping basket never found a stance on a 0.6 m deep table (the container is placed in the
# wider CONT_ZONE, the reach / plan checks still apply)
CONT_NEED_SHARE = 0.2
CONT_ZONE_R = (0.35, 0.80)     # container centre: wider ring than the item sector (its rim, not its centre, must be reachable)
CONT_ZONE_DEG = 80.0
ITEM_ZONE_R = (0.38, 0.72)     # items: s5 ZONE_R (0.40, 0.70) / +-60 deg is too small for container + 3 items on one table
ITEM_ZONE_DEG = 75.0           # (11-30: 'no free spot' in 40-120 of 120 draws); reach / plan checks prune the edges


def _footprint(S5, a, p, yaw):
    """the footprint s5 check_layout uses: rectangle for handles / assets wider than 0.2 m, else the bounding circle"""
    if a.handle is not None or a.size[0] > 0.2:
        return S5.rect_poly(p, yaw, a.lo, a.hi)
    return S5._pt(p).buffer(a.radius)


def _place_container(S, src, st, cid, removed, prim=None, avoid=(), zone_r=CONT_ZONE_R, zone_deg=CONT_ZONE_DEG, zone_mid_deg=0.0):
    """a container by its footprint (rectangle aligned with the table edge +-10 deg) in a wide zone in front of the
    stance, clear of `avoid` (footprints of what is already placed); returns (Placement, footprint polygon)"""
    np = _np()
    S5 = _S5()
    w = S.w
    a = w.asset(cid)
    free = w.free_region(src, removed)
    zone = S5._sector(st[:2], st[2] + math.radians(zone_mid_deg), r=zone_r, ang=zone_deg)
    reg = free.buffer(-(0.5 * min(a.size[0], a.size[1]) + 0.01)).intersection(zone)
    for q in avoid:
        reg = reg.difference(q.buffer(0.5 * min(a.size[0], a.size[1]) + rules.OBJECT_GAP_M))
    for _ in range(80):
        p = S5._sample_point(S.rng, reg)
        if p is None:
            break
        yaw = st[2] + math.pi / 2 + math.radians(float(S.rng.uniform(-10, 10))) + (math.pi / 2 if a.size[1] > a.size[0] else 0.0)
        poly = _footprint(S5, a, p, yaw)
        if free.buffer(1e-6).contains(poly.buffer(0.01)) and all(poly.distance(q) >= rules.OBJECT_GAP_M + 0.002 for q in avoid):
            z = w.plane_z(src, p) - a.lo[2] + 0.002
            pl = S5.Placement(prim or S.uprim(cid), cid, (round(p[0], 4), round(p[1], 4), round(z, 4)), round(math.degrees(yaw), 2), src.name)
            return pl, poly
    raise S5.SampleError(f"no spot: container {cid} on {src.name}")


def _place_items(S, src, st, aids, removed, polys=(), taken=()):
    """items in the stance sector, clear of the given footprints (containers) and of each other"""
    S5 = _S5()
    w = S.w
    zr = tuple(w.cfg["zone_r"]) if w.cfg.get("zone_r") else ITEM_ZONE_R   # layout.zone_r (12-09)
    region = w.free_region(src, removed).intersection(S5._sector(st[:2], st[2], r=zr, ang=ITEM_ZONE_DEG))
    out, taken = [], list(taken)
    for aid in aids:
        a = w.asset(aid)
        reg = region.buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M))
        for poly in polys:
            reg = reg.difference(poly.buffer(a.radius + rules.OBJECT_GAP_M + 0.005))
        for q, rq in taken:
            reg = reg.difference(S5._pt(q).buffer(a.radius + rq + rules.OBJECT_GAP_M))
        p = S5._sample_point(S.rng, reg)
        if p is None:
            raise S5.SampleError(f"no free spot for {aid} on {src.name}")
        z = w.plane_z(src, p) - a.lo[2] + 0.002
        yaw = float(S.rng.uniform(-180, 180))
        yr = (S.b or {}).get("item_yaw_to_robot_deg")
        if yr:     # bind.item_yaw_to_robot_deg [lo, hi]: the item's +x this far from the direction to the robot (12-16 hotel
            # lobby: a coffee cup held by its handle, handle along +x; random yaws turned it away from the arm and 1500
            # draws gave no layout)
            yaw = math.degrees(math.atan2(st[1] - p[1], st[0] - p[0])) + float(S.rng.uniform(float(yr[0]), float(yr[1])))
            yaw = (yaw + 180.0) % 360.0 - 180.0
        out.append(S5.Placement(S.uprim(aid), aid, (round(p[0], 4), round(p[1], 4), round(z, 4)), round(yaw, 2), src.name))
        taken.append((p, a.radius))
    return out


LIE_GRIP_UP_FRAC = 0.33     # place_in_upright: grasp this share of the item length above its centre (toward the top end):
                            # the fingers stay above the container rim when the item stands on the container floor
LIE_HAND_JITTER_DEG = 20.0  # ... the level hand after the turn within this of the stance -> container bearing
LIE_CONT_ZONE_R = (0.40, 0.70)   # ... and the container close in front (a level hand far out / to the side ran
LIE_CONT_ZONE_DEG = 45.0         # wrist joint 7 into its limit, s5 verify 12-05)
LIE_TRIES = 30


def _r_lie(a):
    return math.hypot(float(a.size[0]), float(a.size[2])) / 2


def _lay_items(S, src, st, mv, removed, polys, aim=None):
    """place_in_upright: re-place the movers lying on their side (roll +-90 about their x axis) with their long axis
    across the stance heading, so the hand after the in-hand turn points away from the robot (as _s_upright); the
    lying footprint (x by the long axis) clears the containers. aim: the point the turn happens over (the hand
    then points from the stance toward it). Returns (placements, {prim: roll})"""
    S5 = _S5()
    w = S.w
    free = w.free_region(src, removed)
    region = free.intersection(S5._sector(st[:2], st[2], r=ITEM_ZONE_R, ang=ITEM_ZONE_DEG))
    inner = free.buffer(-rules.PLACE_EDGE_MARGIN_M)
    out, lie, taken = [], {}, []
    for p in mv:
        a = w.asset(p.asset_id)
        # lying footprint: x across, the long axis (asset z) along the item yaw's normal (Rx(+-90): z -> -+y)
        lo2, hi2 = (float(a.lo[0]), float(a.lo[2])), (float(a.hi[0]), float(a.hi[2]))
        hw = max(abs(lo2[0]), abs(hi2[0]))
        reg = region.buffer(-(hw + rules.PLACE_EDGE_MARGIN_M))
        for poly in polys:
            reg = reg.difference(poly.buffer(hw + rules.OBJECT_GAP_M))
        for _ in range(LIE_TRIES):
            q = S5._sample_point(S.rng, reg)
            if q is None:
                break
            roll = 90.0 if S.rng.random() < 0.5 else -90.0
            # hand after the turn = Rot(x_item, -roll) (0, 0, -1): heading yaw - 90 for roll +90, yaw + 90 for roll -90
            jit = float(S.rng.uniform(-LIE_HAND_JITTER_DEG, LIE_HAND_JITTER_DEG))
            head = math.degrees(st[2]) if aim is None else math.degrees(math.atan2(aim[1] - st[1], aim[0] - st[0]))
            yaw = head + (90.0 if roll > 0 else -90.0) * (-1.0 if S.b.get("lie_hand_back") else 1.0) + jit
            yaw = (yaw + 180.0) % 360.0 - 180.0
            rect = S5.rect_poly(q, math.radians(yaw), lo2, hi2)
            if not inner.contains(rect) or any(rect.distance(poly) < rules.OBJECT_GAP_M for poly in polys) \
                    or any(rect.distance(t) < rules.OBJECT_GAP_M for t in taken):
                continue
            z = w.plane_z(src, q) + (-float(a.lo[1]) if roll > 0 else float(a.hi[1])) + 0.002
            out.append(S5.Placement(p.prim, p.asset_id, (round(q[0], 4), round(q[1], 4), round(z, 4)), round(yaw, 2), src.name))
            lie[p.prim] = roll
            taken.append(rect)
            break
        else:
            q = None
        if q is None:
            raise S5.SampleError(f"no free spot for the lying {p.asset_id} on {src.name}")
    return out, lie


def _in_stand(S, src, st, mv, stand, removed, polys):
    """the stand on the table (item zone, clear of the containers), each mover standing on its inner floor (the
    stand's container_inner lo z, else its bottom): returns (movers, stand placement)"""
    S5 = _S5()
    w = S.w
    spl = _place_items(S, src, st, [stand], removed, polys)[0]
    sa = w.asset(stand)
    floor = float((sa.container_inner or {}).get("lo", [0.0, 0.0, float(sa.lo[2])])[2])
    out = []
    for p in mv:
        a = w.asset(p.asset_id)
        z = spl.xyz[2] + floor - float(a.lo[2]) + 0.002
        out.append(S5.Placement(p.prim, p.asset_id, (spl.xyz[0], spl.xyz[1], round(z, 4)), p.yaw_deg, spl.prim))
    return out, spl


def _need(S, aids):
    return 0.6 * sum((2 * S.w.asset(x).radius + rules.OBJECT_GAP_M) ** 2 for x in aids)


def _common_geo(S, src, st, cprim=None, ca=None):
    geo = {"furniture": [src.polygon], "src_polygon": src.polygon, "src_top_z": src.top_z}
    if ca is not None:
        lo, hi = _box_of(ca)
        geo.update(box_lo=lo, box_hi=hi)
    return geo


def _s_put(S, tp):
    """movers (+ copies / distractors) on the table, a container on the table (or the floor), items already inside"""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    movers = list(b.get("objs") or [])
    distract = list(b.get("distractors") or [])
    pre = list(b.get("pre") or [])                        # STT: items already inside the container
    cid = b["container"]
    ca = w.asset(cid)
    ids = set(movers + distract + pre + [cid])
    removed = sum((w.scene_prims_of(a) for a in ids), [])
    rmax = max(w.asset(o).radius for o in movers + distract)
    need = _need(S, movers + distract) + (0.0 if ca.on_floor else CONT_NEED_SHARE * float(ca.size[0] * ca.size[1]))
    if b.get("need_area_m2") is not None:       # bind.need_area_m2: the stance pre-filter's free-sector area, set by hand
        need = float(b["need_area_m2"])         # (12-16 hotel: a 0.77 m round table, bin + can + bottle asked 0.036 m2,
                                                # no sector held it; the placement / reach / plan checks still apply)
    fx = b.get("fixed")      # bind.fixed {stance, at}: hand-set stance and poses (12-16 hotel bottles_into_bin: the robot
    if fx:                   # must face the table, and a 0.77 m round table with bin + can + bottle had no sampled layout
        if ca.on_floor or pre or distract or tp.get("lie") or b.get("stand"):
            raise S5.SampleError("put bind.fixed: a table container and movers only")
        st = fixed_stance(S, src, fx)
    else:
        st = S.stance(src, need_area=need, removed=removed, radius=min(rmax, 0.06))
    cprim = S.uprim(cid)
    floor, plc = {}, []
    if ca.on_floor:
        side = 1 if S.rng.random() < 0.5 else -1
        cxy, cyaw, _ = S._container_on_floor(st, side)
        floor[cprim] = {"asset_id": cid, "xy": [round(cxy[0], 4), round(cxy[1], 4)], "yaw_deg": round(math.degrees(cyaw), 2),
                        "z": round(w.meta.floor_z - ca.lo[2] + rules.FLOOR_SPAWN_CLEAR_M, 4), "lo": ca.lo.tolist(), "hi": ca.hi.tolist()}
        from .schema import Placement
        cpl = Placement(cprim, cid, (floor[cprim]["xy"][0], floor[cprim]["xy"][1], floor[cprim]["z"]), floor[cprim]["yaw_deg"], "floor")
    polys = []
    if not ca.on_floor:
        if fx:
            fp = fixed_placements(S, src, st, fx, prims={cid: cprim})
            _fixed_check(S, src, fp, removed, gap=float(fx.get("gap", PUSH_FIXED_GAP_M)))
            cpl = next(q for q in fp if q.asset_id == cid)
            mv = [next(q for q in fp if q.asset_id == m) for m in movers]
            cpoly = S5.rect_poly(cpl.xyz[:2], math.radians(cpl.yaw_deg), ca.lo, ca.hi)
        elif tp.get("lie"):                              # the in-hand turn happens over the container: close in front
            cpl, cpoly = _place_container(S, src, st, cid, removed, prim=cprim, zone_r=LIE_CONT_ZONE_R,
                                          zone_deg=LIE_CONT_ZONE_DEG)
            mv = _place_items(S, src, st, movers, removed, [cpoly])
        elif b.get("cont_zone_deg"):                     # FINE (12-05): container bearing window [lo, hi] deg from the
            lo_d, hi_d = (float(x) for x in b["cont_zone_deg"])   # stance heading (central targets failed the right arm)
            cpl, cpoly = _place_container(S, src, st, cid, removed, prim=cprim, zone_deg=(hi_d - lo_d) / 2,
                                          zone_mid_deg=(hi_d + lo_d) / 2)
            mv = _place_items(S, src, st, movers, removed, [cpoly])
        elif S.rng.random() < 0.5:                       # container first, items around it
            cpl, cpoly = _place_container(S, src, st, cid, removed, prim=cprim)
            mv = _place_items(S, src, st, movers, removed, [cpoly])
        else:                                            # items first, the (big) container where room is left
            mv = _place_items(S, src, st, movers, removed)
            cpl, cpoly = _place_container(S, src, st, cid, removed, prim=cprim,
                                          avoid=[S5._pt(p.xyz[:2]).buffer(w.asset(p.asset_id).radius) for p in mv])
        plc.append(cpl)
        polys.append(cpoly)
    else:
        mv = _place_items(S, src, st, movers, removed, polys)
    stand_pl = None
    if b.get("stand"):     # FINE-1 (12-05): the mover stands in a pen stand (a 1.8 cm pen lying flat is below the G2 pads)
        mv, stand_pl = _in_stand(S, src, st, mv, b["stand"], removed, polys)
        plc.append(stand_pl)
    lie = {}
    if tp.get("lie"):
        mv, lie = _lay_items(S, src, st, mv, removed, polys, aim=cpl.xyz[:2])
    plc += mv
    taken = [(p.xyz[:2], (_r_lie(w.asset(p.asset_id)) if p.prim in lie else w.asset(p.asset_id).radius)) for p in mv]   # distractors: circle
    if stand_pl is not None:
        taken.append((stand_pl.xyz[:2], w.asset(stand_pl.asset_id).radius))
    if tp.get("others_cm"):                               # SAF clutter: distractors hug the (first) mover
        region = w.free_region(src, removed)        # neighbours may sit outside the item zone (not grasped)
        for poly in polys:
            region = region.difference(poly.buffer(rules.OBJECT_GAP_M))
        a0 = w.asset(movers[0])
        plc += _place_near(S, src, region, mv[0].xyz[:2], a0.radius, distract, taken, rules.OBJECT_GAP_M + 0.005)
    else:
        plc += _place_items(S, src, st, distract, removed, polys, taken)
    # items already inside the container (STT)
    pts = _inside_points(S, ca, cpl, len(pre)) if pre else []
    for aid, q in zip(pre, pts):
        a = w.asset(aid)
        lo_box, _ = _box_of(ca)
        z = cpl.xyz[2] + lo_box[2] - a.lo[2] + 0.005
        plc.append(S5.Placement(S.uprim(aid), aid, (round(float(q[0]), 4), round(float(q[1]), 4), round(float(z), 4)), 0.0, cprim))
    # lying movers: the place happens with the turned (level) hand, outside the grasp's IRM hand classes; the turn
    # and the descent into the container are checked by primitives.expand (s5 verify), as for _s_upright
    tg = [_grasp_tg(S, p) for p in mv] + ([] if lie else [_drop_tg(S, ca, cprim)])
    geo = _common_geo(S, src, st, cprim, ca)
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": tg}], geo, floor=floor, removed=removed, primary=mv[0].xyz[:2])
    L.params["targets"] = {"container": _container_target(S, ca, cpl)}
    if lie:
        L.params["lie"] = lie
        L.params["grip_up"] = {p: float(b.get("grip_up_frac", LIE_GRIP_UP_FRAC)) * float(w.asset(a).size[2]) for p, a in
                               ((q.prim, q.asset_id) for q in mv if q.prim in lie)}
    roles = {"container": cprim}
    roles.update({f"d{i}": p.prim for i, p in enumerate(mv, 1)})
    roles.update({f"x{i}": p.prim for i, p in enumerate([p for p in plc if p not in mv and p.prim != cprim and p.support != cprim
                                                         and p is not stand_pl], 1)})
    roles.update({f"p{i}": p.prim for i, p in enumerate([p for p in plc if p.support == cprim], 1)})
    L.params["card_objs"] = roles
    L.params["answers"] = {"count": len(pre) + len(movers)}
    geo["n_inside_end"] = len(pre) + len(movers)
    return L


NEST_LIFT_CLEAR_M = 0.025   # lift: item bottom this far over the top of the stack it goes onto ...
NEST_SAG_MARGIN_M = 0.02
NEST_MIN_GAP_M = 0.01        # least radial clearance a nested pair must have at rest
NEST_FINGER_CLEAR_M = 0.012  # the pinched rim is released this far over the parent's rim (finger tips, not the wall)    # ... on top of how far the item hangs below the plan in the pinch (s1b grasp_hold sag)
NEST_GAP_M = 0.04           # gap between the round items on the desk: a rim pinch puts one finger outside the rim
NEST_XY_TOL_M = 0.012       # nest judge: the child's axis within the rest gap + this of the parent's axis
NEST_Z_TOL_M = (0.012, 0.015)   # ... and its bottom within [-lo, +hi] of the computed rest height (sitting on the rim
                                # of a bowl leaves it >= 2 cm high)


def _usd(S, aid) -> str:
    """the s0-normalised asset (object frame = placement frame)"""
    return str(S.w.ctx.art / "s0_ingest" / aid / "asset.usda")


def nest_chain(S, chain, plc):
    """per child of the chain [container, objs...]: the support z its bottom rests on when nested (world), the
    judge box of its origin in the parent's frame, and nest.rest_offset (bmkgen/nest.py) of the pair"""
    from . import nest
    S5 = _S5()
    pl = {p.asset_id: p for p in plc}
    out = []
    base = pl[chain[0]]
    pa0 = nest.profile(_usd(S, chain[0]))
    bottom_w = base.xyz[2] + pa0["z0"]                # world z of the container's bottom (spawned 2 mm up)
    np = _np()
    at = {chain[0]: np.asarray(base.xyz[:2], dtype=float)}   # where each item stands once nested (the chain moves inward)
    prev_sup = base.xyz[2]
    for par, ch in zip(chain, chain[1:]):
        r = nest.rest_offset(_usd(S, par), _usd(S, ch))
        if r is None:
            raise S5.SampleError(f"nest: {ch} does not enter {par} (nest.rest_offset)")
        if r["min_gap_m"] < NEST_MIN_GAP_M:
            s = nest.fit_scale(_usd(S, par), _usd(S, ch), NEST_MIN_GAP_M)
            raise S5.SampleError(
                f"nest: {ch} clears {par} by only {r['min_gap_m']*100:.2f} cm, under the {NEST_MIN_GAP_M*100:.1f} cm a "
                f"pinch-placed item needs" + (f"; scale {ch} to {s} of its size" if s else f"; {ch} is too wide for {par}"))
        cp = nest.profile(_usd(S, ch))
        pp = nest.profile(_usd(S, par))
        support = bottom_w + r["bottom_dz"]
        cxy = S5._rot(math.radians(pl[par].yaw_deg)) @ np.asarray(pp["c"]) + at[par]
        at[ch] = cxy - S5._rot(math.radians(pl[ch].yaw_deg)) @ np.asarray(cp["c"])    # child origin on the parent axis
        # the judge (bmk in_local_box) tests the child's AABB centre, not its origin: a bowl with its origin at the
        # bottom sat 2.4 cm above the origin-based box (12-10 ST-1 L0, in_2 never met while nested)
        oz = pp["z0"] + r["bottom_dz"] + (cp["z1"] - cp["z0"]) / 2.0   # child AABB centre in the parent frame (coaxial)
        # a rim pinch cannot ride down into the parent: the fingers are as thick as the gap between the two walls.
        # Let go once the fingers clear the parent's rim and let the child drop the last centimetres (12-11 ST-1:
        # the carried bowl jammed on the rim, shoving the parent out or tipping out of the stack)
        par_top = (base.xyz[2] if par == chain[0] else prev_sup - pp["z0"]) + pp["z1"]
        gh = (cp["z1"] - nest.RIM_GRASP_DEPTH_M) - cp["z0"]           # the pinch, over the child's own bottom
        rel = max(0.0, (par_top + NEST_FINGER_CLEAR_M) - (support + gh))
        prev_sup = support
        tol = r["min_gap_m"] + NEST_XY_TOL_M
        # the judge reads the child's AABB centre, which sits off its bore axis by as much as the handle is wide
        dbb = S5._rot(math.radians(pl[ch].yaw_deg - pl[par].yaw_deg)) @ (np.asarray(cp.get("bb") or cp["c"]) - np.asarray(cp["c"]))
        bc = [pp["c"][0] + float(dbb[0]), pp["c"][1] + float(dbb[1])]
        box = ([bc[0] - tol, bc[1] - tol, oz - NEST_Z_TOL_M[0]], [bc[0] + tol, bc[1] + tol, oz + NEST_Z_TOL_M[1]])
        # target = where the child's ORIGIN goes (primitives place_in / transit move the origin), i.e. at[ch], not the
        # parent's axis (12-10 ST-1 L2/L3: a handled mixing bowl's origin is 10 cm off its bore axis, the carried bowl
        # hit the container and shoved it 15 cm)
        out.append({"parent": par, "child": ch, "rest": r, "target": [round(float(at[ch][0]), 4), round(float(at[ch][1]), 4), round(support, 4)],
                    "release_dz": round(float(rel), 4),
                    "parent_xy": [round(float(at[par][0]), 4), round(float(at[par][1]), 4)],
                    "child_xy": [round(float(at[ch][0]), 4), round(float(at[ch][1]), 4)],
                    "box": [[round(x, 4) for x in box[0]], [round(x, 4) for x in box[1]]]})
        bottom_w = support
    return out


def _s1b_sag(S, aid: str) -> float:
    """how far the s1b grasp_hold pinch let the item hang (m); 0 when the test did not run"""
    import json as _json
    f = S.w.ctx.art / "s1b_physics" / f"{aid}.json"
    try:
        gs = ((_json.loads(f.read_text()).get("tests") or {}).get("grasp_hold") or {}).get("grasps") or []
    except Exception:  # noqa: BLE001 - no s1b: the default clearance
        return 0.0
    return max([float(g.get("sag_mm") or 0.0) for g in gs] or [0.0]) / 1000.0


def _nest_selfcheck(S, chain, plc, geo, lc, table):
    """the three things a nest_in layout has to get right, checked here instead of in a 30-minute sim round (12-11):
    the child's bore axis lands on its parent's, its seated AABB centre is inside the judge box, and the lift carries
    its bottom over the rim it passes (sag included)."""
    from . import nest
    S5 = _S5()
    np = _np()
    pl = {p.asset_id: p for p in plc}
    for i, c in enumerate(chain, 1):
        par, ch = c["parent"], c["child"]
        pp, cp = nest.profile(_usd(S, par)), nest.profile(_usd(S, ch))
        pxy = np.asarray(c["parent_xy"], float)
        axis_p = S5._rot(math.radians(pl[par].yaw_deg)) @ np.asarray(pp["c"]) + pxy
        axis_c = S5._rot(math.radians(pl[ch].yaw_deg)) @ np.asarray(cp["c"]) + np.asarray(c["target"][:2], float)
        d = float(np.linalg.norm(axis_c - axis_p))
        if d > max(0.004, float(c["rest"]["min_gap_m"])):
            raise S5.SampleError(f"nest selfcheck: {ch} is placed {d*100:.1f} cm off {par}'s bore axis "
                                 f"(radial gap {c['rest']['min_gap_m']*100:.1f} cm): it would hit the rim")
        lo, hi = geo.get(f"nest_lo_{i}"), geo.get(f"nest_hi_{i}")
        if lo and hi:
            dbb = S5._rot(math.radians(pl[ch].yaw_deg - pl[par].yaw_deg)) @ (np.asarray(cp.get("bb") or cp["c"]) - np.asarray(cp["c"]))
            q = S5._rot(-math.radians(pl[par].yaw_deg)) @ (axis_c - pxy) + dbb      # dbb is already in the parent frame
            qz = pp["z0"] + float(c["rest"]["bottom_dz"]) + (cp["z1"] - cp["z0"]) / 2.0
            m = min(q[0] - lo[0], hi[0] - q[0], q[1] - lo[1], hi[1] - q[1], qz - lo[2], hi[2] - qz)
            if m < 0.002:
                raise S5.SampleError(f"nest selfcheck: seated {ch} sits {m*100:.1f} cm inside its judge box "
                                     f"(centre {[round(float(q[0]), 4), round(float(q[1]), 4), round(qz, 4)]}, {lo} .. {hi})")
        bot = table + float(lc[ch]["dz"])
        top = pl[par].xyz[2] + pp["z1"] if i == 1 else chain[i - 2]["target"][2] + float(S.w.asset(par).size[2])
        if bot - top < 0.01:
            raise S5.SampleError(f"nest selfcheck: {ch} is carried {(bot-top)*100:.1f} cm over {par}'s rim "
                                 f"(lift {float(lc[ch]['dz'])*100:.1f} cm, sag margin {float(lc[ch]['clear_m'])*100:.1f} cm)")


def _s_nest(S, tp):
    """fixed poses (bind.fixed), container + movers on src; targets.nest[aid] = analytic rest support (nest_chain)"""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    movers = list(b.get("objs") or [])
    cid = b["container"]
    ca = w.asset(cid)
    removed = sum((w.scene_prims_of(a) for a in set(movers + [cid])), [])
    fx = b.get("fixed")
    if not fx:
        raise S5.SampleError("nest_in needs bind.fixed {stance, at}")
    st = fixed_stance(S, src, fx)
    cprim = S.uprim(cid)
    plc = fixed_placements(S, src, st, fx, prims={cid: cprim}, centre=bool(fx.get("centre", False)))
    free = w.free_region(src, removed)

    def fp(p):          # nested items are round: their circle, not the circumscribed circle of the bbox (sqrt 2 larger)
        a = w.asset(p.asset_id)
        return S5._pt(p.xyz[:2]).buffer(0.5 * float(max(a.size[0], a.size[1])))
    for p in plc:                                    # on the table, clear of each other (the poses are hand-made)
        poly = fp(p)
        if not free.buffer(1e-6).contains(poly):
            raise S5.SampleError(f"nest: {p.asset_id} at {p.xyz[:2]} is not on {src.name} (footprint {tuple(round(v, 3) for v in poly.bounds)}, "
                                 f"free {tuple(round(v, 3) for v in free.bounds)})")
    for i, p in enumerate(plc):
        for q in plc[i + 1:]:
            if fp(p).distance(fp(q)) < NEST_GAP_M:
                raise S5.SampleError(f"nest: {p.asset_id} and {q.asset_id} overlap")
    chain = nest_chain(S, [cid] + movers, plc)
    mv = [p for p in plc if p.prim != cprim]
    mv.sort(key=lambda p: movers.index(p.asset_id))
    tg = [_grasp_tg(S, p) for p in mv] + [_drop_tg(S, ca, cprim)]
    geo = _common_geo(S, src, st, cprim, ca)
    for i, c in enumerate(chain, 1):
        geo[f"nest_lo_{i}"], geo[f"nest_hi_{i}"] = c["box"]
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": tg}], geo, removed=removed, primary=mv[0].xyz[:2])
    L.params["targets"] = {"container": _container_target(S, ca, plc[[p.prim for p in plc].index(cprim)]),
                           "nest": {c["child"]: c["target"] for c in chain}}
    L.params["nest"] = [{k: c[k] for k in ("parent", "child", "rest")} for c in chain]
    L.params["round_footprint"] = [p.prim for p in plc]          # s5 clearance: true circles of the round items
    L.params["min_object_gap_m"] = NEST_GAP_M
    L.params["transit_obj_center"] = True
    # oracle place fix (oracle_server place_fix): each child goes where its parent measurably is, not where the plan
    # put it (12-10 ST-1 L0: the mid bowl settled 1.5 cm off the big bowl's axis, the small bowl landed on its wall)
    prim_of = {p.asset_id: p.prim for p in plc}
    L.params["nest_ref"] = {c["child"]: {"obj": prim_of[c["parent"]].rsplit("/", 1)[-1], "xy": c["parent_xy"],
                                         # release over the rim only when the fingers need it: a 0 here
                                         # replaced the default 3 cm release height AND the drop (12-14 review)
                                         **({"release_dz": c["release_dz"]} if c["release_dz"] > 0 else {}),
                                         "min_gap_m": c["rest"]["min_gap_m"],     # s6 nest gate axis tolerance
                                         "held": prim_of[c["child"]].rsplit("/", 1)[-1], "held_xy": c["child_xy"]}
                            for c in chain}
    # lift, per item: its bottom clears the top of the stack it goes onto (the container's rim, then the items nested
    # so far) - one height for all put the hand of the first mixing bowl 27 cm up, out of reach (12-10 ST-1 L2)
    top = plc[[p.prim for p in plc].index(cprim)].xyz[2] + float(ca.hi[2])
    table = w.plane_z(src, mv[0].xyz[:2])
    lc = {}
    for c in chain:
        # a rim-pinched bowl hangs below where the plan puts it (s1b sag): without that margin the carried bowl
        # scraped the container's rim and shoved it 15 cm (12-11 ST-1 L2 / L3)
        clear = max(NEST_LIFT_CLEAR_M, _s1b_sag(S, c["child"]) + NEST_SAG_MARGIN_M)
        dz = round(top - table + clear, 4)
        lc[c["child"]] = {"dz": dz, "carry": [0.0, 0.0, dz], "clear_m": round(clear, 4)}
        top = max(top, c["target"][2] + float(w.asset(c["child"]).size[2]))
    L.params["lift_carry"] = lc
    _nest_selfcheck(S, chain, plc, geo, lc, table)
    roles = {"container": cprim}
    roles.update({f"d{i}": p.prim for i, p in enumerate(mv, 1)})
    L.params["card_objs"] = roles
    return L


CLOTH_ZONE_R = (0.48, 0.70)    # cloth centre: distance from the stance (top-down reach of the G2 right arm at table height)
CLOTH_ZONE_DEG = 30.0
CLOTH_YAW_JITTER_DEG = 8.0
CLOTH_NEED_AREA = 0.03       # stance prefilter (s5 item sector 0.40-0.70 m): the towel itself is placed by _place_rect in its own
                             # zone; its 0.11 m2 never fits the item sector of a tea-room table (best 0.06, 12-05)


CLOTH_FWD, CLOTH_LAT = (0.46, 0.62), (-0.06, 0.06)   # towel centre in the stance frame (m ahead, m to the left)
CLOTH_FOLD_FWD = (0.48, 0.70)                        # fold: the cloth centre's band ahead of the stance
CONT_FWD, CONT_LAT = (0.42, 0.70), (-0.50, -0.25)    # container centre (right of the towel; release reach is checked by genie IK)


def _box_zone(st, fwd, lat):
    """world polygon of the stance-frame box fwd x lat (x ahead, y to the left)"""
    from shapely.geometry import Polygon
    c, s_ = math.cos(st[2]), math.sin(st[2])
    pts = [(fx, ly) for fx, ly in ((fwd[0], lat[0]), (fwd[1], lat[0]), (fwd[1], lat[1]), (fwd[0], lat[1]))]
    return Polygon([(st[0] + c * fx - s_ * ly, st[1] + s_ * fx + c * ly) for fx, ly in pts])


CLOTH_FOLD_EDGE_M = 0.05
CLOTH_EDGE_MAX_M = 0.50       # stance at most this far from the table edge: the G2 top-down reach at table height ends at
                              # ~0.65 m ahead of the base (tools/cloth_reachmap.py, 12-05), the towel lies >= its half size in


# How far ahead of the base the right hand still reaches, by the height it has to reach it at: (z, max fwd), measured
# with tools/cloth_reachmap.py over the 0.766 m meeting table on 12-11 (G2, the cloth tasks' leant body, y -0.40..-0.10,
# the lateral band a container sits in). The hand keeps 0.70 m up to ~1.03 m and then loses 5 cm per 4 cm of height, so
# a deep basket costs forward reach twice over: its rim is higher AND its centre must sit further from the table edge.
CONT_REACH_BY_Z = ((1.03, 0.70), (1.07, 0.65), (1.15, 0.60))
CONT_RELEASE_CLEAR_M = 0.04   # the hand clears the rim by this much when it lets the cloth go
CONT_REACH_MARGIN_M = 0.03


def _cont_reach_fwd(z):
    for zt, fwd in CONT_REACH_BY_Z:
        if z <= zt:
            return fwd
    return CONT_REACH_BY_Z[-1][1]


def _cont_release_z(S, src, ca):
    """the height the hand releases the cloth at: the container's rim on the surface, plus clearance"""
    poly = src.polygon
    c = [sum(x[0] for x in poly) / len(poly), sum(x[1] for x in poly) / len(poly)]
    return float(S.w.plane_z(src, c)) + float(ca.size[2]) + CONT_RELEASE_CLEAR_M


def _cont_edge_max(S, src, ca):
    """how far from the table edge the stance may be so that a container of asset `ca` fits between the edge and the
    right arm's reach at the release height: its centre must clear the edge by half its short side (_place_rect buffers
    the free region by that much) and still sit within the reach. Without this a 0.40 x 0.35 m basket needs its centre
    0.67 m ahead while the arm stops at 0.65, and s5 draws 1500 times for nothing ('sample: no spot', 12-11)."""
    half = 0.5 * float(min(ca.size[0], ca.size[1]))
    return min(CLOTH_EDGE_MAX_M, _cont_reach_fwd(_cont_release_z(S, src, ca)) - half - CONT_REACH_MARGIN_M)


def _cloth_stance(S, src, removed, max_edge=None):
    """a stance close to the table edge (rules.STANCE_TO_EDGE_M offers 0.35-0.60 m)"""
    S5 = _S5()
    from shapely.geometry import Point, Polygon
    lim = CLOTH_EDGE_MAX_M if max_edge is None else float(max_edge)
    edge = Polygon(src.polygon).exterior
    best = None
    for _ in range(40):
        st = S.stance(src, need_area=CLOTH_NEED_AREA, removed=removed, radius=0.06)
        d = edge.distance(Point(st[0], st[1]))
        best = d if best is None else min(best, d)
        if d <= lim:
            return st
    # the closest the stance search got is what says whether the limit is reachable at all (the G2 base is 0.75 m deep,
    # so a stance nearer than ~0.4 m would clip the table): without it the count alone cannot tell "too strict" from
    # "this table has no near stance" (12-11)
    raise S5.SampleError(f"no stance within {lim:.2f} m of the edge of {src.name} (closest {best:.2f} m)")


def _place_rect(S, src, st, aid, removed, zone, yaw, avoid=(), prim=None, tries=120, edge=0.01):
    """an asset by its rectangle footprint at a given yaw inside zone (polygon), clear of `avoid` footprints"""
    S5 = _S5()
    w = S.w
    a = w.asset(aid)
    free = w.free_region(src, removed)
    reg = free.buffer(-(0.5 * min(a.size[0], a.size[1]))).intersection(zone)
    # clearing  by the SHORT half is only enough when the short side faces it. A 0.321 x 0.194 m basket lies
    # with its LONG side along the table edge, which is the side that faces the cloth beside it, so points that the
    # region allowed were then thrown out by the exact gap check below: 43 of 82 draws (12-11). The long half is
    # conservative and costs a sliver of a region this already-narrow.
    for q in avoid:
        reg = reg.difference(q.buffer(0.5 * max(a.size[0], a.size[1]) + rules.OBJECT_GAP_M))
    for _ in range(tries):
        p = S5._sample_point(S.rng, reg)
        if p is None:
            break
        poly = S5.rect_poly(p, yaw, a.lo, a.hi)
        if free.buffer(1e-6).contains(poly.buffer(edge)) and all(poly.distance(q) >= rules.OBJECT_GAP_M + 0.002 for q in avoid):
            z = w.plane_z(src, p) - a.lo[2] + 0.002
            return S5.Placement(prim or S.uprim(aid), aid, (round(p[0], 4), round(p[1], 4), round(z, 4)),
                                round(math.degrees(yaw), 2), src.name), poly
    raise S5.SampleError(f"no spot: {aid} on {src.name}")



def _fold_hold(w) -> int:
    """steps held at the release pose with the jaws shut (layout.cloth_fold_hold_n)"""
    import bmkgen.primitives as _pr
    return int((w.ctx.p.raw.get("layout") or {}).get("cloth_fold_hold_n", _pr.CLOTH_FOLD_HOLD_N))


def _fold_over(w) -> float:
    """how far past the near corner the far one is laid (layout.cloth_fold_over_m, m).

    A corner released on the fold line can spring back: 12-12 dt_pants L0, with the 1 cm default, had both pairs
    within 3.4 cm at t=37.5 s and the cuff pair back out at 9.1 cm by t=42.5. That was one draw, and two attempts to
    generalise it both went wrong -- read the [dfm_cloth] note in bmkgen/data/field_notes.md before trusting a
    number here. What the 12-13 measurement does support, on the axis the judge uses: overshoot is worth a
    centimetre or two and no more. Past that it is flat in the result, on a towel and on trousers alike, so a fold
    that misses by more than a centimetre is not an overshoot that wants raising. The overshoot also travels
    TOWARDS the robot, so the placer has to leave that much more table in front (see _s_cloth_flat)."""
    import bmkgen.primitives as _pr
    return float((w.ctx.p.raw.get("layout") or {}).get("cloth_fold_over_m", _pr.CLOTH_FOLD_OVER_M))


def _cloth_cfg(S, tp, cpl, ca=None, kpl=None):
    """layout.params.cloth (judge signals, bmkgen/cloth.py) for the towel placement cpl (+ container kpl / asset ca)"""
    a = S.w.asset(cpl.asset_id)
    c = {"mode": tp["cloth_mode"], "center": [cpl.xyz[0], cpl.xyz[1]], "yaw_deg": cpl.yaw_deg,
         "half": [round(float(a.size[0]) / 2, 4), round(float(a.size[1]) / 2, 4)], "top_z": round(float(cpl.xyz[2] + float(a.lo[2])), 4)}
    if tp["cloth_mode"] == "fold":
        c["fold_axis"] = "y"
        c["fold_over_m"] = _fold_over(S.w)
        c["fold_hold_n"] = _fold_hold(S.w)
    if kpl is not None:
        c["container"] = kpl.prim
        lo, hi = _box_of(ca)
        c["box_lo"], c["box_hi"] = [round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]
        inner = ca.container_inner or {"lo": list(ca.lo), "hi": list(ca.hi)}
        ilo, ihi = inner["lo"], inner["hi"]
        c["disc"] = {"local": [round((ilo[0] + ihi[0]) / 2, 4), round((ilo[1] + ihi[1]) / 2, 4)],
                     "r": round(0.5 * min(ihi[0] - ilo[0], ihi[1] - ilo[1]), 4)}
    return c


def _s_cloth_put(S, tp):
    """FEM towel (rigid proxy for s5) flat on the table in front of the stance, a container beside it"""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    tid, cid = b["obj"], b["container"]
    ta, ca = w.asset(tid), w.asset(cid)
    removed = sum((w.scene_prims_of(x) for x in (tid, cid)), [])
    st = _cloth_stance(S, src, removed, max_edge=_cont_edge_max(S, src, ca))
    yaw = st[2] + math.pi / 2 + math.radians(float(S.rng.uniform(-CLOTH_YAW_JITTER_DEG, CLOTH_YAW_JITTER_DEG)))
    # both inside the right arm's top-down reach (tools/cloth_reachmap.py, waist leant -0.45: base y -0.40 .. 0.05):
    # the towel ahead, the container on the right of it
    # layout.cloth_lat moves the cloth off the stance centre line. Pushing it FORWARD to clear the container is what
    # breaks first: the cloth zone and the container zone overlap laterally, and a cloth far enough forward to leave
    # the container room is past the arm's approach via-points (cloth approach right: no via route, 12-11). Moving
    # it sideways buys the same room at no forward cost.
    clat = tuple(float(x) for x in ((w.ctx.p.raw.get("layout") or {}).get("cloth_lat") or CLOTH_LAT))
    tpl, tpoly = _place_rect(S, src, st, tid, removed, _box_zone(st, (CLOTH_FWD[0], float((w.ctx.p.raw.get("layout") or {}).get("cloth_fwd_max", CLOTH_FWD[1]))), clat), yaw, edge=0.03)
    cyaw = st[2] + math.radians(float(S.rng.uniform(-10, 10))) + (math.pi / 2 if ca.size[0] > ca.size[1] else 0.0)
    # never draw a container centre the right arm cannot reach at the rim: before 12-11 the zone ran to 0.70 m while
    # the hand stops at 0.65, so most draws were spent on spots the genie IK check would reject one round later
    cfwd = min(float((w.ctx.p.raw.get("layout") or {}).get("cont_fwd_max", CONT_FWD[1])),
               _cont_reach_fwd(_cont_release_z(S, src, ca)))
    # layout.cont_lat: how far to the right of the stance the container may sit. On a table whose near edge the base
    # cannot get within 0.48 m of, the cloth and the container share one 12 cm deep strip, and the only budget left is
    # lateral -- which is also where the right arm's reach runs out, so it is worth tuning rather than fixing (12-11)
    klat = tuple(float(x) for x in ((w.ctx.p.raw.get("layout") or {}).get("cont_lat") or CONT_LAT))
    cpl, cpoly = _place_rect(S, src, st, cid, removed, _box_zone(st, (CONT_FWD[0], cfwd), klat), cyaw, avoid=[tpoly])
    top = tpl.xyz[2] + float(ta.lo[2])
    tgt = _container_target(S, ca, cpl)
    # reach prefilter on the pinch only: the release above the container is decided by the genie IK check (s5 verify)
    sites = [{"stance": S5._st(st), "targets": [
        {"kind": "cloth_grasp", "obj": None, "xyz": [tpl.xyz[0], tpl.xyz[1], round(top + 0.03, 4)], "approach": "top"}]}]
    geo = _common_geo(S, src, st)
    L = S._layout(st, [tpl, cpl], sites, geo, removed=removed, primary=tpl.xyz[:2])
    L.params["targets"] = {"container": tgt}
    L.params["cloth"] = _cloth_cfg(S, tp, tpl, ca, cpl)
    L.params["card_objs"] = {"obj": tpl.prim, "container": cpl.prim}
    return L


def _s_cloth_flat(S, tp):
    """FEM towel spread flat in front of the stance, long side across (fold: the far edge comes onto the near one)"""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    tid = b["obj"]
    ta = w.asset(tid)
    removed = w.scene_prims_of(tid)
    st = _cloth_stance(S, src, removed)
    yaw = st[2] + math.pi / 2 + math.radians(float(S.rng.uniform(-CLOTH_YAW_JITTER_DEG, CLOTH_YAW_JITTER_DEG)))
    # >= CLOTH_FOLD_EDGE_M from the table edges: the fold drags the bottom layer towards the robot (12-05 L0: the near
    # edge lay 0-3 cm from the edge, went over it and the towel slid onto the floor)
    # towel centre 0.48-0.70 m out: the far pinches of a fold on a tall table are out of top-down reach at 0.58+ (12-10 sr33
    # DFM-2: 0 of 1500 layouts; 10 cm closer plans), the s5 host fold check (reach_check.cloth_fold) drops the far ones
    # layout.cloth_fold_fwd moves the whole band out: the overshoot eats table in FRONT of the cloth, and on a table
    # whose near edge the stance already hugs, the only room left is further out (12-13 dt_pants: over 4.5 cm emptied
    # the zone, 1416/1500 "no spot", with the band still starting at 0.48)
    fwd = tuple(float(x) for x in ((w.ctx.p.raw.get("layout") or {}).get("cloth_fold_fwd") or CLOTH_FOLD_FWD))
    tpl, _ = _place_rect(S, src, st, tid, removed, S5._sector(st[:2], st[2], r=fwd, ang=22.0), yaw,
                           edge=CLOTH_FOLD_EDGE_M + _fold_over(w))
    top = tpl.xyz[2] + float(ta.lo[2])
    hx, hy = float(ta.size[0]) / 2, float(ta.size[1]) / 2
    c, s_ = math.cos(math.radians(tpl.yaw_deg)), math.sin(math.radians(tpl.yaw_deg))
    tg = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            lx, ly = sx * (hx - 0.02), sy * (hy - 0.02)
            tg.append({"kind": "cloth_grasp", "obj": None, "approach": "top",
                       "xyz": [round(tpl.xyz[0] + c * lx - s_ * ly, 4), round(tpl.xyz[1] + s_ * lx + c * ly, 4), round(top + 0.03, 4)]})
    sites = [{"stance": S5._st(st), "targets": tg}]
    geo = _common_geo(S, src, st)
    L = S._layout(st, [tpl], sites, geo, removed=removed, primary=tpl.xyz[:2])
    L.params["cloth"] = _cloth_cfg(S, tp, tpl)
    L.params["card_objs"] = {"obj": tpl.prim}
    return L


def _s_observe(S, tp):
    """objects on a table in front of the robot (start = the stance); copies of count_obj drawn per layout"""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    objs = list(b.get("objs") or [])
    n = 0
    if b.get("count_obj"):
        lo_n, hi_n = b.get("count", [2, 4])
        n = int(S.rng.integers(lo_n, hi_n + 1))
        objs = [b["count_obj"]] * n + objs
    removed = sum((w.scene_prims_of(a) for a in set(objs)), [])
    rmax = max(w.asset(o).radius for o in objs)
    st = S.stance(src, need_area=_need(S, objs), removed=removed, radius=rmax)
    plc = _place_items(S, src, st, objs, removed)
    geo = _common_geo(S, src, st)
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": []}], geo, removed=removed, primary=plc[0].xyz[:2])
    L.params["card_objs"] = {} if b.get("count_obj") else {f"o{i}": p.prim for i, p in enumerate(plc, 1)}
    L.params["answers"] = {"count": n, "clarify": b.get("clarify_text", "您指的是哪一个？")}
    geo["answer"] = n
    return L


def _s_clear(S, tp):
    """plate on the table with the blocker on it, the object beside; aside spot on the same table"""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    cid, oid, bid = b["container"], b["obj"], b["blocker"]
    ca, oa, ba = w.asset(cid), w.asset(oid), w.asset(bid)
    removed = sum((w.scene_prims_of(a) for a in {cid, oid, bid}), [])
    st = S.stance(src, need_area=_need(S, [cid, oid, bid]), removed=removed, radius=oa.radius)
    cprim = S.uprim(cid)
    cpl, cpoly = _place_container(S, src, st, cid, removed, prim=cprim)
    pc = [cpl]
    mv = _place_items(S, src, st, [oid], removed, [cpoly])
    q = _inside_points(S, ca, pc[0], 1)[0]
    lo_box, _ = _box_of(ca)
    z = pc[0].xyz[2] + lo_box[2] - ba.lo[2] + 0.004
    bl = S5.Placement(S.uprim(bid), bid, (round(float(q[0]), 4), round(float(q[1]), 4), round(float(z), 4)), 0.0, cprim)
    plc = pc + mv + [bl]
    # aside: a free spot on the table, away from the plate and the object
    region = w.free_region(src, removed).buffer(-(ba.radius + rules.PLACE_EDGE_MARGIN_M)).intersection(S5._sector(st[:2], st[2]))
    region = region.difference(cpoly.buffer(ba.radius + 0.20))       # aside >= 20 cm off the plate (card: within 10 cm)
    for p, r in _taken(S, mv):
        region = region.difference(S5._pt(p).buffer(r + ba.radius + rules.OBJECT_GAP_M))
    g = S5._sample_point(S.rng, region)
    if g is None:
        raise S5.SampleError(f"no aside spot on {src.name}")
    gz = w.plane_z(src, g)
    tg = [_grasp_tg(S, bl), {"kind": "place", "obj": None, "xyz": [g[0], g[1], gz - ba.lo[2] + 0.01], "approach": "top"},
          _grasp_tg(S, mv[0]), _drop_tg(S, ca, cprim)]
    geo = _common_geo(S, src, st, cprim, ca)
    geo["aside_xy"] = [round(g[0], 4), round(g[1], 4)]
    geo["plate_xy"] = [cpl.xyz[0], cpl.xyz[1]]
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": tg}], geo, removed=removed, primary=mv[0].xyz[:2])
    L.params["targets"] = {"aside": [round(g[0], 4), round(g[1], 4), round(gz, 4)], "container": _container_target(S, ca, pc[0])}
    L.params["card_objs"] = {"container": cprim, "obj": mv[0].prim, "blocker": bl.prim}
    return L


def _s_sort(S, tp):
    """two containers and two items on one table"""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    c1, c2, o1, o2 = b["c1"], b["c2"], b["obj"], b["obj2"]
    ids = [c1, c2, o1, o2] + list(b.get("distractors") or [])
    removed = sum((w.scene_prims_of(a) for a in set(ids)), [])
    st = S.stance(src, need_area=_need(S, ids), removed=removed, radius=max(w.asset(o1).radius, w.asset(o2).radius))
    p1, p2 = S.uprim(c1), S.uprim(c2)
    pa, poly_a = _place_container(S, src, st, c1, removed, prim=p1)
    pb, poly_b = _place_container(S, src, st, c2, removed, prim=p2, avoid=[poly_a])
    pc = [pa, pb]
    mv = _place_items(S, src, st, [o1, o2] + list(b.get("distractors") or []), removed, [poly_a, poly_b])
    plc = pc + mv
    tg = [_grasp_tg(S, mv[0]), _drop_tg(S, w.asset(c1), p1), _grasp_tg(S, mv[1]), _drop_tg(S, w.asset(c2), p2)]
    geo = _common_geo(S, src, st)
    l1, h1 = _box_of(w.asset(c1))
    l2, h2 = _box_of(w.asset(c2))
    geo.update(box1_lo=l1, box1_hi=h1, box2_lo=l2, box2_hi=h2)
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": tg}], geo, removed=removed, primary=mv[0].xyz[:2])
    L.params["targets"] = {"c1": _container_target(S, w.asset(c1), pc[0]), "c2": _container_target(S, w.asset(c2), pc[1])}
    L.params["card_objs"] = {"c1": p1, "c2": p2, "obj": mv[0].prim, "obj2": mv[1].prim,
                             **{f"x{i}": p.prim for i, p in enumerate(mv[2:], 1)}}
    return L


def _s_mem_report(S, tp):
    """one of `choices` (drawn per layout) + distractors on table A in front of the robot; stance at table B"""
    S5 = _S5()
    w, b = S.w, S.b
    src, dst = S.surf("src"), S.surf("dst")
    choice = b["choices"][int(S.rng.integers(len(b["choices"])))]
    objs = [choice] + list(b.get("distractors") or [])
    removed = sum((w.scene_prims_of(a) for a in set(objs + list(b["choices"]))), [])
    rmax = max(w.asset(o).radius for o in objs)
    st = S.stance(src, need_area=len(objs) * (2 * rmax + rules.OBJECT_GAP_M) ** 2, removed=removed, radius=rmax)
    plc = S.place_objs(src, st, objs, removed)
    st2 = S.stance(dst)
    geo = _common_geo(S, src, st)
    geo.update(dst_polygon=dst.polygon, answer=choice, furniture=[src.polygon, dst.polygon])
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": []}, {"stance": S5._st(st2), "targets": []}], geo,
                  removed=removed, primary=plc[0].xyz[:2])
    L.params["card_objs"] = {"seen": plc[0].prim}
    L.params["answers"] = {"seen": choice}
    return L


def _s_mem_return(S, tp):
    """object on table A; goal on table B; then back to the exact start spot on A"""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src, dst = S.surf("src"), S.surf("dst")
    aid = b["obj"]
    a = w.asset(aid)
    removed = w.scene_prims_of(aid)
    st1 = S.stance(src, need_area=0.005, removed=removed, radius=a.radius)
    plc = S.place_objs(src, st1, [aid], removed)
    st2 = S.stance(dst, need_area=0.005, removed=removed, radius=a.radius)
    region = w.free_region(dst, removed).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M)).intersection(S5._sector(st2[:2], st2[2]))
    g = S5._sample_point(S.rng, region)
    if g is None:
        raise S5.SampleError(f"no goal spot on {dst.name}")
    gz = w.plane_z(dst, g)
    o = plc[0].xyz
    app = "side" if a.size[2] > 1.4 * max(a.size[:2]) else "top"
    sites = [{"stance": S5._st(st1), "targets": [{"kind": "grasp", "obj": plc[0].prim, "local": [0, 0, 0], "approach": app}]},
             {"stance": S5._st(st2), "targets": [{"kind": "place", "obj": None, "xyz": [g[0], g[1], gz - a.lo[2] + 0.01], "approach": "top"}]},
             {"stance": S5._st(st1), "targets": [{"kind": "place", "obj": None, "xyz": [o[0], o[1], o[2] + 0.008], "approach": "top"}]}]
    geo = {"goal_polygon": dst.polygon, "goal_top_z": dst.top_z, "goal_xy": [round(g[0], 4), round(g[1], 4)],
           "src_polygon": src.polygon, "src_top_z": src.top_z, "origin_xy": [o[0], o[1]],
           "furniture": [src.polygon, dst.polygon]}
    L = S._layout(st1, plc, sites, geo, removed=removed, primary=o[:2])
    L.params["targets"] = {"dst": [round(g[0], 4), round(g[1], 4), round(gz, 4)],
                           "home": [o[0], o[1], round(w.plane_z(src, o[:2]), 4)]}
    L.params["card_objs"] = {"obj": plc[0].prim}
    return L


def _irm_place_and_stance(S, src, aid, removed, tries=40, kind="grasp"):
    """surfaces without a geometric stance candidate (north wall shelves, the middle gondola of the store: s5 found
    none, while the IRM finds stances there for the place_on tasks): put the item anywhere on the free surface, then an
    IRM stance that reaches its grasp. Returns (Placement, stance (x, y, yaw rad))"""
    S5 = _S5()
    w = S.w
    M = w.irm_map()
    if M is None:
        raise S5.SampleError(f"no stance at {src.name} (and no IRM)")
    from . import irm as I
    a = w.asset(aid)
    reg = w.free_region(src, removed).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M))
    for _ in range(tries):
        p = S5._sample_point(S.rng, reg)
        if p is None:
            break
        yaw = float(S.rng.uniform(-180, 180))
        z = w.plane_z(src, p) - a.lo[2] + 0.002
        tg = I.Target.from_grasp_step(w.grasp_step(aid, (p[0], p[1], z), yaw))
        if kind == "place":           # nav_goto: a stance at the surface = one that could put the item down there
            from . import primitives as PR
            hand_dz = tg.obj["bottom_offset"] + PR.RELEASE_DZ_M + tg.obj["off"][2]
            tg = I.Target(xyz=[p[0], p[1], src.top_z + hand_dz], kind="place", frames=tg.frames)
        cands = M.stances([tg], grid=w.grid, fp=w.fp, k=S5.IRM_TOP, scene=w.scene(), walkable=w.on_main,
                          scene_top=S5.IRM_SCENE_TOP, robust=True, bearing=S.bearing(p))
        if cands:
            _, st = S._irm_pick(cands, p)
            pl = S5.Placement(S.uprim(aid), aid, (round(p[0], 4), round(p[1], 4), round(z, 4)), round(yaw, 2), src.name)
            return pl, st
    raise S5.SampleError(f"no IRM stance for {aid} on {src.name}")


def _face_stance(S, src, aid, removed, tries=60, face=True, dist=None):
    """nav_goto on surfaces without a stance candidate: the item anywhere on the free surface, the robot base on the main
    walkable area 0.05-0.55 m beyond its front edge distance, facing the item, footprint clear of the scene. Navigation
    needs no arm reach, so no IRM (the IRM found no grasp / place stance at the middle gondola and shelf 1)."""
    np = _np()
    S5 = _S5()
    w = S.w
    a = w.asset(aid)
    reg = w.free_region(src, removed).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M))
    front = float(w.fp.front)
    for _ in range(tries):
        p = S5._sample_point(S.rng, reg)
        if p is None:
            break
        for _ in range(30):
            ang = float(S.rng.uniform(-math.pi, math.pi))
            # dist (bind.face_dist, nav_point only, 12-09 gym: both small tables against the wall): stop this far beyond the
            # front edge distance instead, on open floor facing the landmark; the GOTO_DIST_M reach check is then skipped
            lo_d, hi_d = dist or (0.10, 0.60)
            r = a.radius + front + float(S.rng.uniform(lo_d, hi_d))
            q = (p[0] + r * math.cos(ang), p[1] + r * math.sin(ang))
            yaw = math.atan2(p[1] - q[1], p[0] - q[0])
            if not face:                  # side-on to the item (along a narrow aisle): the card checks no heading
                yaw += float(S.rng.choice([-1.0, 1.0])) * math.pi / 2
            if not w.on_main(q):
                continue
            if w.grid.rect_clearance(q, yaw, w.fp) < rules.ROBOT_START_CLEARANCE_M + 0.03:
                continue
            if dist is None and max(math.hypot(p[0] - q[0], p[1] - q[1]) - a.radius, 0.0) > GOTO_DIST_M:
                continue
            z = w.plane_z(src, p) - a.lo[2] + 0.002
            pl = S5.Placement(S.uprim(aid), aid, (round(p[0], 4), round(p[1], 4), round(z, 4)),
                              round(float(S.rng.uniform(-180, 180)), 2), src.name)
            return pl, (float(q[0]), float(q[1]), float(yaw))
    raise S5.SampleError(f"no clear stance facing {aid} on {src.name}")


GOTO_DIST_M = 0.85     # nav_goto: oracle stance to the landmark box (the card allows NAV_REACH_M)
GOTO_FACE_DEG = 20.0   # nav_goto: oracle stance heading to the landmark (the card allows NAV_FACE_DEG)
NAV_REACH_M = 1.0
NAV_FACE_DEG = 30.0


CROSS_DEPTH_M = 0.15      # nav_cross: the strip polygon the base centre must enter, grown this much along the route


def _s_cross(S, tp):
    """_s_goto (point) + the strip polygon: s5 check_layout rejects layouts whose planned path does not cross it
    (layout params must_cross), the card adds a 'crossed' step"""
    x0, y0, x1, y1 = (float(v) for v in S.b["cross"])
    L = _s_goto(S, tp)
    poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    L.params["must_cross"] = poly
    L.params["geo"]["cross_poly"] = poly
    return L


def _s_goto(S, tp):
    """landmark item on the goal surface in front of a stance; the robot starts on an aisle point 1.7-4.5 m (geodesic)
    away. The goal is "stand at the surface, facing the landmark, still"; the oracle stance must meet it with margin."""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    mark = b["landmark"]
    distract = list(b.get("distractors") or [])
    ids = set([mark] + distract)
    removed = sum((w.scene_prims_of(a) for a in ids), [])
    rmax = max(w.asset(o).radius for o in [mark] + distract)
    try:
        st = S.stance(src, need_area=_need(S, [mark] + distract), removed=removed, radius=min(rmax, 0.06))
        plc = _place_items(S, src, st, [mark], removed)
    except S5.SampleError:
        fd = b.get("face_dist") if tp.get("point") else None
        pl, st = _face_stance(S, src, mark, removed, face=b.get("face", True),
                              dist=tuple(float(v) for v in fd) if fd else None)
        plc = [pl]
    m = plc[0]
    a = w.asset(mark)
    dx, dy = m.xyz[0] - st[0], m.xyz[1] - st[1]
    d_box = max(math.hypot(dx, dy) - a.radius, 0.0)
    ang = abs((math.degrees(math.atan2(dy, dx) - st[2]) + 180.0) % 360.0 - 180.0)
    if tp.get("point") and ang > 1e-3:      # the goal pose faces the landmark exactly (card: < POINT_FACE_DEG)
        yaw = math.atan2(dy, dx)
        if w.grid.rect_clearance(st[:2], yaw, w.fp) < rules.ROBOT_START_CLEARANCE_M:
            raise S5.SampleError("goal pose facing the landmark collides")
        st, ang = (st[0], st[1], yaw), 0.0
    if d_box > GOTO_DIST_M or (b.get("face", True) and ang > GOTO_FACE_DEG):
        raise S5.SampleError(f"landmark not in front of the stance (box {d_box:.2f} m, {ang:.0f} deg)")
    if distract:
        plc += S.place_objs(src, st, distract, removed, taken=[(m.xyz[:2], a.radius)])
    start = S.start_for(st[:2], dist=tuple(b["start_m"]) if b.get("start_m") else None)   # bind.start_m: (lo, hi) geodesic m
    geo = _common_geo(S, src, st)
    geo.update(goal_stance=[round(float(st[0]), 4), round(float(st[1]), 4), round(math.degrees(st[2]), 2)])
    if tp.get("point"):                   # robot_in_polygons(radius) around a 2 mm triangle = distance to the goal point
        gx, gy = float(st[0]), float(st[1])
        geo["goal_poly"] = [[round(gx + 0.002, 4), round(gy, 4)], [round(gx - 0.001, 4), round(gy + 0.0017, 4)],
                            [round(gx - 0.001, 4), round(gy - 0.0017, 4)]]
    # other surfaces are furniture too (the robot drives past them)
    L = S._layout(start, plc, [{"stance": S5._st(st), "targets": []}], geo, removed=removed, primary=m.xyz[:2])
    L.params["card_objs"] = {"mark": m.prim, **{f"x{i}": p.prim for i, p in enumerate(plc[1:], 1)}}
    if tp.get("point"):                   # what the instruction / the A-track agent gets: the goal pose
        L.params["goal"] = {"xy": [round(float(st[0]), 3), round(float(st[1]), 3)], "yaw_deg": round(math.degrees(st[2]), 1)}
    if b.get("route"):
        _route_check(S, L, b["route"])
    return L


ROUTE_STRAIGHT_RATIO = 1.06   # route straight: geodesic length / straight-line distance at most this
ROUTE_STRAIGHT_MIN_M = 2.5    # route straight: straight-line start -> goal distance at least this
ROUTE_STRAIGHT_YAW_DEG = 10.0 # route straight: start heading within this of the goal direction
ROUTE_TURN_DEG = 70.0         # route turn: first leg vs last leg of the geodesic path differ by at least this


def _geo_cells(w, goal_xy, start_xy):
    """steepest descent of the distance field from start_xy to goal_xy = the geodesic path (grid cells)"""
    D = w.dfield((goal_xy[0], goal_xy[1]))
    ij = w.grid.to_cell(start_xy)
    path = [ij]
    for _ in range(4000):
        i, j = path[-1]
        best, bd = None, D[i, j]
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, c = i + di, j + dj
                if 0 <= a < D.shape[0] and 0 <= c < D.shape[1] and D[a, c] < bd:
                    best, bd = (a, c), D[a, c]
        if best is None or bd <= 0.05:
            break
        path.append(best)
    return path


def _route_check(S, L, route):
    """bind.route = straight | turn: keep only layouts whose geodesic start -> goal path is (nearly) a straight line
    (the robot also starts facing the goal) or bends by >= ROUTE_TURN_DEG; writes params route_metrics"""
    S5 = _S5()
    w = S.w
    st = L.params["sites"][0]["stance"]
    sx, sy = float(L.robot_xy[0]), float(L.robot_xy[1])
    cells = _geo_cells(w, (st[0], st[1]), (sx, sy))
    pts = [tuple(w.grid.to_world(c)) for c in cells] + [(st[0], st[1])]
    geo_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    eu = math.hypot(st[0] - sx, st[1] - sy)
    ratio = geo_len / max(eu, 1e-6)
    n = len(pts)
    k = max(3, n // 5)

    def _dir(a, b):
        return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    first, last = _dir(pts[0], pts[min(k, n - 1)]), _dir(pts[max(n - 1 - k, 0)], pts[-1])
    bend = abs((last - first + 180.0) % 360.0 - 180.0)
    L.params["route_metrics"] = {"route": route, "geodesic_m": round(geo_len, 2), "straight_m": round(eu, 2),
                                 "ratio": round(ratio, 3), "bend_deg": round(bend, 1)}
    if route == "straight":
        if eu < ROUTE_STRAIGHT_MIN_M or ratio > ROUTE_STRAIGHT_RATIO:
            raise S5.SampleError(f"route not straight (ratio {ratio:.2f}, {eu:.1f} m)")
        yaw = math.atan2(st[1] - sy, st[0] - sx) + math.radians(float(S.rng.uniform(-ROUTE_STRAIGHT_YAW_DEG, ROUTE_STRAIGHT_YAW_DEG)))
        if w.grid.rect_clearance((sx, sy), yaw, w.fp) < rules.ROBOT_START_CLEARANCE_M:
            raise S5.SampleError("straight start heading collides")
        object.__setattr__(L, "robot_yaw_deg", round(math.degrees(yaw), 2))
    elif route == "turn":
        if bend < ROUTE_TURN_DEG:
            raise S5.SampleError(f"route bends only {bend:.0f} deg")
    else:
        raise ValueError(f"bind.route {route!r}: straight | turn")
    return L


POINT_REACH_M = 0.15    # nav_point: NAV.P2P position tolerance
POINT_FACE_DEG = 10.0   # nav_point: heading tolerance (towards the landmark)
ALIGN_REACH_M = 0.70    # nav_align: base centre to the item box (G2 IRM grasp stances: 0.45-0.65)
ALIGN_FACE_DEG = 15.0   # nav_align: NAV.ALIGN heading tolerance
ALIGN_ORACLE_DEG = 8.0  # nav_align: the oracle stance must face the item at least this well
ALIGN_START_M = (1.0, 2.0)   # nav_align: start this far (geodesic) from the working stance
DENSE_GAP_M = 0.02      # pick_lift dense: neighbour gap (GRASP.DENSE_SHELF easy: 2 cm)


AVOID_ALONG = (0.30, 0.75)   # nav_avoid: obstacles at this fraction of the start -> stance path
AVOID_LAT_M = 0.25           # nav_avoid: lateral offset from the path centre line (one side, so a way round stays)


def _s_avoid(S, tp):
    """nav_goto layout + bind.obstacles (floor assets) on the geodesic start -> stance path, shifted sideways; s5's
    drive check plans on the grid with them (floor objects are obstacles), so a blocked aisle is resampled"""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    L = _s_goto(S, tp)
    st = L.params["sites"][0]["stance"]
    path = _geo_cells(w, (st[0], st[1]), L.robot_xy)
    if len(path) < 10:
        raise S5.SampleError("start -> stance path too short for obstacles")
    floor = dict(L.params.get("floor_objects") or {})
    obst = list(b.get("obstacles") or [])
    fr = sorted(float(x) for x in S.rng.uniform(*AVOID_ALONG, size=len(obst)))
    for k, (oid, f) in enumerate(zip(obst, fr)):
        a = w.asset(oid)
        n = len(path)
        i0 = min(int(f * n), n - 2)
        p0, p1 = np.asarray(w.grid.to_world(path[i0])), np.asarray(w.grid.to_world(path[min(i0 + 3, n - 1)]))
        d = p1 - p0
        d = d / (np.linalg.norm(d) or 1.0)
        side = float(S.rng.choice([-1.0, 1.0]))
        xy = p0 + side * AVOID_LAT_M * np.array([-d[1], d[0]])
        yaw = math.atan2(d[1], d[0]) + float(S.rng.uniform(-0.3, 0.3))
        prim = S.uprim(oid)                     # distinct obstacle assets (one prim each)
        floor[prim] = {"asset_id": oid, "xy": [round(float(xy[0]), 4), round(float(xy[1]), 4)], "yaw_deg": round(math.degrees(yaw), 2),
                       "z": round(w.meta.floor_z - a.lo[2] + rules.FLOOR_SPAWN_CLEAR_M, 4), "lo": a.lo.tolist(), "hi": a.hi.tolist()}
        L.params["card_objs"][f"o{k + 1}"] = prim
    L.params["floor_objects"] = floor
    _avoid_check(S, L)
    return L


AVOID_GAP_M = 0.08          # nav_avoid: obstacles at least this far from each other and from the scene (12-05: two
                            # cartons sampled 5-15 cm apart interpenetrated -> pushed apart / stacked at t=0, s7 fail)
AVOID_DETOUR_M = 1.5        # nav_avoid: A* start -> stance with the obstacles at most this much longer than without
                            # (12-05 L0: the cartons closed the aisle, the oracle went round the gondolas, ~10 m)


def _avoid_check(S, L):
    """nav_avoid obstacles: apart from each other and the static scene by AVOID_GAP_M, and passable with a local
    swerve (no detour round the next gondola)"""
    from shapely.geometry import Polygon
    from . import nav
    S5 = _S5()
    w = S.w
    polys = []
    for prim, f in L.params["floor_objects"].items():
        cfp, off = S5.rect_fp(f["lo"], f["hi"])
        yaw = math.radians(f["yaw_deg"])
        cxy = _np().asarray(f["xy"]) + S5._rot(yaw) @ off
        if w.grid.rect_clearance(cxy, yaw, cfp) < AVOID_GAP_M:
            raise S5.SampleError(f"obstacle {prim} too close to the scene")
        polys.append(Polygon(cfp.corners(cxy, yaw)))
    for i in range(len(polys)):
        for j in range(i):
            if polys[i].distance(polys[j]) < AVOID_GAP_M:
                raise S5.SampleError("obstacles overlap")
    st = L.params["sites"][0]["stance"]
    a, b = (float(L.robot_xy[0]), float(L.robot_xy[1])), (float(st[0]), float(st[1]))
    _, l0 = nav.astar(w.grid, a, b, w.nav_radius)
    _, l1 = nav.astar(S5._obstacle_grid(w, L), a, b, w.nav_radius)
    if not math.isfinite(l1) or l1 - l0 > AVOID_DETOUR_M:
        raise S5.SampleError(f"obstacles block the aisle (detour {l1 - l0:.1f} m)")
    L.params["avoid_metrics"] = {"astar_m": round(l0, 2), "astar_obstacles_m": round(l1, 2)}


def _s_align(S, tp):
    """NAV.ALIGN: item on the surface at an IRM grasp stance that faces it within ALIGN_ORACLE_DEG; the robot starts
    1-2 m (geodesic) away, facing along the path (so 20-180 deg off the final heading)"""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    mark = b["landmark"]
    removed = w.scene_prims_of(mark)
    try:
        st = S.stance(src, need_area=_need(S, [mark]), removed=removed, radius=min(w.asset(mark).radius, 0.06))
        plc = _place_items(S, src, st, [mark], removed)
    except S5.SampleError:
        pl, st = _irm_place_and_stance(S, src, mark, removed)
        plc = [pl]
    m = plc[0]
    a = w.asset(mark)
    dx, dy = m.xyz[0] - st[0], m.xyz[1] - st[1]
    ang = abs((math.degrees(math.atan2(dy, dx) - st[2]) + 180.0) % 360.0 - 180.0)
    d_box = max(math.hypot(dx, dy) - a.radius, 0.0)
    if ang > ALIGN_ORACLE_DEG or d_box > ALIGN_REACH_M - 0.08:
        raise S5.SampleError(f"working stance not square to the item ({ang:.0f} deg, box {d_box:.2f} m)")
    start = S.start_for(st[:2], dist=ALIGN_START_M)
    geo = _common_geo(S, src, st)
    geo.update(goal_stance=[round(float(st[0]), 4), round(float(st[1]), 4), round(math.degrees(st[2]), 2)])
    L = S._layout(start, plc, [{"stance": S5._st(st), "targets": []}], geo, removed=removed, primary=m.xyz[:2])
    L.params["card_objs"] = {"mark": m.prim}
    return L


def _s_pick_in(S, tp):
    """GRASP.FROM_TOTE: a container (on the table, or on the floor beside the stance when it is taller than 0.5 m)
    with the target and bind.others inside, spread along its long axis; start = the (IRM) stance"""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    aid, cid = b["obj"], b["container"]
    others = list(b.get("others") or [])
    ca = w.asset(cid)
    removed = sum((w.scene_prims_of(x) for x in set([aid, cid] + others)), [])
    st = S.stance(src, need_area=CONT_NEED_SHARE * float(ca.size[0] * ca.size[1]) + _need(S, [aid]), removed=removed, radius=0.06)
    cprim = S.uprim(cid)
    cpl, _ = _place_container(S, src, st, cid, removed, prim=cprim)
    inside = [aid] + others
    order = list(range(len(inside)))
    S.rng.shuffle(order)
    pts = _inside_points(S, ca, cpl, len(inside))
    if S.oriented:                 # layout.oriented_place (12-10 sr33 GRS-2): the items in the half towards the robot -
        # the basket centre lands ~0.70 m ahead, the end of the G2 top-down reach
        np_ = _np()
        toward = np_.array(st[:2], float) - np_.array(cpl.xyz[:2], float)
        toward = toward / max(1e-9, float(np_.linalg.norm(toward)))
        sh = 0.25 * float(min(ca.size[0], ca.size[1]))
        pts = [np_.asarray(q, float)[:2] + toward * sh for q in pts]
        # 12-10: the shift put the last of three shakes into the basket wall (spread along the shift) -> each point is
        # clamped to the inner box less the item's half width + 1 cm, in the container frame
        lo_i, hi_i = _box_of(ca)
        Rc = S5._rot(math.radians(cpl.yaw_deg))
        c0 = np_.asarray(cpl.xyz[:2], float)
        for k, x in enumerate([inside[i] for i in order]):
            a = w.asset(x)
            m = 0.5 * float(max(a.size[0], a.size[1])) + 0.01
            loc = Rc.T @ (pts[k] - c0)
            for j in (0, 1):
                lo_j, hi_j = float(lo_i[j]) + m, float(hi_i[j]) - m
                loc[j] = (lo_j + hi_j) / 2 if lo_j > hi_j else min(max(loc[j], lo_j), hi_j)
            pts[k] = Rc @ loc + c0
    lo_box, _ = _box_of(ca)
    plc = [cpl]
    for k, idx in enumerate(order):
        x = inside[idx]
        a = w.asset(x)
        q = pts[k]
        z = cpl.xyz[2] + lo_box[2] - a.lo[2] + 0.005
        plc.append(S5.Placement(S.uprim(x), x, (round(float(q[0]), 4), round(float(q[1]), 4), round(float(z), 4)),
                                round(float(S.rng.uniform(-180, 180)), 2), cprim))
    tgt = next(p for p in plc if p.asset_id == aid and p.prim != cprim)
    geo = _common_geo(S, src, st, cprim, ca)
    tg = dict(_grasp_tg(S, tgt), approach="top")
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": [tg]}], geo, removed=removed,
                  primary=tgt.xyz[:2])
    L.params["card_objs"] = {"obj": tgt.prim, "container": cprim,
                             **{f"x{i}": p.prim for i, p in enumerate([p for p in plc[1:] if p is not tgt], 1)}}
    return L


CART_PARK_GAP_M = 0.07        # cart parked beside the stance: robot footprint to the cart box (check_layout >= 0.05)
CART_FWD_M = (0.05, 0.45)     # cart box centre along the stance heading (base x), drawn per layout (IRM 12-04: a top
                              # grasp at the basket bottom (0.49 m) reaches base x 0.1-0.5, |y| <= 0.7; nothing at x < 0.1)
CART_FWD_ANY_M = (-0.45, 0.45) # ... when a second stance serves the cart (two-stance layouts): beside, ahead or behind
CART_PLACE_HAND_UP_M = 0.30  # cart -> shelf (top hand): the layer above must clear item + this (hand, wrist, 6 cm approach);
                              # 12-04: north_wall_shelf_4_lower (no layer above in the scan) dropped the cola through its
                              # surface in 3/3 runs; shelf 3 lower (0.49 m headroom) holds items (mk_a2 sh2 / sh5)
CART_ITEM_EDGE_M = 0.07       # items in the basket: this far inside the inner walls (open jaw; 12-04 plc3 L1: 3 cm -> the
                              # descending fingers landed on the basket wire, never grasped)
CART_DROP_ABOVE_RIM_M = 0.01  # into the cart: place_in target (support z) this far above the basket rim; place_in adds the
                              # 3 cm release_dz -> released ~4 cm above the rim (the level shelf hand cannot go into the basket)
CART_NEAR_SHARE = 0.35        # item / drop spot: drawn among this share of the basket points nearest CART_REACH_B
CART_REACH_B = (0.35, 0.45)   # base-frame point (x, |y| on the arm side) the IRM reaches best around the basket height


def _arm_side(S) -> float:
    arm = ((S.w.plan_arms or ["right"])[0] or "right").lower()
    return -1.0 if arm.startswith("r") else 1.0


CART_FIXED = True             # parked cart = braked: a fixed floor object (kinematic in the sim, spawned at its settled
                              # height, no s5 robust yaw perturbation); 12-04 PLC: robust rotated the free cart 30 deg into
                              # the counter in 7/20 draws, and a 12 kg cart on 0.15 casters rolls when the arm brushes it.
                              # The judge only reads the cart pose (basket box), so a fixed cart does not change a verdict.


def _park_cart(S, st, cid, tries=60, side_any=False):
    """the cart parked (braked, CART_FIXED) beside the stance on the planning arm's side, its long axis along the
    heading or across it (basket end next to the robot), clear of the scene and of the robot footprint.
    Returns (floor_objects entry, settled origin z)"""
    np = _np()
    S5 = _S5()
    w = S.w
    a = w.asset(cid)
    cfp, off = S5.rect_fp(a.lo, a.hi)
    side0 = _arm_side(S)
    # the stance is the last pose of its drive leg: the cart box >= FLOOR_OBJ_DRIVE_CLEAR_M from it (s5
    # _floor_drive_check; 12-08 profile: the 0.07 m gap was 332 plc3 / 116 grs3 certain plan rejections)
    gap0 = max(CART_PARK_GAP_M, rules.FLOOR_OBJ_DRIVE_CLEAR_M)
    for _ in range(tries):
        side = side0 if not side_any or S.rng.random() < 0.5 else -side0   # beside the one-stance layout: arm side
        if S.rng.random() < 0.5:                     # long axis along the heading (handle ahead or behind)
            yaw = st[2] + (0.0 if S.rng.random() < 0.5 else math.pi)
            half_lat = cfp.half_width
        else:                                        # across: local -x (basket end) towards the robot
            yaw = st[2] + side * math.pi / 2
            half_lat = 0.5 * (cfp.front + cfp.back)
        fwd = float(S.rng.uniform(*(CART_FWD_ANY_M if side_any else CART_FWD_M)))
        lat = w.fp.half_width + gap0 + half_lat + float(S.rng.uniform(0.0, 0.04))
        c = np.asarray(st[:2], float) + S5._rot(st[2]) @ [fwd, side * lat]
        if w.grid.rect_clearance(c, yaw, cfp) < rules.ROBOT_START_CLEARANCE_M + 0.02:
            continue
        if S5._rect_rect_dist(w.fp, st[:2], st[2], cfp, c, yaw) < max(rules.ROBOT_START_CLEARANCE_M + 0.01,
                                                                      rules.FLOOR_OBJ_DRIVE_CLEAR_M):
            continue
        xy = c - S5._rot(yaw) @ np.asarray(off, float)
        z0 = w.meta.floor_z - float(a.lo[2]) + 0.002          # settled
        z = z0 if CART_FIXED else z0 - 0.002 + rules.FLOOR_SPAWN_CLEAR_M
        fl = {"asset_id": cid, "xy": [round(float(xy[0]), 4), round(float(xy[1]), 4)], "yaw_deg": round(math.degrees(yaw), 2),
              "z": round(float(z), 4), "lo": a.lo.tolist(), "hi": a.hi.tolist()}
        if CART_FIXED:
            fl["fixed"] = True
        return fl, z0
    raise S5.SampleError(f"no clear spot for the cart {cid} beside the stance")


def _cart_spot(S, ca, fl, st, r):
    """a basket point (cart frame xy) for an item of radius r, among the CART_NEAR_SHARE nearest the planning shoulder"""
    np = _np()
    S5 = _S5()
    inner = ca.container_inner or {"lo": list(ca.lo), "hi": list(ca.hi)}
    lo, hi = np.asarray(inner["lo"], float), np.asarray(inner["hi"], float)
    m = r + CART_ITEM_EDGE_M
    l2, h2 = lo[:2] + m, hi[:2] - m
    if np.any(h2 <= l2):
        raise S5.SampleError(f"item radius {r:.3f} does not fit the basket of {ca.id}")
    yaw = math.radians(fl["yaw_deg"])
    xy = np.asarray(fl["xy"], float)
    pts = [l2 + (h2 - l2) * S.rng.uniform(0, 1, 2) for _ in range(40)]
    if st is None:                    # a second stance reaches it: anywhere in the basket
        q = pts[0]
    else:
        sh = np.asarray(st[:2], float) + S5._rot(st[2]) @ [CART_REACH_B[0], _arm_side(S) * CART_REACH_B[1]]
        pts.sort(key=lambda q: float(np.linalg.norm(S5._rot(yaw) @ q + xy - sh)))
        q = pts[int(S.rng.integers(max(1, int(len(pts) * CART_NEAR_SHARE))))]
    wq = S5._rot(yaw) @ q + xy
    return q, wq, lo, hi


def _cart_grid(S, fl):
    """static nav grid + the parked cart's box"""
    S5 = _S5()
    np = _np()
    a_lo, a_hi = fl["lo"], fl["hi"]
    cfp, off = S5.rect_fp(a_lo, a_hi)
    yaw = math.radians(fl["yaw_deg"])
    c = np.asarray(fl["xy"], float) + S5._rot(yaw) @ np.asarray(off, float)
    return S.w.grid.with_obstacles([cfp.corners(c, yaw)])


def _irm_q(S, grid=None, **kw):
    S5 = _S5()
    w = S.w
    return dict(grid=grid if grid is not None else w.grid, fp=w.fp, k=CART_IRM_K, scene=w.scene(), walkable=w.on_main,
                scene_top=S5.IRM_SCENE_TOP, **kw)


CART_IRM_K = 12               # IRM stances ranked per query (the second stance is filtered by the first's hand classes)
CART_TURN_MAX_M = 1.2         # second stance within this of the first (a turn / a step, not a navigation task)


def _second_stance(S, st1, pt, grid, target_xy, fl=None):
    """IRM stance for place target pt (hand classes of the grasp at st1) on a grid with the cart, close to st1.
    layout.constraint_gen (bmkgen/s5_constraints.py): only stances >= FLOOR_OBJ_DRIVE_CLEAR_M from the cart box fl
    whose turn from st1 clears the scene (base box + idle arm)"""
    S5 = _S5()
    M = S.w.irm_map()
    c2 = M.stances([pt], dfield=S.w.dfield(st1[:2], grid), bearing=S.bearing(target_xy), **_irm_q(S, grid))
    c2 = [c for c in c2 if math.hypot(c["stance"][0] - st1[0], c["stance"][1] - st1[1]) <= CART_TURN_MAX_M]
    from . import s5_constraints as CG
    if fl is not None and c2:                 # stance >= FLOOR_OBJ_DRIVE_CLEAR_M from the cart (s5_constraints.floor_ok)
        polys = [CG.cart_poly(fl)]
        c2 = [c for c in c2 if CG.floor_ok(S.w, _rad(c["stance"]), polys)]
        if not c2:
            raise S5.SampleError("no second IRM stance near the first clear of the cart")
    cg = CG.of_sampler(S)
    if cg is not None and c2:
        c2 = [c for c in c2 if cg.turn_ok(st1, _rad(c["stance"]))]
        if not c2:
            raise S5.SampleError("no second IRM stance near the first that the turn clears (constraint_gen)")
    if not c2:
        raise S5.SampleError("no second IRM stance near the first")
    _, st2 = S._irm_pick(c2, target_xy)
    return st2


def _rad(st_deg):
    """[x, y, yaw deg] -> (x, y, yaw rad)"""
    return (float(st_deg[0]), float(st_deg[1]), math.radians(float(st_deg[2])))


def _s_pick_cart(S, tp):
    """GRS shelf -> cart: the item on the src layer at an IRM grasp stance (shelf front grasp under a layer), the cart
    parked beside that stance; after the grasp the robot turns / steps to an IRM stance facing the basket (hand classes
    of the grasp, grid with the cart) and releases the item above the rim of a basket point"""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    from . import irm as I, primitives as PR
    src = S.surf("src")
    aid = (b.get("objs") or [b.get("obj")])[0]
    cid = b["container"]
    ca = w.asset(cid)
    M = w.irm_map()
    if M is None:
        raise S5.SampleError("shelf_to_cart needs the IRM")
    removed = sum((w.scene_prims_of(x) for x in set([aid, cid])), [])
    err = None
    for _ in range(6):
        try:
            try:
                st = S.stance(src, need_area=_need(S, [aid]), removed=removed, radius=min(w.asset(aid).radius, 0.06))
                pl = _place_items(S, src, st, [aid], removed)[0]
            except S5.SampleError:
                pl, st = _irm_place_and_stance(S, src, aid, removed)
            gt = I.Target.from_grasp_step(w.grasp_step(aid, pl.xyz, pl.yaw_deg))
            cls = M.target_classes(gt, [st[0], st[1], math.degrees(st[2])])
            if not cls:
                raise S5.SampleError("grasp stance reaches no hand class")
            xmax = (w.ctx.p.raw.get("layout") or {}).get("shelf_grasp_reach_max_m")
            if xmax is not None:              # item ahead of the base (base frame x), measured limit of the level hand
                bx = math.cos(st[2]) * (pl.xyz[0] - st[0]) + math.sin(st[2]) * (pl.xyz[1] - st[1])
                if bx > float(xmax):
                    raise S5.SampleError(f"item {bx:.3f} m ahead of the grasp stance > {xmax}")
            fl, cz = _park_cart(S, st, cid, side_any=True)
            grid = _cart_grid(S, fl)
            q, wq, lo, hi = _cart_spot(S, ca, fl, None, w.asset(aid).radius)
            zc = cz + float(hi[2]) + CART_DROP_ABOVE_RIM_M
            hand_dz = gt.obj["bottom_offset"] + 0.03 + gt.obj["off"][2]
            pt = I.Target(xyz=[float(wq[0]), float(wq[1]), zc + hand_dz], kind="place", classes_base=cls)
            st2 = _second_stance(S, st, pt, grid, wq, fl=fl)
            break
        except S5.SampleError as e:
            err = e
    else:
        raise err
    cprim = S.uprim(cid)
    drop = {"kind": "drop", "obj": cprim, "local": [float(q[0]), float(q[1]), float(hi[2]) + 0.08], "approach": "top"}
    geo = _common_geo(S, src, st, cprim, ca)
    sites = [{"stance": S5._st(st), "targets": [_grasp_tg(S, pl)]}, {"stance": S5._st(st2), "targets": [drop]}]
    L = S._layout(st, [pl], sites, geo, floor={cprim: fl}, removed=removed, primary=pl.xyz[:2])
    L.params["targets"] = {"container": [round(float(wq[0]), 4), round(float(wq[1]), 4), round(float(zc), 4)]}
    L.params["card_objs"] = {"container": cprim, "d1": pl.prim}
    L.params["stance_source"] = "irm"
    L.params["diverse_xy"] = list(fl["xy"])
    geo["n_inside_end"] = 1
    return L


CART_LIE_HAND_UP_M = 0.15     # cart -> shelf with the item lying (bind.lie): level hand under the layer above, the
                              # layer must clear item + this
CART_LIE_FWD_DEG = 60.0       # bind.lie: the level hand after the turn (before its yaw to the base +x) within this of
                              # the grasp stance heading (as UPRIGHT_HAND_FWD_DEG)


def _s_cart_place_lie(S, tp):
    """PLC cart -> shelf layer, item lying in the basket (bind.lie): no top hand fits under the store's layers
    (0.42-0.45 m headroom, 12-05 PLC-1 0/8: the forearm jammed under the layer above). Stance 2 = an IRM stance with a
    level hand along the base +x at the goal (the shelf place of side_fwd); the cart parked beside it, the item lying
    on its side (roll +-90 about its x axis) in the basket; stance 1 = an IRM stance with the top grasp across its
    width, the item yaw such that the hand turned about the closing axis (lift step 'turn': item upright, hand level)
    points within CART_LIE_FWD_DEG of the heading. Layout params: lie, turn_upright (planner), place_shelf."""
    S5 = _S5()
    w, b = S.w, S.b
    from . import irm as I, primitives as PR
    dst = S.surf("dst")
    aid, cid = b["obj"], b["container"]
    a, ca = w.asset(aid), w.asset(cid)
    need = float(a.size[2]) + CART_LIE_HAND_UP_M
    if dst.kind == "shelf" and w.headroom(dst) < need:
        raise S5.SampleError(f"{dst.name}: headroom {w.headroom(dst):.2f} m < item + level hand {need:.2f} m")
    M = w.irm_map()
    if M is None:
        raise S5.SampleError("cart_to_surface needs the IRM")
    removed = sum((w.scene_prims_of(x) for x in set([aid, cid])), [])
    reg = w.free_region(dst, removed).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M))
    if dst.kind == "shelf":
        reg = reg.intersection(S._front_strip(dst, S5.SHELF_FRONT_M))
    reach = float((w.ctx.p.raw.get("layout") or {}).get("place_reach_max_m", S5.PLACE_REACH_MAX_M))
    close = bool((w.ctx.p.raw.get("layout") or {}).get("shelf_close_stance"))
    r_lie = math.hypot(float(a.size[0]), float(a.size[2])) / 2
    cprim = S.uprim(cid)
    got, why = None, "no goal spot"
    for _ in range(S5.IRM_SPOT_TRIES * 4):
        g = S5._sample_point(S.rng, reg)
        if g is None:
            raise S5.SampleError(f"no goal spot on {dst.name}")
        z = w.plane_z(dst, g) - a.lo[2] + 0.002
        gp = w.grasp_step(aid, (g[0], g[1], z), 0.0)
        gp.pop("shelf", None)            # on the goal layer grasp_step gives the shelf front grasp: the level hand of
        gp["side_fwd"] = True            # the side_fwd place (base-fixed classes) instead
        tgp = I.Target.from_grasp_step(gp)
        hand_dz = tgp.obj["bottom_offset"] + PR.RELEASE_DZ_M + tgp.obj["off"][2]
        pt = I.Target(xyz=[g[0], g[1], dst.top_z + hand_dz], kind="place", classes_base=tgp.classes_base)
        cands = M.stances([pt], bearing=S.bearing(g), **_irm_q(S, robust=False))
        if not cands:
            why = "no IRM level-hand place stance"
            continue
        try:
            _, st2 = S._irm_pick(cands, g, reach if dst.kind == "shelf" else None)
            if close and dst.kind == "shelf":
                st2 = S._close_stance(g, st2)
            fl, cz = _park_cart(S, st2, cid, tries=20, side_any=True)
        except S5.SampleError as e:
            why = str(e)
            continue
        q, wq, lo, hi = _cart_spot(S, ca, fl, None, r_lie)
        roll = 90.0 if S.rng.random() < 0.5 else -90.0
        # Rx(+90): z' = y -> bottom at lo_y; Rx(-90): z' = -y -> bottom at -hi_y (as _s_upright)
        zi = float(fl["z"]) + float(lo[2]) + (-float(a.lo[1]) if roll > 0 else float(a.hi[1])) + 0.005
        iyaw = float(S.rng.uniform(-180, 180))
        gst = w.grasp_step(aid, (float(wq[0]), float(wq[1]), zi), iyaw)
        gst["lie"] = roll
        gg = I.Target.from_grasp_step(gst)
        grid = _cart_grid(S, fl)
        c1 = M.stances([gg], dfield=w.dfield(st2[:2], grid), **_irm_q(S, grid, robust=True))
        st1 = None
        from . import s5_constraints as CG
        cg = CG.of_sampler(S)
        polys = [CG.cart_poly(fl)]
        for c in c1:
            if math.hypot(c["stance"][0] - st2[0], c["stance"][1] - st2[1]) > CART_TURN_MAX_M:
                continue
            if not CG.floor_ok(w, _rad(c["stance"]), polys):
                continue                  # the stance is the end of the drive to src: >= 0.10 m from the cart
            if cg is not None and not cg.turn_ok(_rad(c["stance"]), st2):
                continue                  # layout.constraint_gen (the lying item turns in the hand: base + idle arm only)
            th = math.radians(c["stance"][2])
            u = (math.cos(math.radians(iyaw)), math.sin(math.radians(iyaw)), 0.0)
            a_f = _rotvec_apply([v * math.radians(-roll) for v in u], (0.0, 0.0, -1.0))
            d = a_f[0] * math.cos(th) + a_f[1] * math.sin(th)
            if d < 0:                  # top grasp frames are symmetric under a 180 deg item yaw: flip, same stance
                iyaw, d = (iyaw + 360.0) % 360.0 - 180.0, -d
            if d < math.cos(math.radians(CART_LIE_FWD_DEG)):
                continue
            st1 = (c["stance"][0], c["stance"][1], th)
            break
        if st1 is None:
            why = "no grasp stance at the cart whose turned hand points forward"
            continue
        got = (g, st1, st2, fl, wq, zi, iyaw, roll)
        break
    if got is None:
        raise S5.SampleError(f"cart_to_surface (lying) at {dst.name}: {why}")
    g, st1, st2, fl, wq, zi, iyaw, roll = got
    item = S5.Placement(S.uprim(aid), aid, (round(float(wq[0]), 4), round(float(wq[1]), 4), round(zi, 4)), round(iyaw, 2), cprim)
    gz = w.plane_z(dst, g)
    tg_g = {"kind": "grasp", "obj": item.prim, "local": [0, 0, 0], "approach": "top"}
    tg_p = {"kind": "place", "obj": None, "xyz": [float(g[0]), float(g[1]), float(gz - a.lo[2] + 0.01)], "approach": "side"}
    geo = {"goal_polygon": dst.polygon, "goal_top_z": dst.top_z, "goal_xy": [round(float(g[0]), 4), round(float(g[1]), 4)],
           "furniture": [dst.polygon]}
    sites = [{"stance": S5._st(st1), "targets": [tg_g]}, {"stance": S5._st(st2), "targets": [tg_p]}]
    L = S._layout(st1, [item], sites, geo, floor={cprim: fl}, removed=removed, primary=item.xyz[:2])
    L.params["stance_source"] = "irm"
    L.params["card_objs"] = {"obj": item.prim}
    L.params["lie"] = {item.prim: roll}
    L.params["turn_upright"] = [item.prim]
    if dst.kind == "shelf":
        info = w.shelf_info((float(g[0]), float(g[1])), float(dst.top_z))
        if info:
            L.params["place_shelf"] = info
    L.params["diverse_xy"] = list(fl["xy"])
    return L


def _s_cart_place(S, tp):
    """PLC cart -> surface: a goal spot on dst (front strip of a shelf layer) and an IRM stance that puts the item down
    there with a top hand (stance 2); the cart parked beside stance 2 with the item in its basket; stance 1 = an IRM
    stance on the grid with the cart that grasps the item with a hand class stance 2 can place with"""
    S5 = _S5()
    w, b = S.w, S.b
    if b.get("lie"):
        return _s_cart_place_lie(S, tp)
    from . import irm as I, primitives as PR, s5_constraints as CG
    dst = S.surf("dst")
    aid, cid = b["obj"], b["container"]
    a, ca = w.asset(aid), w.asset(cid)
    need = float(a.size[2]) + CART_PLACE_HAND_UP_M
    if dst.kind == "shelf" and w.headroom(dst) < need:
        raise S5.SampleError(f"{dst.name}: headroom {w.headroom(dst):.2f} m < item + top hand {need:.2f} m")
    M = w.irm_map()
    if M is None:
        raise S5.SampleError("cart_to_surface needs the IRM")
    removed = sum((w.scene_prims_of(x) for x in set([aid, cid])), [])
    reg = w.free_region(dst, removed).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M))
    if dst.kind == "shelf":
        reg = reg.intersection(S._front_strip(dst, S5.SHELF_FRONT_M))
    reach = float((w.ctx.p.raw.get("layout") or {}).get("place_reach_max_m", S5.PLACE_REACH_MAX_M))
    cprim = S.uprim(cid)
    got, why = None, "no goal spot"
    for _ in range(S5.IRM_SPOT_TRIES * 4):
        g = S5._sample_point(S.rng, reg)
        if g is None:
            raise S5.SampleError(f"no goal spot on {dst.name}")
        yaw = float(S.rng.uniform(-180, 180))
        z = w.plane_z(dst, g) - a.lo[2] + 0.002
        tgp = I.Target.from_grasp_step(w.grasp_step(aid, (g[0], g[1], z), yaw))
        hand_dz = tgp.obj["bottom_offset"] + PR.RELEASE_DZ_M + tgp.obj["off"][2]
        pt = I.Target(xyz=[g[0], g[1], dst.top_z + hand_dz], kind="place", frames=tgp.frames)
        cands = M.stances([pt], bearing=S.bearing(g), **_irm_q(S, robust=False))
        if not cands:
            why = "no IRM place stance"
            continue
        try:
            _, st2 = S._irm_pick(cands, g, reach if dst.kind == "shelf" else None)
            fl, cz = _park_cart(S, st2, cid, tries=20, side_any=True)
        except S5.SampleError as e:
            why = str(e)
            continue
        q, wq, lo, hi = _cart_spot(S, ca, fl, None, a.radius)
        zi = float(fl["z"]) + float(lo[2]) - float(a.lo[2]) + 0.005
        iyaw = float(S.rng.uniform(-180, 180))
        gg = I.Target.from_grasp_step(w.grasp_step(aid, (float(wq[0]), float(wq[1]), zi), iyaw))
        grid = _cart_grid(S, fl)
        c1 = M.stances([gg], dfield=w.dfield(st2[:2], grid), **_irm_q(S, grid, robust=True))
        st1 = None
        cg = CG.of_sampler(S)
        polys = [CG.cart_poly(fl)]
        for c in c1:
            if math.hypot(c["stance"][0] - st2[0], c["stance"][1] - st2[1]) > CART_TURN_MAX_M:
                continue
            if not CG.floor_ok(w, _rad(c["stance"]), polys):
                continue                  # the stance is the end of the drive to src: >= 0.10 m from the cart
            cls = M.target_classes(gg, c["stance"])
            ptb = I.Target(xyz=pt.xyz, kind="place", classes_base=cls)
            if cg is not None and cls and not cg.turn_ok(_rad(c["stance"]), st2):
                continue                  # layout.constraint_gen: the turn to stance 2 sweeps base / idle arm into the scene
            if cls and M.target_classes(ptb, [st2[0], st2[1], math.degrees(st2[2])]):
                st1 = (c["stance"][0], c["stance"][1], math.radians(c["stance"][2]))
                break
        if st1 is None:
            why = "no grasp stance at the cart whose hand class places from stance 2"
            continue
        got = (g, st1, st2, fl, wq, zi, iyaw)
        break
    if got is None:
        raise S5.SampleError(f"cart_to_surface at {dst.name}: {why}")
    g, st1, st2, fl, wq, zi, iyaw = got
    item = S5.Placement(S.uprim(aid), aid, (round(float(wq[0]), 4), round(float(wq[1]), 4), round(zi, 4)), round(iyaw, 2), cprim)
    gz = w.plane_z(dst, g)
    tg_g = dict(_grasp_tg(S, item), approach="top")
    tg_p = {"kind": "place", "obj": None, "xyz": [float(g[0]), float(g[1]), float(gz - a.lo[2] + 0.01)], "approach": "top"}
    geo = {"goal_polygon": dst.polygon, "goal_top_z": dst.top_z, "goal_xy": [round(float(g[0]), 4), round(float(g[1]), 4)],
           "furniture": [dst.polygon]}
    sites = [{"stance": S5._st(st1), "targets": [tg_g]}, {"stance": S5._st(st2), "targets": [tg_p]}]
    L = S._layout(st1, [item], sites, geo, floor={cprim: fl}, removed=removed, primary=item.xyz[:2])
    L.params["stance_source"] = "irm"
    L.params["card_objs"] = {"obj": item.prim}
    if dst.kind == "shelf":                # top hand onto a layer: line up in front of the goal, then straight in
        info = w.shelf_info((float(g[0]), float(g[1])), float(dst.top_z))
        if info:
            L.params["place_front"] = info
    L.params["diverse_xy"] = list(fl["xy"])
    return L


def _s_pick(S, tp):
    """the item (+ distractors) on the surface in front of the robot; start = the (IRM) stance"""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    aid = b["obj"]
    distract = list(b.get("distractors") or [])
    ids = set([aid] + distract)
    removed = sum((w.scene_prims_of(a) for a in ids), [])
    rmax = max(w.asset(o).radius for o in [aid] + distract)
    try:
        st = S.stance(src, need_area=_need(S, [aid] + distract), removed=removed, radius=min(rmax, 0.06))
        mv = _place_items(S, src, st, [aid], removed)
    except S5.SampleError:
        pl, st = _irm_place_and_stance(S, src, aid, removed)     # already an IRM stance (restance keeps one)
        mv = [pl]
    if distract and b.get("dense"):           # GRASP.DENSE_SHELF: same-category neighbours DENSE_GAP_M from the target
        region = w.free_region(src, removed)
        plc = mv + _place_near(S, src, region, mv[0].xyz[:2], w.asset(aid).radius, distract,
                               [], DENSE_GAP_M)
    else:
        plc = mv + (S.place_objs(src, st, distract, removed, taken=[(mv[0].xyz[:2], w.asset(aid).radius)]) if distract else [])
    geo = _common_geo(S, src, st)
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": [_grasp_tg(S, mv[0])]}], geo, removed=removed,
                  primary=mv[0].xyz[:2])
    L.params["card_objs"] = {"obj": mv[0].prim, **{f"x{i}": p.prim for i, p in enumerate(plc[1:], 1)}}
    if distract and b.get("dense"):
        L.params["min_object_gap_m"] = DENSE_GAP_M - 0.005
    return L


def _s_place_on(S, tp):
    """pick_place geometry with IRM stances for the grasp and the place (s5 _pick_place_irm): object on src, goal spot on
    dst, the robot starts on an aisle point before src"""
    L = S._pick_place_irm() if S.w.irm_map() is not None else S._pick_place()
    L.params["card_objs"] = {"obj": L.placements[0].prim}
    return L


COOLER_PICK_DIST_M = (0.46, 0.64)   # cooler_pick: base centre to the fridge front face for the shelf grasp
COOLER_PICK_LAT_M = (-0.35, -0.15)  # ... shifted this far along the fridge left axis: the right arm in line with the item (12-04 grid: -0.15..-0.35 reach)


def _s_cooler_pick(S, tp):
    """the fridge on the floor with its door stance (open_articulated floor fridge), the item on its inner shelf
    (bind.inner, fridge frame), a stance in front of the opening that reaches the item with the shelf front grasp
    (IRM lookup), and the destination spot + stance (IRM, the grasp's base-frame hand class)"""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    M = w.irm_map()
    if M is None:
        raise S5.SampleError("cooler_pick needs the IRM")
    from . import irm as I, primitives as PR
    L = S._open_articulated()
    fprim, f = next(iter(L.params["floor_objects"].items()))
    a, oa = w.asset(b["art"]), w.asset(b["obj"])
    inner = b["inner"]
    yaw = math.radians(f["yaw_deg"])
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    org = np.asarray(f["xy"], float)
    f_loc = np.asarray(a.front[:2], float)
    out_w = R @ f_loc / max(1e-9, np.linalg.norm(f_loc))          # door normal (out of the fridge)
    hinge = float(L.params["door"]["hinge_side"])
    lat_w = np.array([-out_w[1], out_w[0]])
    fl = f_loc / max(1e-9, float(np.linalg.norm(f_loc)))
    corners = [(x, y) for x in (a.lo[0], a.hi[0]) for y in (a.lo[1], a.hi[1])]
    # front plane offset along out_w (12-04: lo/hi stacked the wrong way put the front at the back -> stances inside)
    front_face = float(np.dot(org, out_w)) + max(float(np.dot(c_, fl)) for c_ in corners)
    cfp, coff = S5.rect_fp(np.asarray(f["lo"], float), np.asarray(f["hi"], float))
    for _ in range(60):
        xl = float(S.rng.uniform(*inner["x"]))
        yl = float(S.rng.uniform(*inner["y"]))
        p = org + R @ [xl, yl]
        z = float(f["z"]) + float(inner["z"]) - float(oa.lo[2]) + 0.002
        oyaw = float(S.rng.uniform(-180, 180))
        step = w.grasp_step(b["obj"], (p[0], p[1], z), oyaw)
        sh = {"in": [round(float(-out_w[0]), 4), round(float(-out_w[1]), 4)], "front_d": round(float(inner["front"]) - xl, 4),
              "headroom": float(inner.get("headroom", 0.38))}
        step["shelf"] = sh
        tg = I.Target.from_grasp_step(step)
        st2 = None
        for _k in range(20):
            d = float(S.rng.uniform(*COOLER_PICK_DIST_M))
            lat = float(S.rng.uniform(*COOLER_PICK_LAT_M))
            c = p + out_w * (front_face - float(np.dot(p, out_w)) + d) + lat_w * lat
            yw = math.atan2(-out_w[1], -out_w[0])
            if w.grid.rect_clearance(c, yw, w.fp) < rules.ROBOT_START_CLEARANCE_M:
                continue
            # the fridge is a floor object (not in the static grid): s5 clearance wants the base 5 cm off its box
            if S5._rect_rect_dist(w.fp, c, yw, cfp, org + R @ coff, yaw) < rules.ROBOT_START_CLEARANCE_M + 0.01:
                continue
            if M.target_classes(tg, [c[0], c[1], math.degrees(yw)]):
                st2 = (float(c[0]), float(c[1]), yw)
                break
        if st2 is None:
            continue
        # destination: an IRM stance at dst that places with the grasp's base-frame hand class
        dst = S.surf("dst")
        reg = w.free_region(dst, []).buffer(-(oa.radius + rules.PLACE_EDGE_MARGIN_M))
        cls = M.target_classes(tg, [st2[0], st2[1], math.degrees(st2[2])])
        hand_dz = tg.obj["bottom_offset"] + PR.RELEASE_DZ_M + tg.obj["off"][2]
        st3 = g = None
        for _k in range(30):
            g = S5._sample_point(S.rng, reg)
            if g is None:
                break
            pt = I.Target(xyz=[g[0], g[1], dst.top_z + hand_dz], kind="place", classes_base=[cls[0]])
            c3 = M.stances([pt], grid=w.grid, fp=w.fp, k=S5.IRM_TOP, scene=w.scene(), walkable=w.on_main,
                           scene_top=S5.IRM_SCENE_TOP)
            if c3:
                _, st3 = S._irm_pick(c3)
                break
        if st3 is None:
            continue
        pl = S5.Placement(S.uprim(b["obj"]), b["obj"], (round(p[0], 4), round(p[1], 4), round(z, 4)), round(oyaw, 2), fprim)
        L.placements = list(L.placements) + [pl]
        L.params["sites"] += [{"stance": S5._st(st2), "targets": [{"kind": "grasp", "obj": pl.prim, "local": [0, 0, 0],
                                                                   "approach": "side"}]},
                              {"stance": S5._st(st3), "targets": [{"kind": "place", "obj": None,
                                                                   "xyz": [g[0], g[1], w.plane_z(dst, g) - oa.lo[2] + 0.01],
                                                                   "approach": "side"}]}]
        L.params["shelf_grasp"] = {pl.prim: sh}
        L.params["targets"] = {"dst": [round(g[0], 4), round(g[1], 4), round(float(dst.top_z), 4)]}
        L.params["geo"].update(goal_polygon=dst.polygon, goal_top_z=dst.top_z, goal_xy=[round(g[0], 4), round(g[1], 4)])
        L.params["card_objs"] = {"obj": pl.prim, "art": fprim}
        return L
    raise S5.SampleError(f"no reachable item spot on the inner shelf of {b['art']}")


def _cooler_frame(S, w, a, L):
    """floor fridge of an _open_articulated layout -> (prim, floor dict, R, org, out_w, lat_w, front_face, (fp, centre))"""
    np = _np()
    S5 = _S5()
    fprim, f = next(iter(L.params["floor_objects"].items()))
    yaw = math.radians(f["yaw_deg"])
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    org = np.asarray(f["xy"], float)
    f_loc = np.asarray(a.front[:2], float)
    fl = f_loc / max(1e-9, float(np.linalg.norm(f_loc)))
    out_w = R @ fl
    lat_w = np.array([-out_w[1], out_w[0]])
    corners = [(x, y) for x in (a.lo[0], a.hi[0]) for y in (a.lo[1], a.hi[1])]
    front_face = float(np.dot(org, out_w)) + max(float(np.dot(c_, fl)) for c_ in corners)
    cfp, coff = S5.rect_fp(np.asarray(f["lo"], float), np.asarray(f["hi"], float))
    return fprim, f, R, org, out_w, lat_w, front_face, (cfp, org + R @ coff, yaw)


def _cooler_stance(S, w, p, out_w, lat_w, front_face, box, accept):
    """a stance in front of the fridge opening (COOLER_PICK_DIST_M / _LAT_M from the item spot p) clear of the scene
    and the fridge box for which accept(stance) holds, or None"""
    np = _np()
    S5 = _S5()
    cfp, cc, cyaw = box
    yw = math.atan2(-out_w[1], -out_w[0])
    for _k in range(20):
        d = float(S.rng.uniform(*COOLER_PICK_DIST_M))
        lat = float(S.rng.uniform(*COOLER_PICK_LAT_M))
        c = p + out_w * (front_face - float(np.dot(p, out_w)) + d) + lat_w * lat
        if w.grid.rect_clearance(c, yw, w.fp) < rules.ROBOT_START_CLEARANCE_M:
            continue
        if S5._rect_rect_dist(w.fp, c, yw, cfp, cc, cyaw) < rules.ROBOT_START_CLEARANCE_M + 0.01:
            continue
        if accept([c[0], c[1], math.degrees(yw)]):
            return (float(c[0]), float(c[1]), yw)
    return None


def _s_cooler_place(S, tp):
    """the fridge on the floor with its door stance (open_articulated floor fridge), the item on the source surface
    grasped level (side_fwd: it goes onto the inner shelf under the next one), its IRM stance, the goal spot on the
    inner shelf (bind.inner, fridge frame) and a stance in front of the opening that places there with the grasp's
    base-frame hand class"""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    M = w.irm_map()
    if M is None:
        raise S5.SampleError("cooler_place needs the IRM")
    from . import irm as I, primitives as PR
    L = S._open_articulated()
    a, oa = w.asset(b["art"]), w.asset(b["obj"])
    inner = b["inner"]
    fprim, f, R, org, out_w, lat_w, front_face, box = _cooler_frame(S, w, a, L)
    src = S.surf("src")
    removed = w.scene_prims_of(b["obj"])
    reg = w.free_region(src, removed).buffer(-(oa.radius + rules.PLACE_EDGE_MARGIN_M))
    q = dict(grid=w.grid, fp=w.fp, k=S5.IRM_TOP, scene=w.scene(), walkable=w.on_main, scene_top=S5.IRM_SCENE_TOP, robust=True)
    zs = float(f["z"]) + float(inner["z"])                     # inner shelf top (world)
    for _ in range(40):
        p = S5._sample_point(S.rng, reg)
        if p is None:
            raise S5.SampleError(f"no free spot for {b['obj']} on {src.name}")
        oyaw = float(S.rng.uniform(-180, 180))
        z = w.plane_z(src, p) - oa.lo[2] + 0.002
        tg = I.Target.from_grasp_step(w.grasp_step(b["obj"], (p[0], p[1], z), oyaw, side_fwd=True))
        c1 = M.stances([tg], **q)
        if not c1:
            continue
        pick1, st1 = S._irm_pick(c1, p)
        cls = pick1["classes"][0]
        hand_dz = tg.obj["bottom_offset"] + PR.RELEASE_DZ_M + tg.obj["off"][2]
        st2 = g = None
        for _k in range(15):
            xl = float(S.rng.uniform(*inner["x"]))
            yl = float(S.rng.uniform(*inner["y"]))
            g = org + R @ [xl, yl]
            pt = I.Target(xyz=[g[0], g[1], zs + hand_dz], kind="place", classes_base=[cls])
            st2 = _cooler_stance(S, w, g, out_w, lat_w, front_face, box, lambda st: bool(M.target_classes(pt, st)))
            if st2 is not None:
                break
        if st2 is None:
            continue
        prim = S.uprim(b["obj"])
        pl = S5.Placement(prim, b["obj"], (round(p[0], 4), round(p[1], 4), round(z, 4)), round(oyaw, 2), src.name)
        L.placements = list(L.placements) + [pl]
        L.params["sites"] += [{"stance": S5._st(st1), "targets": [{"kind": "grasp", "obj": prim, "local": [0, 0, 0],
                                                                   "approach": "side"}]},
                              {"stance": S5._st(st2), "targets": [{"kind": "place", "obj": None,
                                                                   "xyz": [g[0], g[1], zs - oa.lo[2] + 0.01], "approach": "side"}]}]
        L.params["side_fwd"] = [prim]
        L.params["place_shelf"] = {"in": [round(float(-out_w[0]), 4), round(float(-out_w[1]), 4)],
                                   "front_d": round(float(inner["front"]) - xl, 4), "headroom": float(inner.get("headroom", 0.38))}
        L.params["targets"] = {"dst": [round(float(g[0]), 4), round(float(g[1]), 4), round(zs, 4)]}
        L.params["geo"].update(goal_xy=[round(float(g[0]), 4), round(float(g[1]), 4)], goal_top_z=round(zs, 4))
        L.params["card_objs"] = {"obj": prim, "art": fprim}
        return L
    raise S5.SampleError(f"no reachable spot on the inner shelf of {b['art']} for {b['obj']} from {src.name}")


ART_PUT_OPEN_DEG = 85.0   # art_put_close: door pushed open this far (bind.open_deg)
DOOR_STANCES = 5          # art_put_close: door stances from the card that the pair search tries
LOAD_STANCES = 16         # ... and load stances (nearest the item first) tried against each
CHAIN_STANCES = 4         # art_put_close: card stances kept per BMK, drawn from by the sampler (see _art_chain_stance)
ART_PUT_PULL_DEG = 35.0   # art_put_close: handle pull before the push (bind.pull_deg; full arc, no early stop)


def _s_art_put_close(S, tp):
    """art_put_close: fixed poses (bind.pose, world frame, the same for every asset variant of the BMK): the hinged
    asset on the table with its door to the robot, the item beside it, one robot stance (bind.pose.stance, or "card":
    the hinge card cell nearest the centre of the cells feasible for every asset in bind.card_variants). Goal = a spot
    on the cavity floor (bind.inner, asset frame: x / y ranges, floor z, front = door-plane coordinate along the front
    axis, headroom); the item is grasped level (side_fwd) and pushed straight in (place_shelf)."""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    a, oa = w.asset(b["art"]), w.asset(b["obj"])
    src = S.surf("src")
    pose = b["pose"]
    ax_, ay_, ayaw = (float(v) for v in pose["art"])
    yaw = math.radians(ayaw)
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    center = np.array([ax_, ay_])
    f_loc = np.asarray(a.front[:2], float)
    f_loc = f_loc / max(1e-9, float(np.linalg.norm(f_loc)))
    n = R @ f_loc                                                   # outward normal of the door face (world)
    h = np.asarray(a.handle if a.handle is not None else [0.4 * a.hi[0], a.lo[1], 0.0], float)
    hw = R @ h[:2]
    lat_dir = np.array([-n[1], n[0]])
    hs = 1.0 if float(np.dot(hw, lat_dir)) > 0 else -1.0
    z = w.plane_z(src, center) - a.lo[2] + 0.002
    prim_a = S.uprim(b["art"])
    pl_a = S5.Placement(prim_a, b["art"], (round(ax_, 4), round(ay_, 4), round(z, 4)), round(ayaw, 2), src.name)
    tg_h = {"kind": "handle", "obj": prim_a, "local": [float(v) for v in h], "approach": [float(-f_loc[0]), float(-f_loc[1]), 0.0],
            **({"grip_d": round(a.grip_d, 4)} if a.grip_d else {})}
    yaw_r = math.atan2(-n[1], -n[0])
    st_cfg = pose.get("stance", "card")
    if st_cfg == "card":
        cands = _art_card_stance(S, b, pl_a, tg_h, center, hw, n, hs, z, src)
        st = None
    else:
        st = (float(st_cfg[0]), float(st_cfg[1]), math.radians(float(st_cfg[2])) if len(st_cfg) > 2 else yaw_r)
    ox, oy, oyaw = (float(v) for v in pose["obj"])
    oz = w.plane_z(src, (ox, oy)) - oa.lo[2] + 0.002
    prim_o = S.uprim(b["obj"])
    pl_o = S5.Placement(prim_o, b["obj"], (round(ox, 4), round(oy, 4), round(oz, 4)), round(oyaw, 2), src.name)
    inner = b["inner"]
    gl = np.array([float(np.mean(inner["x"])), float(np.mean(inner["y"]))]) if "goal" not in inner else np.asarray(inner["goal"][:2], float)
    g = center + R @ gl
    zs = z + float(inner["z"])                                      # cavity floor (world)
    d_front = float(inner["front"]) - float(np.dot(gl, f_loc))     # door plane (coordinate along the outward front axis) to the goal
    geo = {"front": [round(float(n[0]), 4), round(float(n[1]), 4)], "furniture": [src.polygon],
           "goal_xy": [round(float(g[0]), 4), round(float(g[1]), 4)], "goal_top_z": round(zs, 4)}

    ap = "side" if b.get("side_grasp", True) else "top"
    tg_g = {"kind": "grasp", "obj": prim_o, "local": [0, 0, 0], "approach": ap}
    tg_p = {"kind": "place", "obj": None, "xyz": [float(g[0]), float(g[1]), zs - oa.lo[2] + 0.01], "approach": ap}

    def make(st_, st_load=None):
        st_load = st_ if st_load is None else st_load
        sites = [{"stance": S5._st(st_), "targets": [tg_h]},                 # door: open it
                 {"stance": S5._st(st_load), "targets": [tg_g, tg_p]},       # load: pick the item, set it inside
                 {"stance": S5._st(st_), "targets": [tg_h]}]                 # shut: back out and close it
        L = S._layout(st_, [pl_a, pl_o], sites, dict(geo), primary=center)
        L.params["door"] = {"joint": b.get("joint"), "hinge_side": -hs, "front_local": [float(v) for v in f_loc], "full": True}
        # playbook open_by_handle_shut_by_push: this is the default now, measured on 12-12 (handle arc opens in
        # 20 s and never failed; a fingertip push open took 308 s; re-grasping the handle on the open door to
        # shut it fought the door and spent the episode)
        no_push = not b.get("push_open", False)
        L.params["door"]["no_push"] = no_push
        # bind.close_push: opened by the handle (fast, 20 s on 12-12) and shut with the fingertips (no second
        # grasp on the open door, which fought it and spent the whole episode)
        L.params["close_push"] = bool(b.get("close_push", True)) and no_push
        L.params["close_on_handle"] = bool(b.get("close_on_handle", True))
        if b.get("close_margin_deg") is not None:   # how far outside the planned angle the close arc starts
            L.params["close_margin_deg"] = float(b["close_margin_deg"])
        if b.get("door_push_face_m") is not None:   # lead angle of the close sweep, see primitives.door_push_points
            L.params["door_push_face_m"] = float(b["door_push_face_m"])
        # no_push: one handle arc straight to open_deg; otherwise a short pull and then a fingertip push
        L.params["open_deg"] = float(b.get("open_deg", ART_PUT_OPEN_DEG)) if no_push else float(b.get("pull_deg", ART_PUT_PULL_DEG))
        L.params["push_deg"] = float(b.get("open_deg", ART_PUT_OPEN_DEG))
        if b.get("side_grasp", True):   # bind.side_grasp false: a short item is grasped from above (top grasp).
            # A level side grasp of a slim upright bottle is fragile: the open palm drove into it and shoved it
            # 0.26 m before the fingers closed (12-11 BMK-1 sim). Only items short enough for the wrist to clear
            # the cavity roof can use a top grasp.
            L.params["side_fwd"] = [prim_o]
        if b.get("side_grasp", True):
            # straight-in shelf place, and a release that backs out along the hand axis by the insertion depth.
            # With a top grasp the item is lowered in from above instead: that retreat became a 0.21 m pull along
            # the vertical hand axis and ran joint 6 into its limit (12-11 mini fridge verify)
            L.params["place_shelf"] = {"in": [round(float(-n[0]), 4), round(float(-n[1]), 4)], "front_d": round(d_front, 4),
                                       "headroom": float(inner.get("headroom", 0.18))}
        L.params["targets"] = {"dst": [round(float(g[0]), 4), round(float(g[1]), 4), round(zs, 4)]}
        L.params["card_objs"] = {"obj": prim_o, "art": prim_a}
        if b.get("fix_art", True):            # the appliance is pinned where it stands (bind.fix_art: false to free it)
            L.params["fixed_prims"] = [prim_a]
            if b.get("fix_kg"):               # ... with this root mass, where the default still lets a push shift it
                L.params["fixed_kg"] = float(b["fix_kg"])
        L.params["reach_by_plan"] = True      # reach / robust: the plan check (s5 plan_check) decides, not the IRM
        return L
    if st is None:
        st, st_load = _art_chain_stance(S, b, cands, make, (center, n, yaw_r, np.asarray(pose["obj"][:2], float), g))
        return make(st, st_load)
    return make(st)


def _art_load_cands(S, n, yaw_r, item_xy, goal_xy):
    """stances for the load half: in front of the midpoint of item and goal, facing the asset, near enough that the
    card model reaches both. Cheap prefilter; the pair search below runs the real plan check."""
    np = _np()
    S5 = _S5()
    w = S.w
    fwd, left = -n, np.array([-math.sin(yaw_r), math.cos(yaw_r)])
    mid = 0.5 * (np.asarray(item_xy, float) + np.asarray(goal_xy, float))
    out = []
    for d in (0.56, 0.62, 0.68, 0.74, 0.80):   # the robot body must clear the table: closer stances are all rejected
        for lat in (-0.28, -0.20, -0.12, -0.04, 0.04, 0.12, 0.20, 0.28):
            xy = mid - fwd * d - left * lat
            out.append((d, abs(lat), (float(xy[0]), float(xy[1]), yaw_r)))
    out.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in out]


def _art_chain_stance(S, b, cands, make, load_geo=None):
    """first card stance (nearest the asset first) whose whole open -> put -> close plan passes the scene-free host
    check; cached with the cards (every sampler draw of the BMK gets the same stance)"""
    import hashlib
    import json as _json
    from . import reach_check
    w = S.w
    key = "chain2_" + hashlib.sha1(_json.dumps([6, bool(w.cfg.get("door_stance_spread")), cands, b.get("pose"), b.get("inner"), b.get("obj"), b.get("art"),
                                               b.get("pull_deg"), b.get("open_deg"), w.rc.get("arm")],
                                              sort_keys=True, default=str).encode()).hexdigest()[:16]

    def search(spread=False):
        kinds, pl, found = {}, w.hinge_cards().planner(), []
        # why: a bucket name and a count ("[('clearance', 80)]") says a stance failed but not by how much, so
        # every diagnosis was a guess-rerun loop (12-13: four open_deg probes and a push_open probe, hours, all
        # negative; the real cause was visible in one number, clearance -0.237 m, the moment it was printed).
        # keep the best value of each bucket and where it happened: the first line of the failure is the evidence.
        best_c, best_at, kinds_at, box = None, None, {}, None
        S5 = _S5()
        loads = _art_load_cands(S, load_geo[1], load_geo[2], load_geo[3], load_geo[4]) if load_geo else [None]
        # the n nearest stances first, and only if none of them plans the whole chain, the same count spread over
        # the distance bands. One global order could not serve both: the nearest-first order is what the 12-12
        # microwave passed with (spreading it picked a stance whose close push shoved the robot's own base), while
        # the wider BMKs find nothing in the near band at all. Trying them in order costs a second pass only when
        # the first finds nothing, which is a layout that was going to be rejected anyway (12-13).
        door_c = (_spread_by_range(cands, b, DOOR_STANCES) if (spread or w.cfg.get("door_stance_spread"))
                  else cands[:DOOR_STANCES])
        pairs = [(d_, l_) for d_ in door_c for l_ in loads[:LOAD_STANCES]]
        for i, (st_, stl_) in enumerate(pairs):
            L = make(tuple(st_), None if stl_ is None else tuple(stl_))
            grid = S5._obstacle_grid(w, L)
            c = min(grid.rect_clearance((st_[0], st_[1]), st_[2], w.fp),
                    grid.rect_clearance(((stl_ or st_)[0], (stl_ or st_)[1]), (stl_ or st_)[2], w.fp))
            box = ([st_[0], st_[0], st_[1], st_[1]] if box is None else
                   [min(box[0], st_[0]), max(box[1], st_[0]), min(box[2], st_[1]), max(box[3], st_[1])])
            if best_c is None or c > best_c:
                best_c, best_at = float(c), [float(v) for v in st_[:3]]
            if c < S5.rules.ROBOT_START_CLEARANCE_M:      # robot body against the table / scene: never a stance
                kinds["clearance"] = kinds.get("clearance", 0) + 1
                continue
            try:
                # s5 plan check (scene-aware planner, precheck on), not the scene-free one of the card: the
                # scene-free check accepts stances closer to the asset than s5 then allows, so every sample was
                # rejected with plan:ik (12-11 BMK-1 top grasp)
                L.checks = {"nav": {"ok": True, "detail": {"legs": []}}}
                r = S5.plan_check(w, S.t, L)
            except Exception as e:  # noqa: BLE001
                r = {"ok": False, "kind": f"build:{type(e).__name__}", "error": str(e)[:200]}
            if not r.get("ok"):
                d_ = r.get("detail") or {}
                r = {"ok": False, "kind": d_.get("kind") or "plan", "error": str(d_.get("error") or "")[:200]}
            if r.get("ok"):
                # keep several: only the genie verify (s5 verify_expand) sees arm crossing and posture limits, so
                # the sampler must be able to offer s5 another stance instead of the same one every round
                found.append([[float(v) for v in st_], None if stl_ is None else [float(v) for v in stl_]])
                if len(found) >= CHAIN_STANCES:
                    break
                continue
            k = f"{r.get('kind')}: {str(r.get('error'))[:200]}"
            kinds[k] = kinds.get(k, 0) + 1
            kinds_at.setdefault(k, [float(v) for v in st_[:3]])
        return {"stance": (found[0][0] if found else None), "stances": found, "tried": i + 1, "kinds": kinds,
                "best_clear": best_c, "best_clear_at": best_at, "kinds_at": kinds_at, "stance_box": box}
    res = w.hinge_cards().get(key, search)
    sts = res.get("stances") or []
    if not sts and not w.cfg.get("door_stance_spread"):
        # nothing in the near band plans the chain: try the same count spread over the distance bands before
        # giving up (the wider BMKs have no workable near stance at all). Cached under its own key.
        res2 = w.hinge_cards().get(key + "_spread", lambda: search(spread=True))
        if res2.get("stances"):
            res, sts = res2, res2["stances"]
        else:
            res.setdefault("kinds", {})
            res["spread_tried"] = _chain_why(res2)
    if not sts:
        raise _S5().SampleError("hinge card: no stance pair plans the whole chain (" + _chain_why(res)
                                + ("; spread band: " + res["spread_tried"] if res.get("spread_tried") else "") + ")")
    d_, l_ = sts[int(S.rng.integers(len(sts)))]
    return tuple(d_), (None if l_ is None else tuple(l_))


def _spread_by_range(cands, b, n: int):
    """the n door stances to try: the nearest of each distance band first, not the n nearest

    The card candidates are sorted by (distance, |lateral|) and one band holds 8 lateral cells, so the n nearest
    were all the same distance from the asset - the search never tried standing further back. 12-13: the mini
    fridge failed all 80 pairs with the stance box y[-2.49,-2.49] (zero spread), each one 0.17 m inside the table,
    while four further bands were on the list and never reached. Same count of pairs, so the same cost.
    """
    pose = (b.get("pose") or {}).get("art") or [0.0, 0.0, 0.0]
    bands: dict[int, list] = {}
    for c in cands:
        d = math.hypot(float(c[0]) - float(pose[0]), float(c[1]) - float(pose[1]))
        bands.setdefault(int(round(d / 0.06)), []).append(c)
    out, keys = [], sorted(bands)
    while keys and len(out) < n:
        for k in list(keys):
            if not bands[k]:
                keys.remove(k)
                continue
            out.append(bands[k].pop(0))
            if len(out) >= n:
                break
    return out


def _chain_why(res: dict) -> str:
    """the chain-stance failure as evidence: how many of each bucket, the best value reached, and where

    A bucket name alone ("clearance x80") cannot tell "the stance is 2 cm too close" from "the robot is standing
    inside the table", and those need opposite fixes. The clearance line carries the best (largest) value and the
    stance that reached it; every other bucket carries the first stance that hit it, so it can be re-run by hand.
    The stance box is the last line of defence: when every stance sits on one side of the surface, the asset is
    facing the wrong way and no knob in the task will fix it.
    """
    need = _S5().rules.ROBOT_START_CLEARANCE_M
    parts = [f"{res['tried']} tried"]
    box = res.get("stance_box")
    if box:
        parts.append("stances x[%.2f,%.2f] y[%.2f,%.2f]" % tuple(box))
    for k, n_ in sorted(res.get("kinds", {}).items(), key=lambda kv: -kv[1])[:3]:
        if k == "clearance" and res.get("best_clear") is not None:
            a = res.get("best_clear_at") or [0.0, 0.0, 0.0]
            parts.append("clearance x%d: best %+.3f m (need %+.3f) at (%.2f, %.2f, %+.0f deg)"
                         % (n_, res["best_clear"], need, a[0], a[1], math.degrees(a[2])))
            continue
        a = (res.get("kinds_at") or {}).get(k)
        parts.append("%s x%d" % (k, n_) + ("" if not a else " at (%.2f, %.2f, %+.0f deg)"
                                           % (a[0], a[1], math.degrees(a[2]))))
    return "; ".join(parts)


def _art_card_stance(S, b, pl_a, tg_h, center, hw, n, hs, z, src):
    """robot stance candidates from the hinge card(s): the cells feasible for every asset of bind.card_variants (default:
    the bound one) at this pose, nearest the asset first (deterministic: same stance for all variants)"""
    np = _np()
    S5 = _S5()
    from . import hinge_card as HC
    w = S.w
    yaw_r = math.atan2(-n[1], -n[0])
    fwd, left = -n, np.array([-math.sin(yaw_r), math.cos(yaw_r)])
    cards = []
    for vid in b.get("card_variants") or [b["art"]]:
        va = w.asset(vid)
        f_loc = np.asarray(va.front[:2], float)
        f_loc = f_loc / max(1e-9, float(np.linalg.norm(f_loc)))
        h = np.asarray(va.handle if va.handle is not None else [0.4 * va.hi[0], va.lo[1], 0.0], float)
        yaw = math.radians(pl_a.yaw_deg)
        Rv = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        vz = w.plane_z(src, center) - va.lo[2] + 0.002
        h_w = center + Rv @ h[:2]
        lat_dir = np.array([-n[1], n[0]])
        vhs = 1.0 if float(np.dot(Rv @ h[:2], lat_dir)) > 0 else -1.0
        vpl = S5.Placement(pl_a.prim, vid, (pl_a.xyz[0], pl_a.xyz[1], round(vz, 4)), pl_a.yaw_deg, pl_a.support)
        vtg = dict(tg_h, local=[float(v) for v in h], approach=[float(-f_loc[0]), float(-f_loc[1]), 0.0])
        if va.grip_d:
            vtg["grip_d"] = round(va.grip_d, 4)
        else:
            vtg.pop("grip_d", None)

        def make(st_, vpl=vpl, vtg=vtg, vhs=vhs, f_loc=f_loc, vid=vid):
            L_ = S._layout(st_, [vpl], [{"stance": S5._st(st_), "targets": [vtg]}], {"front": [float(n[0]), float(n[1])]}, primary=center)
            L_.params["door"] = {"joint": b.get("joint") if vid == b["art"] else (b.get("variant_joints") or {}).get(vid, b.get("joint")),
                                 "hinge_side": -vhs, "front_local": [float(v) for v in f_loc], "full": True}
            L_.params["open_deg"] = (float(b.get("open_deg", ART_PUT_OPEN_DEG)) if not b.get("push_open", False)
                                     else float(b.get("pull_deg", ART_PUT_PULL_DEG)))
            return L_
        # door-only task on that asset (the card layout holds the door asset only: the full task would not build)
        task = _door_task(S.t, vid, b.get("joint") if vid == b["art"] else (b.get("variant_joints") or {}).get(vid, b.get("joint")))
        z_rel = float(vz + h[2] - w.meta.floor_z)
        key = HC.card_key(w, vid, str(task.bindings.get("joint")), z_rel,
                          float(b.get("open_deg", ART_PUT_OPEN_DEG)) if not b.get("push_open", False)
                          else float(b.get("pull_deg", ART_PUT_PULL_DEG)))
        c = w.hinge_cards().get(key, lambda: HC.build_card(w, task, make, h_w, fwd, left, yaw_r))
        cards.append((c, h_w))
    # the cards are in handle offsets of each variant; one stance -> convert each card's cells to stance positions
    sets = []
    for c, h_w in cards:
        sets.append({(round(float(h_w[0] - fwd[0] * x - left[0] * y), 2), round(float(h_w[1] - fwd[1] * x - left[1] * y), 2))
                     for x, y in c["ok"]})
    common = set.intersection(*sets) if sets else set()
    if not common:       # stance grids of variants with different handle positions are offset: match within 3 cm
        base = sets[0]
        common = {p for p in base if all(any(abs(p[0] - q[0]) <= 0.03 and abs(p[1] - q[1]) <= 0.03 for q in s2) for s2 in sets[1:])}
    if not common:
        raise S5.SampleError(f"hinge card: no common stance for {b.get('card_variants') or [b['art']]} "
                             f"({[len(c['ok']) for c, _ in cards]} cells each)")
    # nearest the asset first (the cavity is the far target), then the most central across: the chain check picks
    pts = sorted(common, key=lambda p: (round(float(np.dot(np.subtract(center, p), -n)), 3),
                                        round(abs(float(np.dot(np.subtract(p, center), [-n[1], n[0]]))), 3)))
    return [[float(p[0]), float(p[1]), yaw_r] for p in pts]


def _door_task(t, aid, joint):
    """a door-only (open_articulated-like) copy of task t bound to asset aid: hinge cards of the BMK's asset variants"""
    import copy as _copy
    t2 = _copy.deepcopy(t)
    t2.bindings = dict(t2.bindings, art=aid, joint=joint)
    t2.skills = ["grasp(handle)", "follow_joint(joint, open)", "release(handle)"]
    return t2


PULL_DEEP_M = 0.15        # pull_front: item centre at least this far behind the aisle-side edge at the start
PULL_FRONT_M = 0.07       # pull_front: reference puts the item centre this far behind the edge
PULL_FRONT_ZONE_M = 0.10  # pull_front: judge's front strip (from the edge into the layer)
PULL_BEARING_MAX_DEG = 75.0  # pull_front: item bearing from the stance heading


def _s_pull_front(S, tp):
    """the item deep on a shelf layer under another layer; goal straight towards the aisle edge; one IRM stance that
    reaches both the shelf front grasp and the front place (start = that stance)"""
    S5 = _S5()
    w, b = S.w, S.b
    M = w.irm_map()
    if M is None:
        raise S5.SampleError("pull_front needs the IRM")
    from . import irm as I, primitives as PR
    src = S.surf("src")
    aid = b["obj"]
    a = w.asset(aid)
    removed = w.scene_prims_of(aid)
    region = w.free_region(src, removed).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M))
    front = S._front_strip(src, PULL_FRONT_ZONE_M)
    for _ in range(60):
        p = S5._sample_point(S.rng, region)
        if p is None:
            break
        yaw = float(S.rng.uniform(-180, 180))
        z = w.plane_z(src, p) - a.lo[2] + 0.002
        step = w.grasp_step(aid, (p[0], p[1], z), yaw)
        sh = step.get("shelf")
        if not sh:
            raise S5.SampleError(f"{src.name} is not a shelf layer under another layer")
        if sh["front_d"] < PULL_DEEP_M:
            continue
        g = (p[0] + sh["in"][0] * -(sh["front_d"] - PULL_FRONT_M), p[1] + sh["in"][1] * -(sh["front_d"] - PULL_FRONT_M))
        if not region.contains(S5._pt(g)) or not front.contains(S5._pt(g)):
            continue
        tg = I.Target.from_grasp_step(step)
        hand_dz = tg.obj["bottom_offset"] + PR.RELEASE_DZ_M + tg.obj["off"][2]
        pt = I.Target(xyz=[g[0], g[1], src.top_z + hand_dz], kind="place", frames=tg.frames)
        cands = M.stances([tg, pt], grid=w.grid, fp=w.fp, k=S5.IRM_TOP, scene=w.scene(), walkable=w.on_main,
                          scene_top=S5.IRM_SCENE_TOP, robust=True)
        # one stance for the deep grasp and the front place: the right hand reaches forward-right, so allow the item up
        # to PULL_BEARING_MAX_DEG off the heading (the s5 55 deg rule kept 1 of 1500 draws, mk_a2_pf 12-04)
        def _bear(c):
            x, y, yw = c["stance"]
            return abs((math.degrees(math.atan2(p[1] - y, p[0] - x)) - yw + 180.0) % 360.0 - 180.0)
        cands = [c for c in cands if _bear(c) <= PULL_BEARING_MAX_DEG]
        if not cands:
            continue
        _, st = S._irm_pick(cands)
        pl = S5.Placement(S.uprim(aid), aid, (round(p[0], 4), round(p[1], 4), round(z, 4)), round(yaw, 2), src.name)
        poly = front if front.geom_type == "Polygon" else max(front.geoms, key=lambda q: q.distance(S5._pt(g)) == 0)
        geo = _common_geo(S, src, st)
        geo.update(goal_xy=[round(g[0], 4), round(g[1], 4)], goal_top_z=src.top_z,
                   front_polygon=[[round(x, 4), round(y, 4)] for x, y in list(poly.exterior.coords)[:-1]])
        L = S._layout(st, [pl], [{"stance": S5._st(st), "targets": [_grasp_tg(S, pl)]}], geo, removed=removed,
                      primary=pl.xyz[:2])
        L.params["targets"] = {"dst": [round(g[0], 4), round(g[1], 4), round(float(src.top_z), 4)]}
        info = w.shelf_info((g[0], g[1]), float(src.top_z))
        if info:
            L.params["place_shelf"] = info
        L.params["card_objs"] = {"obj": pl.prim}
        return L
    raise S5.SampleError(f"no deep spot with a reachable front goal on {src.name}")


UPRIGHT_MAX_DEG = 10.0   # upright: item up axis to world up at the end
UPRIGHT_HAND_FWD_DEG = 60.0   # upright: the level hand after the turn within this of the stance heading


def _rotvec_apply(rv, v):
    from scipy.spatial.transform import Rotation as R
    return tuple(float(x) for x in R.from_rotvec(rv).apply(v))


def _s_upright(S, tp):
    """the item lying on its side on src (roll +-90 deg about its own x axis, random yaw), an IRM stance that reaches
    the top grasp across its width; start = that stance (layout params lie: prim -> roll)"""
    S5 = _S5()
    w, b = S.w, S.b
    M = w.irm_map()
    if M is None:
        raise S5.SampleError("upright needs the IRM")
    from . import irm as I
    src = S.surf("src")
    aid = b["obj"]
    a = w.asset(aid)
    removed = w.scene_prims_of(aid)
    r_lie = math.hypot(a.size[0], a.size[2]) / 2       # lying footprint (x and the long axis horizontal)
    reg = w.free_region(src, removed).buffer(-(r_lie + rules.PLACE_EDGE_MARGIN_M))
    for _ in range(40):
        p = S5._sample_point(S.rng, reg)
        if p is None:
            break
        roll = 90.0 if S.rng.random() < 0.5 else -90.0
        yaw = float(S.rng.uniform(-180, 180))
        # Rx(+90): z' = y -> bottom at lo_y; Rx(-90): z' = -y -> bottom at -hi_y
        z = w.plane_z(src, p) + (-float(a.lo[1]) if roll > 0 else float(a.hi[1])) + 0.002
        step = w.grasp_step(aid, (p[0], p[1], z), yaw)
        step["lie"] = roll
        tg = I.Target.from_grasp_step(step)
        cands = M.stances([tg], grid=w.grid, fp=w.fp, k=S5.IRM_TOP, scene=w.scene(), walkable=w.on_main,
                          scene_top=S5.IRM_SCENE_TOP, robust=True, bearing=S.bearing(p))
        if not cands:
            continue
        _, st = S._irm_pick(cands, p)
        # the turn leaves the hand level, pointing along the item long axis: keep it pointing away from the robot
        # (as the shelf front grasp; pointing back at the body ran joint 6 into its limit, mk_a2_up 12-03). The top
        # grasp frames are symmetric under a 180 deg yaw, so flipping the item keeps the IRM stance valid.
        u = (math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0)
        a_f = _rotvec_apply([c * math.radians(-roll) for c in u], (0.0, 0.0, -1.0))
        fwd = (math.cos(st[2]), math.sin(st[2]))
        d = a_f[0] * fwd[0] + a_f[1] * fwd[1]
        if d < 0:
            yaw, d = (yaw + 360.0) % 360.0 - 180.0, -d
        if d < math.cos(math.radians(UPRIGHT_HAND_FWD_DEG)):
            continue
        pl = S5.Placement(S.uprim(aid), aid, (round(p[0], 4), round(p[1], 4), round(z, 4)), round(yaw, 2), src.name)
        geo = _common_geo(S, src, st)
        L = S._layout(st, [pl], [{"stance": S5._st(st), "targets": [_grasp_tg(S, pl)]}], geo, removed=removed,
                      primary=pl.xyz[:2])
        L.params["lie"] = {pl.prim: roll}
        L.params["card_objs"] = {"obj": pl.prim}
        return L
    raise S5.SampleError(f"no IRM stance for the lying {aid} on {src.name}")


# ---- FRC twisting (12-04)
FRC_TIGHT_DEG = 180.0        # frc_tighten: cap turned clockwise this far (joint stops at -190 = tight; 12-05: was 360,
                             # six regrasp cycles, each one a chance to miss the cap)
FRC_UNLOCK_DEG = 150.0       # frc_unscrew: lid turned counter-clockwise this far (bayonet frees it from ~155 deg)
FRC_LID_OFF_M = 0.05         # frc_unscrew: lid lifted this far off the rim (prismatic joint)
FRC_SCREW_DEG = 720.0        # frc_screw: two turns clockwise (oracle commands -1500: the tip drives the screw at ~40-50 %; the joint stops at -800)
FRC_SCREW_CMD_PER_TURN = 900.0   # frc_screw bind.turns: oracle command per required turn (12-05: 1 turn = 900, 2 turns stay -1500)


def screw_deg(b: dict) -> float:
    """frc_screw: degrees the screw must turn (bind.turns, default FRC_SCREW_DEG = 2 turns)"""
    return 360.0 * float(b["turns"]) if b.get("turns") is not None else FRC_SCREW_DEG
FRC_TILT_DEG = 15.0          # bottle / jar / board must not tilt this much
FRC_LIFT_CM = 3.0            # ... nor be lifted
FRC_BOARD_MOVE_CM = 2.0      # frc_screw: the board must not be pushed away
FRC_HOLDER_LOCAL = (0.07, 0.0)     # screw_board: holder hole centre in the board frame (tools/frc_assets.py)
FRC_SCREW_LOCAL = (-0.05, 0.0, 0.037)   # screw head top in the board frame (2 mm gap over the plate)
FRC_PLATE_TOP_M = 0.03       # board plate top above the board origin (the screwdriver tip rests on it)


def _s_twist(S, tp):
    """FRC cap / lid: the articulated bottle / jar alone on src, an IRM stance for its top grasp (provided grasps on the
    cap / lid); the twist itself is checked by primitives.expand in s5 verify_expand"""
    S5 = _S5()
    src = S.surf("src")
    aid = S.b["obj"]
    removed = S.w.scene_prims_of(aid)
    pl, st = _irm_place_and_stance(S, src, aid, removed, tries=60)
    geo = _common_geo(S, src, st)
    L = S._layout(st, [pl], [{"stance": S5._st(st), "targets": [dict(_grasp_tg(S, pl), approach="top")]}], geo,
                  removed=removed, primary=pl.xyz[:2])
    L.params["card_objs"] = {"obj": pl.prim}
    return L


def _s_screw(S, tp):
    """FRC screw: the board on src, the screwdriver standing tip-down in the board's holder; one IRM stance reaches
    the screwdriver's top grasp in the holder and above the screw head"""
    S5 = _S5()
    w, b = S.w, S.b
    M = w.irm_map()
    if M is None:
        raise S5.SampleError("frc_screw needs the IRM")
    from . import irm as I
    src = S.surf("src")
    bid, tid = b["obj"], b["tool"]
    ba = w.asset(bid)
    removed = w.scene_prims_of(bid) + w.scene_prims_of(tid)
    reg = w.free_region(src, removed).buffer(-(ba.radius + rules.PLACE_EDGE_MARGIN_M))
    for _ in range(60):
        p = S5._sample_point(S.rng, reg)
        if p is None:
            break
        yaw = float(S.rng.uniform(-180, 180))
        z = w.plane_z(src, p) - ba.lo[2] + 0.002
        c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        loc = lambda v: (p[0] + c * v[0] - s_ * v[1], p[1] + s_ * v[0] + c * v[1])  # noqa: E731
        hx, hy = loc(FRC_HOLDER_LOCAL)
        sx, sy = loc(FRC_SCREW_LOCAL[:2])
        t_xyz = (hx, hy, z + FRC_PLATE_TOP_M + 0.0005)
        tg1 = I.Target.from_grasp_step(w.grasp_step(tid, t_xyz, 0.0))
        tg2 = I.Target.from_grasp_step(w.grasp_step(tid, (sx, sy, z + FRC_SCREW_LOCAL[2]), 0.0))
        cands = M.stances([tg1, tg2], grid=w.grid, fp=w.fp, k=S5.IRM_TOP, scene=w.scene(), walkable=w.on_main,
                          scene_top=S5.IRM_SCENE_TOP, robust=True, bearing=S.bearing(p))
        if not cands:
            continue
        _, st = S._irm_pick(cands, p)
        bp = S5.Placement(S.uprim(bid), bid, (round(p[0], 4), round(p[1], 4), round(z, 4)), round(yaw, 2), src.name)
        tp_ = S5.Placement(S.uprim(tid), tid, (round(hx, 4), round(hy, 4), round(t_xyz[2], 4)), 0.0, bp.prim)
        geo = _common_geo(S, src, st)
        L = S._layout(st, [bp, tp_], [{"stance": S5._st(st), "targets": [dict(_grasp_tg(S, tp_), approach="top")]}], geo,
                      removed=removed, primary=bp.xyz[:2])
        L.params["card_objs"] = {"obj": bp.prim, "tool": tp_.prim}
        L.params["targets"] = {"screw": [round(sx, 4), round(sy, 4), round(z + FRC_SCREW_LOCAL[2], 4)]}
        return L
    raise S5.SampleError(f"no IRM stance reaching the screwdriver holder and the screw of {bid} on {src.name}")


CART_GRIP_NEAR_CM = 3.0  # cart_grip: gripper centre to the cart's box (the bar is its rim)
SLOT_GAP_M = 0.05      # place_slot: free space left on each side of the item in the slot (doc easy level: 5 cm)
SLOT_REACH_M = 0.04    # place_slot: item centre to the slot centre


def _s_place_slot(S, tp):
    """place_on layout, then bind.neighbors on the goal surface on both sides of the goal along the stance's lateral
    axis, SLOT_GAP_M clear of the item"""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    L = _s_place_on(S, tp)
    dst = S.surf("dst")
    g = np.asarray(L.params["geo"]["goal_xy"], float)
    yaw = math.radians(L.params["sites"][-1]["stance"][2])
    lat = np.array([-math.sin(yaw), math.cos(yaw)])
    ra = w.asset(b["obj"]).radius
    reg = w.free_region(dst, L.params.get("moved_scene_objects") or [])
    out = []
    for k, (nid, side) in enumerate(zip(b["neighbors"], (1.0, -1.0))):
        a = w.asset(nid)
        q = g + side * (ra + SLOT_GAP_M + a.radius) * lat
        if not reg.buffer(-(a.radius + 0.01)).contains(S5._pt(q)):
            raise S5.SampleError(f"no room for neighbour {nid} beside the slot on {dst.name}")
        z = w.plane_z(dst, q) - a.lo[2] + 0.002
        out.append(S5.Placement(S.uprim(nid), nid, (round(float(q[0]), 4), round(float(q[1]), 4), round(float(z), 4)),
                                round(float(S.rng.uniform(-180, 180)), 2), dst.name))
    L.placements = list(L.placements) + out
    L.params["card_objs"].update({f"n{k}": p.prim for k, p in enumerate(out, 1)})
    return L


def _s_carry_nav(S, tp):
    """the carried container (+ bind.contents inside) on src at a grasp stance; the landmark on dst in front of a
    second (geometric) stance where the robot stops holding the container"""
    S5 = _S5()
    w, b = S.w, S.b
    src, dst = S.surf("src"), S.surf("dst")
    aid, mark = b["obj"], b["landmark"]
    contents = list(b.get("contents") or [])
    removed = sum((w.scene_prims_of(x) for x in set([aid, mark] + contents)), [])
    try:
        st = S.stance(src, need_area=_need(S, [aid]), removed=removed, radius=min(w.asset(aid).radius, 0.06))
        pl = _place_items(S, src, st, [aid], removed)[0]
    except S5.SampleError:
        pl, st = _irm_place_and_stance(S, src, aid, removed)
    ca = w.asset(aid)
    plc = [pl]
    lo_box, _ = _box_of(ca)
    for x, q in zip(contents, _inside_points(S, ca, pl, len(contents))):
        a = w.asset(x)
        z = pl.xyz[2] + lo_box[2] - a.lo[2] + 0.005
        plc.append(S5.Placement(S.uprim(x), x, (round(float(q[0]), 4), round(float(q[1]), 4), round(float(z), 4)), 0.0, pl.prim))
    mpl, st2 = _face_stance(S, dst, mark, removed)
    if math.hypot(st2[0] - st[0], st2[1] - st[1]) < rules.MIN_NAV_DISTANCE_M:
        raise S5.SampleError("carry distance below the minimum nav distance")
    plc.append(mpl)
    geo = _common_geo(S, src, st)
    geo["furniture"] = [src.polygon, dst.polygon]
    sites = [{"stance": S5._st(st), "targets": [_grasp_tg(S, pl)]}, {"stance": S5._st(st2), "targets": []}]
    L = S._layout(st, plc, sites, geo, removed=removed, primary=pl.xyz[:2])
    L.params["nav_any_leg"] = True        # starts at the grasp stance: the carry leg is the navigation
    L.params["card_objs"] = {"obj": pl.prim, "mark": mpl.prim,
                             **{f"c{i}": p.prim for i, p in enumerate([p for p in plc if p.support == pl.prim], 1)}}
    return L


def _s_cart(S, tp):
    """push_then_load geometry (items on the counter mark where the cart must go), no loading: the loading site keeps
    its stance (the plan walks there after releasing the cart) but not its grasp / drop targets, which push_then_load
    checks for reach and which rejected ~60 % of the draws of a push-only task (11-30)"""
    L = S._push_then_load()
    if L is not None and len(L.params.get("sites") or []) > 1:
        L.params["sites"][1]["targets"] = []
    return L


def _s_push(S, tp):
    """object on the table; goal spot PUSH_DIST along the stance's lateral / forward direction, inside the sector"""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    aid = b["obj"]
    a = w.asset(aid)
    removed = w.scene_prims_of(aid)
    st = S.stance(src, need_area=0.02, removed=removed, radius=a.radius)
    region = w.free_region(src, removed).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M)).intersection(S5._sector(st[:2], st[2]))
    d = float(b.get("push_m", 0.18))
    for _ in range(80):
        p = S5._sample_point(S.rng, region)
        if p is None:
            break
        ang = st[2] + math.pi / 2 * (1 if S.rng.random() < 0.5 else -1)     # sideways push (the hand stays in reach)
        g = np.asarray(p) + d * np.array([math.cos(ang), math.sin(ang)])
        if region.contains(S5._pt(g)):
            break
    else:
        p = None
    if p is None:
        raise S5.SampleError(f"no push line on {src.name}")
    yaw = math.degrees(ang) - 0.0
    z = w.plane_z(src, p) - a.lo[2] + 0.002
    plc = [S5.Placement(S.uprim(aid), aid, (round(p[0], 4), round(p[1], 4), round(z, 4)), round(yaw, 2), src.name)]
    # push line ends: "touch" = plain reach of a point (the IRM only models grasps and the places after them)
    tg = [{"kind": "touch", "obj": None, "xyz": [float(p[0]), float(p[1]), z], "approach": "top"},
          {"kind": "touch", "obj": None, "xyz": [float(g[0]), float(g[1]), z], "approach": "top"}]
    geo = _common_geo(S, src, st)
    geo.update(goal_xy=[round(float(g[0]), 4), round(float(g[1]), 4)], push_dir=[math.cos(ang), math.sin(ang)])
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": tg}], geo, removed=removed, primary=p)
    L.params["targets"] = {"goal": [round(float(g[0]), 4), round(float(g[1]), 4), round(src.top_z, 4)]}
    L.params["card_objs"] = {"obj": plc[0].prim}
    return L




# ---------------------------------------------------------------- NPH 推动（12-11, PSH-1 / PSH-2 / PSH-3）
PUSH_FIXED_GAP_M = 0.03       # fixed poses: objects must stand this far apart (the numbers are hand-made)
PUSH_MAT_MARGIN_M = 0.02      # push_onto judge: the pad's box shrunk by this (the centre inside = mostly on it)


TIDY_REST_M = 0.002          # objects start this far above their support
TIDY_GAP_M = 0.01            # hand-made poses: at least this far apart


def _tidy_top(S, name, xy) -> float:
    """height things rest at on a surface: its fitted plane, plus the flat plate of scene.flat_supports"""
    flat = rules.flat_support((S.w.ctx.p.scene or {}).get("flat_supports"), name)
    return float(S.w.plane_z(S.w.surface(name, S.hints), xy)) + (rules.FLAT_SUPPORT_OFFSET_M if flat else 0.0)


def tidy_variants(chain: dict) -> list:
    """the layouts of a tidy_chain: the chain itself, then one per entry of chain.layouts. An entry overrides start /
    fixtures / q_ready (fixtures per asset) and, in `legs`, the given keys of each leg (same order as chain.legs)."""
    base = {k: v for k, v in chain.items() if k != "layouts"}
    out = [base]
    for v in chain.get("layouts") or []:
        bad = set(v) - {"start", "fixtures", "legs", "q_ready"}
        lv = v.get("legs") or [{}] * len(base["legs"])
        if bad or len(lv) != len(base["legs"]) or set(v.get("fixtures") or {}) - set(base["fixtures"]):
            raise ValueError(f"tidy_chain layouts: bad entry {sorted(bad) or list(v)}")
        out.append({**base, **v, "fixtures": {**base["fixtures"], **(v.get("fixtures") or {})},
                    "legs": [{**a, **b} for a, b in zip(base["legs"], lv)]})
    return out


def _s_tidy(S, tp):
    """the first of the given layouts (tidy_variants) that is not accepted yet"""
    S5 = _S5()
    last = None
    for ch in tidy_variants(S.b["chain"]):
        last = _tidy_layout(S, ch)
        if not any(S5._similar_keys(S5._sim_key(last), k) for k in getattr(S, "acc_keys", None) or []):
            return last
    return last


def _tidy_layout(S, ch):
    """N legs with fixed poses. bind.chain = {
        start: [x, y, yaw], removed: [scene prims taken out: their copies are placed as assets],
        fixtures: {asset id: [surface, x, y, yaw]},      # stay where they are (tray, kettle, tissue box)
        legs: [{at: [surface, x, y, yaw],                 # objs[i] at the start
                goal: {in: fixture asset, xy: [dx, dy], rest_dz: m, lo: [..], hi: [..]}   (container frame)
                    | {on: surface, xy: [x, y], yaw: deg | null, area: [[x, y], ...]},    # where its centre may end
                grasp: {pos, closing, open}, grasp_stance, grasp_route, place_stance, place_route, carry}],
        q_ready: {...} (optional posture the reference solution tries first)
        layouts: [...]  further layouts (tidy_variants)
        video_cams: [{"x": [lo, hi], "eye": [x, y, z], "tgt": [x, y, z]}] (optional fixed cameras of the episode video by
                    robot x; the follow camera behind the robot ends up inside walls in narrow rooms)}"""
    S5 = _S5()
    w, b = S.w, S.b
    objs = list(b["objs"])
    if len(ch["legs"]) != len(objs):
        raise S5.SampleError("tidy: one leg per object")
    removed = list(ch.get("removed") or [])
    plc, polys, top_of = [], [], {}

    def put(aid, surf, x, y, yaw):
        a = w.asset(aid)
        z = _tidy_top(S, surf, (x, y))
        p = S5.Placement(S.uprim(aid), aid, (round(float(x), 4), round(float(y), 4), round(z - float(a.lo[2]) + TIDY_REST_M, 4)),
                         round(float(yaw), 2), "")         # support "": checked here, not by the sampling rules of s5
        poly = S5.rect_poly(p.xyz[:2], math.radians(p.yaw_deg), a.lo, a.hi)
        from shapely.geometry import Polygon
        if not Polygon(w.surface(surf, S.hints).polygon).buffer(0.02).contains(poly):
            raise S5.SampleError(f"tidy: {aid} at {p.xyz[:2]} hangs over the edge of {surf}")
        for q, qp, qs in polys:
            if qs == surf and qp.distance(poly) < TIDY_GAP_M:
                raise S5.SampleError(f"tidy: {aid} and {q} are {qp.distance(poly) * 100:.1f} cm apart on {surf}")
        polys.append((aid, poly, surf))
        plc.append(p)
        top_of[aid] = z
        return p
    movers = [put(aid, *lg["at"]) for aid, lg in zip(objs, ch["legs"])]
    fixed = {aid: put(aid, *v) for aid, v in ch["fixtures"].items()}
    names = {b.get("src"), b.get("dst")} | {lg["at"][0] for lg in ch["legs"]} | {lg["goal"]["on"] for lg in ch["legs"] if "on" in lg["goal"]}
    geo = {"furniture": [[list(q) for q in w.surface(n, S.hints).polygon] for n in sorted(x for x in names if x)]}
    sites, legs = [], []
    for i, (aid, lg, p) in enumerate(zip(objs, ch["legs"], movers), 1):
        a, g = w.asset(aid), lg["goal"]
        if "in" in g:
            c = fixed[g["in"]]
            xy = fixed_xy((c.xyz[0], c.xyz[1], math.radians(c.yaw_deg)), g.get("xy") or (0.0, 0.0))
            z = c.xyz[2] + float(g.get("rest_dz", 0.0)) - float(a.lo[2])
            geo[f"goal_lo_{i}"], geo[f"goal_hi_{i}"] = list(g["lo"]), list(g["hi"])
            yaw = g.get("yaw")
        else:
            xy, yaw = g["xy"], g.get("yaw")
            top = _tidy_top(S, g["on"], xy)
            z = top - float(a.lo[2])
            geo[f"goal_poly_{i}"], geo[f"goal_top_{i}"] = [list(q) for q in g["area"]], round(top, 4)
        xyz = [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(z), 4)]
        legs.append({"obj": p.prim, "grasp": dict(lg["grasp"]), "grasp_stance": list(lg["grasp_stance"]),
                     "grasp_route": lg.get("grasp_route"), "place_stance": list(lg["place_stance"]),
                     "place_route": lg.get("place_route"), "carry": lg.get("carry"), "place": {"xyz": xyz, "yaw_deg": yaw}})
        sites += [{"stance": [float(v) for v in lg["grasp_stance"]], "targets": [_grasp_tg(S, p)]},
                  {"stance": [float(v) for v in lg["place_stance"]], "targets": [{"kind": "place", "obj": p.prim, "xyz": xyz}]}]
    st = ch["start"]
    L = S._layout((float(st[0]), float(st[1]), math.radians(float(st[2]))), plc, sites, geo, removed=removed, primary=movers[0].xyz[:2])
    L.params["chain"] = {"legs": legs, "q_ready": ch.get("q_ready"), "video_cams": ch.get("video_cams")}
    L.params["nav_any_leg"] = True        # the first thing may be close to the start; the carries are the navigation
    roles = {f"d{i}": p.prim for i, p in enumerate(movers, 1)}
    roles.update({f"f{i}": p.prim for i, p in enumerate(fixed.values(), 1)})
    L.params["card_objs"] = roles
    return L


def _tidy_card(spec, assets, instr) -> dict:
    """sequential: lifted_1, placed_1, lifted_2, ... - 2 N scored checkpoints, so every leg shows in the progress score.
    The order is enforced by the gate of the sequential card: lifted_i only counts after placed_(i-1).
    bind.any_order: the legs count in any order. bind.background: fixtures that are only scenery - nudging them is fine
    (dropping one on the floor still ends the episode, like any other thing in `related`).
    bind.any_pose: things that may end up lying down; only the place counts for them."""
    b = spec.bindings
    lie_ok = set(b.get("any_pose") or ())
    if lie_ok - set(b["objs"]):
        raise ValueError(f"tidy_chain any_pose: {sorted(lie_ok - set(b['objs']))} not in objs")
    ch, objs, fx = b["chain"], list(b["objs"]), list(b["chain"]["fixtures"])
    cat = lambda aid: assets[aid].category if aid in assets else "object"  # noqa: E731
    name = lambda aid: assets[aid].name_zh if aid in assets and assets[aid].name_zh else aid  # noqa: E731
    tilt, mv = float(b.get("end_tilt_deg", 15.0)), float(b.get("fixture_move_cm", 3.0))
    params = {"geo": {"type": "text"}}
    params.update({f"d{i}": _ref(cat(a)) for i, a in enumerate(objs, 1)})
    params.update({f"f{i}": _ref(cat(a)) for i, a in enumerate(fx, 1)})
    steps, at_goal, fails = [], [], {}
    for i, (aid, lg) in enumerate(zip(objs, ch["legs"]), 1):
        o, g = f"$d{i}", lg["goal"]
        if "in" in g:
            there = _inbox(o, f"$f{fx.index(g['in']) + 1}", f"$geo.goal_lo_{i}", f"$geo.goal_hi_{i}")
        else:
            there = {"on_polygon": {"obj": o, "polygon": f"$geo.goal_poly_{i}", "top_z": f"$geo.goal_top_{i}", "gap_cm": 2.0}}
        up = {"not": {"tilted": {"obj": o, "min_deg": tilt, "absolute": True}}}
        at_goal.append(there)
        steps += [{"id": f"lifted_{i}", "expr": {"all": [{"holding": {"obj": o}}, {"lifted": {"obj": o, "min_cm": 5}}]},
                   "keep_until": f"placed_{i}", "keep": {"holding": {"obj": o}}},
                  {"id": f"placed_{i}", "expr": {"all": [there, {"released": {"obj": o}}] + ([] if aid in lie_ok else [up])},
                   "hold_s": 1.0, "keep_until": "end"}]
        fails[f"never_lifted_{i}"] = {"desc": f"一直没拿起{name(aid)}", "when": {"not": {"step_done": {"id": f"lifted_{i}"}}}}
        fails[f"dropped_{i}"] = {"desc": f"{name(aid)}拿起后、放到位之前掉了", "when": {"step_lost": {"id": f"lifted_{i}"}}}
        fails[f"misplaced_{i}"] = {"desc": f"{name(aid)}拿起过，最后不在指定位置",
                                   "when": {"all": [{"step_done": {"id": f"lifted_{i}"}}, {"released": {"obj": o}}, {"not": there}]}}
        if aid not in lie_ok:
            fails[f"not_upright_{i}"] = {"desc": f"{name(aid)}放下后没有立正（倾斜 ≥ {tilt:g}°）",
                                         "when": {"all": [{"step_done": {"id": f"lifted_{i}"}}, {"released": {"obj": o}},
                                                          {"tilted": {"obj": o, "min_deg": tilt, "absolute": True}}]}}
    keep = [(k, a) for k, a in enumerate(fx, 1) if a not in (b.get("background") or ())]
    bump = {"any": [{"ever": {"moved_from_start": {"obj": f"$f{k}", "min_cm": mv}}} for k, _ in keep]
            + [{"ever": {"tilted": {"obj": f"$f{k}", "min_deg": 30}}} for k, _ in keep]}
    fails["fixture_disturbed"] = {"desc": f"{'、'.join(name(a) for _, a in keep)}被碰动 ≥ {mv:g} cm 或碰倒", "when": bump}
    fails["object_on_floor"] = {"desc": "有物品掉到地上", "when": {"event": {"type": "drop_outside"}}}
    fails["not_all_placed"] = {"desc": f"回合结束时 {len(objs)} 件没有都放到位", "when": {"not": {"all": at_goal}}}
    related = [f"$d{i}" for i in range(1, len(objs) + 1)] + [f"$f{k}" for k in range(1, len(fx) + 1)]
    c = _hdr(spec, "long_horizon", params, related, instr)
    c["order"] = "any" if b.get("any_order") else "sequential"
    c.update(steps=steps, goal={"all": [{"step_ok": {"id": f"placed_{i}"}} for i in range(1, len(objs) + 1)] + [{"not": bump}]},
             violations=VIOL, failure_tags={**fails, **_common_fail(related)})
    return c


# ---- 给客人取热饮（12-15，酒店大厅）：开微波炉门、取出纸杯放到旁边台面、关门、再把纸杯端到茶几上
SERVE_OPEN_DEG, SERVE_SHUT_DEG, SERVE_SPILL_DEG, SERVE_REST_DEG = 60.0, 5.0, 30.0, 10.0


def serve_variants(serve: dict) -> list:
    """the layouts of a serve_hot_drink task: [serve], or with serve.layouts one per entry: the shared keys of serve
    overridden by the entry. An entry may carry its name (L1 ...) and its own instruction_zh / instruction_en (another
    table). Needs layout.workers: 1 (the given layouts are taken one after the other)."""
    base = {k: v for k, v in serve.items() if k != "layouts"}
    return [{**base, **v} for v in serve["layouts"]] if serve.get("layouts") else [base]


def _s_serve(S, tp):
    """the first of the given layouts (serve_variants) that is not accepted yet"""
    S5 = _S5()
    last = None
    for v in serve_variants(S.b["serve"]):
        S._prims = set()                                  # each try is a layout of its own: no Microwave_2
        last = _serve_layout(S, v)
        last.name = v.get("name") or last.name
        if not any(S5._similar_keys(S5._sim_key(last), k) for k in getattr(S, "acc_keys", None) or []):
            return last
    return last


def serve_turn(v) -> float:
    """Largest heading change from the start over all base routes (deg). The base's yaw joint stops at +-360 deg from the
    start: a tour that winds up past it parks the robot facing the wrong way (12-16: the cup was let go over the floor)."""
    a = m = 0.0
    for n in ("start>hub", "hub>open", "open>hub", "hub>close", "close>hub", "hub>grasp", "grasp>place"):
        r = v["routes"][n]
        pts = r["pts"] if isinstance(r, dict) else r
        for p, q in zip(pts, pts[1:]):
            a += (q[2] - p[2] + 180.0) % 360.0 - 180.0
            m = max(m, abs(a))
    return m


def _serve_layout(S, v):
    """One layout with fixed poses. bind.serve (tools/microwave/serve_design.py of the galaxea_r1pro plugin):
      counter / table: {on: surface, area: [[x, y], ...], top: z}       where the cup may stand in between / at the end
      mw: {xyz, yaw} (asset pose, bolted down), cup_front: [x, y] (cup in the microwave, front frame), plate_z: turntable
      above the counter, spot: [x, y] world (cup on the counter), place: [x, y] world (cup on the table),
      start, hub, q_ready, open, close, grasp_stance, place_stance, routes, carry, video_cams"""
    from bmk_robot_galaxea_r1pro import serve_path as SP
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    art, cup = w.asset(b["art"]), w.asset(b["obj"])
    top, ttop = float(v["counter"]["top"]), float(v["table"]["top"])
    mw = v["mw"]
    pl_a = S5.Placement(S.uprim(b["art"]), b["art"], tuple(round(float(x), 4) for x in mw["xyz"]), round(float(mw["yaw"]), 2), "")
    Tf = SP.front_frame(mw["xyz"], mw["yaw"])
    cw = (Tf @ np.array([*v["cup_front"], 0.0, 1.0]))[:2]
    pl_c = S5.Placement(S.uprim(b["obj"]), b["obj"], (round(float(cw[0]), 4), round(float(cw[1]), 4),
                        round(top + float(v["plate_z"]) - float(cup.lo[2]) + 0.002, 4)), round(float(v.get("cup_yaw", 0.0)), 2), "")
    spot = (np.linalg.inv(Tf) @ np.array([*v["spot"], 0.0, 1.0]))[:2]
    geo = {"counter_poly": [list(q) for q in v["counter"]["area"]], "counter_top": round(top, 4),
           "table_poly": [list(q) for q in v["table"]["area"]], "table_top": round(ttop, 4),
           "furniture": [[list(q) for q in w.surface(n, S.hints).polygon] for n in (v["counter"]["on"], v["table"]["on"])]}
    xyz = [float(v["place"][0]), float(v["place"][1]), round(ttop - float(cup.lo[2]), 4)]
    rt = v["routes"]
    if serve_turn(v) > 345.0:
        raise ValueError(f"serve layout {v.get('name')}: the base turns {serve_turn(v):.0f} deg from the start, its yaw joint stops at 360")
    sites = [{"stance": [float(x) for x in v["open"]["stance"]], "targets": [_grasp_tg(S, pl_c)]},
             {"stance": [float(x) for x in v["place_stance"]], "targets": [{"kind": "place", "obj": pl_c.prim, "xyz": xyz}]}]
    st = v["start"]
    L = S._layout((float(st[0]), float(st[1]), math.radians(float(st[2]))), [pl_a, pl_c], sites, geo, primary=pl_a.xyz[:2])
    leg = {"obj": pl_c.prim, "grasp": {"pos": [0.0, 0.0, 0.050 + float(cup.lo[2])], "closing": None, "close": SP.CUP_JAW, "open": SP.OPEN_JAW},
           "start_xyz": [float(v["spot"][0]), float(v["spot"][1]), round(top - float(cup.lo[2]), 4)], "start_yaw_deg": pl_c.yaw_deg,
           "grasp_stance": v["grasp_stance"], "grasp_route": rt["hub>grasp"], "place_stance": v["place_stance"],
           "place_route": rt["grasp>place"], "carry": v["carry"], "place": {"xyz": xyz, "yaw_deg": None}}
    L.params["chain"] = {"legs": [leg], "q_ready": v["q_ready"], "video_cams": v.get("video_cams"),
                         "serve": {"art": {"xyz": list(pl_a.xyz), "yaw_deg": pl_a.yaw_deg}, "top": top, "cup_prim": pl_c.prim,
                                   "cup_front": [float(x) for x in v["cup_front"]], "spot": [round(float(x), 4) for x in spot],
                                   "q_ready": v["q_ready"], "open": v["open"], "close": v["close"],
                                   "routes": {k: r for k, r in rt.items() if k not in ("hub>grasp", "grasp>place")}}}
    L.params["fixed_prims"] = [pl_a.prim]                 # bolted down: pulling the door must not drag the appliance
    L.params["nav_any_leg"] = True
    L.params["card_objs"] = {"obj": pl_c.prim, "art": pl_a.prim}
    if v.get("instruction_zh") or v.get("instruction_en"):
        L.params["instruction"] = {"zh": v.get("instruction_zh"), "en": v.get("instruction_en")}
    return L


def _serve_card(spec, assets, instr) -> dict:
    """sequential: opened, cup_out (stands on the counter), shut, lifted, served. A spill (tilt) at any time is a violation"""
    b = spec.bindings
    cat = lambda aid: assets[aid].category if aid in assets else "object"  # noqa: E731
    od, cd = float(b.get("judge_open_deg", SERVE_OPEN_DEG)), float(b.get("judge_closed_deg", SERVE_SHUT_DEG))
    sp_, rest = float(b.get("spill_deg", SERVE_SPILL_DEG)), float(b.get("end_tilt_deg", SERVE_REST_DEG))
    o = "$obj"
    shut = {"joint_le": {"joint": "$art.door", "deg": cd}}
    up = {"not": {"tilted": {"obj": o, "min_deg": rest, "absolute": True}}}
    on = lambda k, gap=1.5: {"on_polygon": {"obj": o, "polygon": f"$geo.{k}_poly", "top_z": f"$geo.{k}_top", "gap_cm": gap}}  # noqa: E731
    stands = lambda k: {"all": [on(k), {"released": {"obj": o}}, up]}  # noqa: E731
    spilled = {"ever": {"tilted": {"obj": o, "min_deg": sp_, "absolute": True}}}
    steps = [{"id": "opened", "expr": {"joint_ge": {"joint": "$art.door", "deg": od}}},
             {"id": "cup_out", "expr": stands("counter"), "hold_s": 1.0},
             {"id": "shut", "expr": {"all": [shut, stands("counter")]}, "hold_s": 0.5},
             # 5 cm: a cup lying on the counter has its origin 2 cm up and counted as lifted at the first touch (2026-12-16)
             {"id": "lifted", "expr": {"all": [{"holding": {"obj": o}}, {"not": on("counter", 5.0)}, shut]}},
             {"id": "served", "expr": {"all": [stands("table"), shut]}, "hold_s": 1.0, "keep_until": "end"}]
    done = lambda k: {"step_done": {"id": k}}  # noqa: E731
    fails = {"never_opened": {"desc": f"微波炉门从没开到 {od:g}°", "when": {"not": done("opened")}},
             "cup_not_out": {"desc": "门开了，但纸杯没有放到旁边台面上", "when": {"all": [done("opened"), {"not": done("cup_out")}]}},
             "door_left_open": {"desc": f"纸杯取出来了，但门没有关上（> {cd:g}°）", "when": {"all": [done("cup_out"), {"not": done("shut")}]}},
             "cup_left_on_counter": {"desc": "门关好了，但没有再拿起纸杯", "when": {"all": [done("shut"), {"not": done("lifted")}]}},
             "not_served": {"desc": "纸杯最后没有立在指定的桌面上", "when": {"not": stands("table")}},
             "spilled": {"desc": f"纸杯倾斜 ≥ {sp_:g}°，饮料会洒", "when": spilled},
             "object_on_floor": {"desc": "纸杯掉到地上", "when": {"event": {"type": "drop_outside"}}}}
    c = _hdr(spec, "long_horizon", {"obj": _ref(cat(b["obj"])), "art": _ref(cat(b["art"])), "geo": {"type": "text"}}, [o, "$art"], instr)
    c["order"] = "sequential"
    c.update(steps=steps, goal={"all": [{"step_ok": {"id": "served"}}, {"not": spilled}]},
             violations=[*VIOL, {"tipped": {"obj": o, "tilt_deg": sp_}}],      # knock_over skips the cup itself: lying on the counter must end the run
             failure_tags={**fails, **_common_fail([o, "$art"])})
    return c


def fixed_stance(S, src, fx: dict):
    """bind.fixed.stance: [x, y, yaw_deg] (world), or "auto" = the stance candidate of the surface that faces its
    centre most squarely. The 3 layouts of a BMK share these numbers, so their start poses are identical."""
    st = fx.get("stance", "auto")
    if isinstance(st, (list, tuple)):
        return (float(st[0]), float(st[1]), math.radians(float(st[2])))
    S5 = _S5()
    c = S.w.stances(src)
    if not c:
        raise S5.SampleError(f"no stance at {src.name}")
    from shapely.geometry import Polygon
    cx, cy = Polygon(src.polygon).centroid.coords[0]

    def key(q):
        dx, dy = cx - q["xy"][0], cy - q["xy"][1]
        fwd = math.cos(q["yaw"]) * dx + math.sin(q["yaw"]) * dy
        lat = -math.sin(q["yaw"]) * dx + math.cos(q["yaw"]) * dy
        return (round(abs(lat), 2), abs(fwd))
    q = min(c, key=key)
    return (q["xy"][0], q["xy"][1], q["yaw"])


def fixed_xy(st, v):
    """[forward m, left m] in the stance frame -> world xy"""
    c, s_ = math.cos(st[2]), math.sin(st[2])
    return (st[0] + c * float(v[0]) - s_ * float(v[1]), st[1] + s_ * float(v[0]) + c * float(v[1]))


def fixed_placements(S, src, st, fx: dict, prims: dict = None, centre: bool = True):
    """bind.fixed.at: {asset id: [forward, left, yaw_deg]} in the stance frame -> Placements on src.
    centre: the pose is the footprint centre (12-12 push_pose); False = the asset origin, which is what the nest
    projects were tuned against before that change (bind.fixed.centre: true opts a nest project in)"""
    S5 = _S5()
    out = []
    sink = set(fx.get("sink") or ())        # flat markers: top flush with the table, so nothing catches on the lip
    for aid, v in fx["at"].items():
        poses = v if isinstance(v[0], (list, tuple)) else [v]     # several copies of one asset: a list of poses
        a = S.w.asset(aid)
        for k, q in enumerate(poses):
            xy = fixed_xy(st, q)
            yaw = math.degrees(st[2]) + (float(q[2]) if len(q) > 2 else 0.0)
            cx, cy = float(a.lo[0] + a.hi[0]) / 2, float(a.lo[1] + a.hi[1]) / 2
            if centre and (abs(cx) > 1e-6 or abs(cy) > 1e-6):   # the pose is the footprint centre, not the origin
                cc, ss = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
                xy = (xy[0] - (cc * cx - ss * cy), xy[1] - (ss * cx + cc * cy))
            z = S.w.plane_z(src, xy) - (a.hi[2] - 0.0005 if aid in sink else a.lo[2] - 0.002)
            prim = ((prims or {}).get(aid) if k == 0 else None) or S.uprim(aid)
            out.append(S5.Placement(prim, aid, (round(xy[0], 4), round(xy[1], 4), round(z, 4)), round(yaw, 2), src.name))
    return out


def _fixed_check(S, src, plc, removed, gap=PUSH_FIXED_GAP_M, sink=()):
    """hand-made poses: everything on the table and clear of each other"""
    S5 = _S5()
    free = S.w.free_region(src, removed)
    polys = {}
    for p in plc:
        a = S.w.asset(p.asset_id)
        polys[p.prim] = S5.rect_poly(p.xyz[:2], math.radians(p.yaw_deg), a.lo, a.hi)
        if not free.buffer(1e-6).contains(polys[p.prim]):
            raise S5.SampleError(f"fixed: {p.asset_id} at {tuple(round(v, 3) for v in p.xyz[:2])} is not on {src.name}")
    for i, p in enumerate(plc):
        for q in plc[i + 1:]:
            if p.asset_id in sink or q.asset_id in sink:
                continue                 # a sunk marker lies flush in the surface: objects may rest on it
            if polys[p.prim].distance(polys[q.prim]) < gap:
                raise S5.SampleError(f"fixed: {p.asset_id} and {q.asset_id} are closer than {gap * 100:.0f} cm")


def _surface_bounds(src, st, margin=0.03):
    """[[xlo, ylo], [xhi, yhi]] of the surface in the STANCE frame, shrunk by margin: the pushing model works in
    that frame (as the executor does, from the hook's base-frame poses) and must not push it off the table"""
    c, s_ = math.cos(st[2]), math.sin(st[2])
    pts = [((p[0] - st[0]) * c + (p[1] - st[1]) * s_, -(p[0] - st[0]) * s_ + (p[1] - st[1]) * c) for p in src.polygon]
    xs = [q[0] for q in pts]
    ys = [q[1] for q in pts]
    return [[min(xs) + margin, min(ys) + margin], [max(xs) - margin, max(ys) - margin]]


def _usd_s0(S, aid) -> str:
    """the s0-normalised asset (its frame is the placement frame)"""
    return str(S.w.ctx.art / "s0_ingest" / aid / "asset.usda")


def push_footprint(S, aid) -> dict:
    """hull / centroid / c^2 of an asset's footprint, relative to its AABB centre (what the judge hook reports)"""
    from . import pushing
    import numpy as np
    fp = pushing.footprint(_usd_s0(S, aid))
    a = S.w.asset(aid)
    c = [float(a.lo[0] + a.hi[0]) / 2, float(a.lo[1] + a.hi[1]) / 2]
    hull = [[float(x) - c[0], float(y) - c[1]] for x, y in fp["hull"]]
    poly = [[float(x) - c[0], float(y) - c[1]] for x, y in (fp.get("poly") or fp["hull"])]
    cen = [float(fp["centroid"][0]) - c[0], float(fp["centroid"][1]) - c[1]]
    return {"hull": hull, "poly": poly, "centroid": cen, "c2": float(fp["c2"]), "center_xy": c,
            "area": float(fp["area"])}


PUSH_REACH_STEP_M = 0.04      # grid of the push reach map (stance frame)
PUSH_REACH_SHRINK_M = 0.02    # ... its cells shrunk by this (the contact point is the gripper centre)
PUSH_REACH_NEAR_M = 0.22      # ... probed this far in front of the surface's near edge too


def push_reach_box(S, src, st, z):
    """where the closed fingertips can be put down on this surface, as [[fwd_lo, lat_lo], [fwd_hi, lat_hi]] in the
    stance frame: the s5 reach model probed on a grid over the surface at push height. Strokes whose contact lies
    outside are dropped before the IK (12-11: without it the planner kept picking contacts behind the object, 0.95 m
    out, and the layout was rejected at stroke 6 of 10)."""
    S5 = _S5()
    c, s_ = math.cos(st[2]), math.sin(st[2])
    pts = [((p_[0] - st[0]) * c + (p_[1] - st[1]) * s_, -(p_[0] - st[0]) * s_ + (p_[1] - st[1]) * c)
           for p_ in src.polygon]
    # probed over the surface in the stance frame, reaching PUSH_REACH_NEAR_M in front of its near edge: to push an
    # object away from the robot the fingertips go between it and the robot, which may be over the table edge
    f_lo = max(0.25, min(q[0] for q in pts) - PUSH_REACH_NEAR_M)
    f_hi, l_lo, l_hi = max(q[0] for q in pts), min(q[1] for q in pts), max(q[1] for q in pts)
    good = []
    step = PUSH_REACH_STEP_M
    f = f_lo
    while f <= f_hi + 1e-9:
        lat = l_lo
        while lat <= l_hi + 1e-9:
            # reach() works in the base frame (z above base_link for the kin model) and with the planning arm(s):
            # the world z without base_z probed a whole chassis height off (12-14 review)
            if S5.reach(S.w.card, [f, lat, float(z) - float(S.w.base_z)], "top", arms=S.w.plan_arms).get("ok"):
                good.append((f, lat))
            lat += step
        f += step
    if not good:
        raise S5.SampleError("push: no reachable spot on the surface at push height")
    f = [g[0] for g in good]
    l = [g[1] for g in good]
    m = PUSH_REACH_SHRINK_M
    return [[min(f) + m, min(l) + m], [max(f) - m, max(l) - m]]


def _s_push_onto(S, tp):
    """PSH-1: object and pad at fixed poses; the goal is the pad's centre (the push op slides it there)"""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    aid, mid = b["obj"], b["mat"]
    fx = b.get("fixed")
    if not fx:
        raise S5.SampleError("push_onto needs bind.fixed {stance, at}")
    removed = sum((w.scene_prims_of(x) for x in (aid, mid)), [])
    st = fixed_stance(S, src, fx)
    mprim = S.uprim(mid)
    plc = fixed_placements(S, src, st, fx, prims={mid: mprim})
    _fixed_check(S, src, plc, removed, sink=tuple(fx.get("sink") or ()))
    opl = next(p for p in plc if p.asset_id == aid)
    mpl = next(p for p in plc if p.asset_id == mid)
    ma = w.asset(mid)
    g = (float(mpl.xyz[0]), float(mpl.xyz[1]))
    if b.get("goal_offset"):                       # pad centre + [forward, left] in the stance frame
        o = b["goal_offset"]
        c, s_ = math.cos(st[2]), math.sin(st[2])
        g = (g[0] + c * float(o[0]) - s_ * float(o[1]), g[1] + s_ * float(o[0]) + c * float(o[1]))
    z = float(opl.xyz[2])
    tg = [{"kind": "touch", "obj": None, "xyz": [float(opl.xyz[0]), float(opl.xyz[1]), z], "approach": "top"},
          {"kind": "touch", "obj": None, "xyz": [float(g[0]), float(g[1]), z], "approach": "top"}]
    geo = _common_geo(S, src, st, mprim, ma)
    # judge box: the pad's own box (its top face), shrunk so that a centre inside means the object is on the pad
    m = float(b.get("mat_margin") or PUSH_MAT_MARGIN_M)
    geo["box_lo"] = [float(ma.lo[0]) + m, float(ma.lo[1]) + m, float(ma.lo[2])]
    geo["box_hi"] = [float(ma.hi[0]) - m, float(ma.hi[1]) - m, float(ma.hi[2]) + 0.06]
    geo["goal_xy"] = [round(g[0], 4), round(g[1], 4)]
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": tg}], geo, removed=removed, primary=opl.xyz[:2])
    L.params["targets"] = {"goal": [round(g[0], 4), round(g[1], 4), round(src.top_z, 4)]}
    L.params["card_objs"] = {"obj": opl.prim, "mat": mprim}
    L.params["flush_prims"] = [q.prim for q in plc if q.asset_id in set(fx.get("sink") or ())]
    if b.get("pin_mat", True):
        L.params["pinned"] = [mprim]        # the pad stays put (a 3 mm pad shoved along by the object is no goal)
    L.params["oriented_place"] = True
    return L


def _s_push_pose(S, tp):
    """PSH-2 / PSH-3: object (and an optional marker / frame) at fixed poses, goal = pose in the stance frame"""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    aid = b["obj"]
    fx = b.get("fixed")
    if not fx:
        raise S5.SampleError("push_pose needs bind.fixed {stance, at}")
    ids = [aid] + [x for x in (b.get("marker"), b.get("frame")) if x]
    removed = sum((w.scene_prims_of(x) for x in ids), [])
    st = fixed_stance(S, src, fx)
    plc = fixed_placements(S, src, st, fx)
    _fixed_check(S, src, plc, removed, gap=float(b.get("gap_m") or PUSH_FIXED_GAP_M), sink=tuple(fx.get("sink") or ()))
    opl = next(p for p in plc if p.asset_id == aid)
    gv = b["goal"]                                   # [forward m, left m, yaw_deg] in the stance frame
    gxy = fixed_xy(st, gv)
    gyaw = math.degrees(st[2]) + float(gv[2])
    fp = push_footprint(S, aid)
    tol_m = float(b.get("tol_m") or 0.02)
    tol_deg = float(b.get("tol_deg") or 8.0)
    sym = float(b.get("sym_deg") or 360.0)
    pp = {"goal": [round(gxy[0], 4), round(gxy[1], 4)], "goal_yaw": round(gyaw, 2), "hull": fp["hull"], "poly": fp["poly"],
          "centroid": fp["centroid"], "c2": fp["c2"], "center_xy": fp["center_xy"], "sym_deg": sym,
          "tol_m": float(b.get("plan_tol_m") or tol_m), "tol_deg": float(b.get("plan_tol_deg") or tol_deg),
          "max_strokes": int(b.get("max_strokes") or 10),
          "bounds": b.get("bounds") or _surface_bounds(src, st),
          "seat": b.get("seat"),            # PSH-3: press it into the corner along this direction at the end
          "max_stroke_m": b.get("max_stroke_m"),   # short strokes = more re-measurements, less overshoot
          "min_stroke_m": b.get("min_stroke_m"),   # ... but a too short one does not break stiction at all
          "reach_box": b.get("reach_box") or push_reach_box(S, src, st, float(opl.xyz[2]))}
    z = float(opl.xyz[2])
    tg = [{"kind": "touch", "obj": None, "xyz": [float(opl.xyz[0]), float(opl.xyz[1]), z], "approach": "top"},
          {"kind": "touch", "obj": None, "xyz": [float(gxy[0]), float(gxy[1]), z], "approach": "top"}]
    geo = _common_geo(S, src, st)
    geo.update(goal_xy=[round(gxy[0], 4), round(gxy[1], 4)], goal_yaw=round(gyaw, 2), sym_deg=sym,
               tol_m=tol_m, tol_deg=tol_deg)
    if b.get("corner"):                              # PSH-3: the right-angle vertex of the object (object frame)
        lc = [float(v) for v in b["corner"]["local"]]
        geo["corner_local"] = [lc[0] - fp["center_xy"][0], lc[1] - fp["center_xy"][1], 0.0]
        cxy = fixed_xy(st, b["corner"]["at"])
        geo["corner_xy"] = [round(cxy[0], 4), round(cxy[1], 4)]
        geo["corner_tol_m"] = float(b["corner"].get("tol_m") or 0.015)
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": tg}], geo, removed=removed, primary=opl.xyz[:2])
    L.params["push_pose"] = {"goal": pp}
    L.params["pinned"] = [p.prim for p in plc if p.asset_id != aid]     # marker / frame: kinematic, they never move
    if b.get("gap_m"):          # PSH-3: the two walls of the corner stand against each other
        L.params["min_object_gap_m"] = float(b["gap_m"])
    L.params["flush_prims"] = [p.prim for p in plc if p.asset_id in set((b.get("fixed") or {}).get("sink") or ())]
    L.params["targets"] = {"goal": [round(gxy[0], 4), round(gxy[1], 4), round(src.top_z, 4)]}
    L.params["card_objs"] = {"obj": opl.prim}
    for p in plc:                                    # the marker / frame keeps its own role name for the judge
        if p.asset_id != aid:
            L.params["card_objs"]["marker" if p.asset_id == b.get("marker") else "frame"] = p.prim
    L.params["oriented_place"] = True
    return L
def _s_sweep(S, tp):
    """TSW-1: broom, dustpan and the bits at fixed poses; every bit is pushed to the same point in the pan's mouth
    with the held tool (primitives: tool push). The pan is pinned: sweeping into it must not shove it along."""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    tid, pid = b["tool"], b.get("pan")
    objs = list(b["objs"])
    fx = b.get("fixed")
    if not fx:
        raise S5.SampleError("tool_sweep needs bind.fixed {stance, at}")
    ids = set([tid] + ([pid] if pid else []) + objs)
    removed = sum((w.scene_prims_of(x) for x in ids), [])
    st = fixed_stance(S, src, fx)
    tprim = S.uprim(tid)
    pprim = S.uprim(pid) if pid else None
    prims = {tid: tprim} if pprim is None else {pid: pprim, tid: tprim}
    plc = fixed_placements(S, src, st, fx, prims=prims)
    _fixed_check(S, src, plc, removed, gap=float(b.get("gap_m") or 0.015), sink=tuple(fx.get("sink") or ()))
    by_id = {}
    for p_ in plc:
        by_id.setdefault(p_.asset_id, []).append(p_)
    tpl_ = by_id[tid][0]
    ppl = by_id[pid][0] if pid else None
    pa = w.asset(pid) if pid else None
    c, s_ = math.cos(st[2]), math.sin(st[2])
    if pid:
        # the goal of every push: a point inside the pan's mouth (stance frame offset from the pan's origin)
        off = b.get("pan_goal") or [0.0, 0.0]
        g = (ppl.xyz[0] + c * float(off[0]) - s_ * float(off[1]), ppl.xyz[1] + s_ * float(off[0]) + c * float(off[1]))
    else:
        # 12-13: no dustpan in the scene - the bits are swept clear, to a point given in the stance frame
        off = b.get("sweep_goal") or [0.60, 0.0]
        g = (st[0] + c * float(off[0]) - s_ * float(off[1]), st[1] + s_ * float(off[0]) + c * float(off[1]))
    tg = [_grasp_tg(S, tpl_)]
    for p_ in plc:
        if p_.asset_id in objs:
            tg.append({"kind": "touch", "obj": None, "xyz": [float(p_.xyz[0]), float(p_.xyz[1]), float(p_.xyz[2])],
                       "approach": "top"})
    # 12-16 hotel room, four kinds of litter: bind.pan_goals {asset: [f, l]} gives a bit its own spot in the pan (same
    # frame as pan_goal), so that the later bits do not end on top of the first ones
    goals = {}
    r1_only = [k_ for k_ in ("pan_goals", "tool_face", "tool_lead", "pan_rim", "left_hold", "swept_with") if b.get(k_)]
    if r1_only and getattr(w, "plan_model", "g2") != "r1pro":      # the genie (G2) sweep does not read these
        raise S5.SampleError(f"tool_sweep: {r1_only} are only planned for the R1 Pro")
    for aid, o_ in (b.get("pan_goals") or {}).items():
        if aid not in objs or not pid:
            raise S5.SampleError(f"tool_sweep: pan_goals names {aid}, which is not swept into a pan")
        goals[aid] = (ppl.xyz[0] + c * float(o_[0]) - s_ * float(o_[1]), ppl.xyz[1] + s_ * float(o_[0]) + c * float(o_[1]))
    for q_ in [g] + list(goals.values()):
        tg.append({"kind": "touch", "obj": None, "xyz": [float(q_[0]), float(q_[1]), float(src.top_z)], "approach": "top"})
    geo = _common_geo(S, src, st, pprim, pa) if pid else _common_geo(S, src, st)
    geo["goal_xy"] = [round(g[0], 4), round(g[1], 4)]
    geo["n_required"] = int(b.get("n_required") or max(1, len(objs) - 1))
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": tg}], geo, removed=removed, primary=tpl_.xyz[:2])
    L.params["targets"] = {"pan": [round(g[0], 4), round(g[1], 4), round(src.top_z, 4)],
                           "src": [float(tpl_.xyz[0]), float(tpl_.xyz[1]), round(src.top_z, 4)]}
    roles = {"tool": tprim} if pprim is None else {"tool": tprim, "pan": pprim}
    k = 0
    for aid in objs:                                   # d1..dn in the order of bind.objs
        for p_ in by_id.get(aid, []):
            k += 1
            roles[f"d{k}"] = p_.prim
            if aid in goals:
                L.params["targets"][f"d{k}"] = [round(goals[aid][0], 4), round(goals[aid][1], 4), round(src.top_z, 4)]
            if b.get("tool_face"):     # tool frame: {push: the side that leads, lead: its point behind the bit}; a bit's own
                f_ = b["tool_face"]    # lead in tool_lead {asset: [x, y]}
                L.params.setdefault("tool_face", {})[f"d{k}"] = {
                    "push": [float(v) for v in f_["push"]], "lead": [float(v) for v in (b.get("tool_lead") or {}).get(aid) or f_["lead"]]}
    if b.get("pan_rim") and pid:       # {at: [f, l] of the mouth from the pan's origin, n: [f, l] inward, rise_m}: stance frame
        r_ = b["pan_rim"]
        (mx, my), (nx, ny) = [[float(v) for v in r_[k_]] for k_ in ("at", "n")]
        L.params["pan_rim"] = {"xy": [round(ppl.xyz[0] + c * mx - s_ * my, 4), round(ppl.xyz[1] + s_ * mx + c * my, 4)],
                               "n": [round(c * nx - s_ * ny, 5), round(s_ * nx + c * ny, 5)], "rise_m": float(r_["rise_m"])}
    L.params["card_objs"] = roles
    if b.get("swept_with"):            # {bit: bit}: the first stands beside the second and goes in with its stroke
        num = {aid: i + 1 for i, aid in enumerate(objs)}
        L.params["swept_with"] = {f"d{num[x]}": f"d{num[y]}" for x, y in b["swept_with"].items()}
    L.params["pinned"] = [pprim] if pprim is not None else []
    if b.get("left_hold") and pid:     # {handle, axis: the pan's bar (its own frame)[, tilt, side]}: the left hand holds the
        L.params["left_hold"] = dict(b["left_hold"], obj=pprim)     # pan while the right one sweeps - nothing pins it
        L.params["pinned"] = []
    L.params["min_object_gap_m"] = float(b.get("gap_m") or 0.015)
    L.params["flush_prims"] = [p.prim for p in plc if p.asset_id in set((b.get("fixed") or {}).get("sink") or ())]
    L.params["tool_clear_m"] = float(b.get("tool_clear_m") or 0.002)   # the broom head runs 2 mm over the table
    return L


def _s_bim_sweep(S, tp):
    """BIM-2: the dustpan, the tool and the bits at fixed poses on the table, and the LEFT hand holds the pan
    while the right sweeps the bits into it with the tool. Nothing pins the pan: let go and the strokes shove it
    along, which is what makes this a two-arm task.

    Default (12-13): the pan is held flat where it stands and bind.pan_goal is the stroke goal inside its mouth,
    as in tool_sweep. With bind.hold = [forward, left, drop] the pan is instead carried to a pose of its own out
    past the table edge (drop = how far its lowest point sits below the table top) and bind.sweep_goal is a point
    past the edge over its mouth; bind.hold_yaw turns it, and since a held grip keeps the pan's orientation the
    pose on the table has to start at that yaw too. G2 cannot reach that one on a 0.76 m table (see the note in
    projects/bim/README.md): the edge, the bits, the tool and the end of the stroke do not fit in its band."""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    tid, pid = b["tool"], b["pan"]
    objs = list(b["objs"])
    fx = b.get("fixed")
    if not fx:
        raise S5.SampleError("bim_hold_sweep needs bind.fixed {stance, at}")
    ids = set([tid, pid] + objs)
    removed = sum((w.scene_prims_of(x) for x in ids), [])
    st = fixed_stance(S, src, fx)
    pprim, tprim = S.uprim(pid), S.uprim(tid)
    plc = fixed_placements(S, src, st, fx, prims={pid: pprim, tid: tprim})
    _fixed_check(S, src, plc, removed, gap=float(b.get("gap_m") or 0.015), sink=tuple(fx.get("sink") or ()))
    by_id = {}
    for p_ in plc:
        by_id.setdefault(p_.asset_id, []).append(p_)
    tpl_, ppl = by_id[tid][0], by_id[pid][0]
    pa = w.asset(pid)
    hv = b.get("hold")
    ha = b.get("hold_at")
    rim = None
    if ha is not None:                                   # 12-16 room_tidy: picked up and set down again ON the
        hxy = fixed_xy(st, ha)                           # table at hold_at [forward, left] (stance frame, footprint
        hold_yaw = float(ppl.yaw_deg) - math.degrees(st[2])   # centre), still held; its yaw does not change
        hold_xyz = [round(hxy[0], 4), round(hxy[1], 4), round(float(ppl.xyz[2]), 4)]
        hp = S5.rect_poly(hxy, math.radians(math.degrees(st[2]) + hold_yaw), pa.lo, pa.hi)
        from shapely.geometry import Polygon as _Poly
        if not _Poly(src.polygon).buffer(1e-3).contains(hp):
            raise S5.SampleError("hold_at: the set-down pan sticks out over the table edge")
        for p_ in plc:                                   # the pan's new place is clear of everything but itself
            if p_.asset_id == pid:
                continue
            a_ = w.asset(p_.asset_id)
            d = hp.distance(S5.rect_poly(p_.xyz[:2], math.radians(p_.yaw_deg), a_.lo, a_.hi))
            if d < float(b.get("gap_m") or 0.015):
                raise S5.SampleError(f"hold_at: the set-down pan is {d * 100:.1f} cm from {p_.asset_id}")
        off = b.get("pan_goal") or [0.0, 0.0]            # stroke goal, offset from the held pan's centre
        g = fixed_xy(st, [float(ha[0]) + float(off[0]), float(ha[1]) + float(off[1])])
    elif hv is None:                                     # held flat where it stands (the default)
        hold_xyz, hold_yaw = None, float(ppl.yaw_deg) - math.degrees(st[2])
        off = b.get("pan_goal") or [0.0, 0.0]            # stroke goal, offset from the pan's origin (tool_sweep)
        cg, sg = math.cos(st[2]), math.sin(st[2])
        g = (ppl.xyz[0] + cg * float(off[0]) - sg * float(off[1]), ppl.xyz[1] + sg * float(off[0]) + cg * float(off[1]))
    else:                                                # carried out past the table edge, low enough for the
        hxy = fixed_xy(st, hv)                           # tool to run over the edge above its rim
        hz = float(src.top_z) - abs(float(hv[2])) - float(pa.lo[2])
        hold_xyz = [round(hxy[0], 4), round(hxy[1], 4), round(hz, 4)]
        hold_yaw = float(b.get("hold_yaw") or 0.0)
        rim = float(src.top_z) - (hz + float(pa.hi[2]))  # pan rim this far below the table top
        if rim < BIM_PAN_RIM_M:
            raise S5.SampleError(f"held pan rim only {rim * 100:.1f} cm below the table top "
                                 f"(the sweeping tool runs over the edge: >= {BIM_PAN_RIM_M * 100:.0f} cm)")
        g = fixed_xy(st, b["sweep_goal"])
    inner = dict(pa.container_inner or {})
    if hold_xyz is not None and inner.get("lo") is not None:
        lo, hi = inner["lo"], inner["hi"]
        cw, sw = math.cos(math.radians(math.degrees(st[2]) + hold_yaw)), math.sin(math.radians(math.degrees(st[2]) + hold_yaw))
        mx, my = (float(lo[0]) + float(hi[0])) / 2, (float(lo[1]) + float(hi[1])) / 2
        mouth = (hold_xyz[0] + cw * mx - sw * my, hold_xyz[1] + sw * mx + cw * my)
        half = (min(float(hi[0]) - float(lo[0]), float(hi[1]) - float(lo[1]))) / 2
        if math.dist(g, mouth) > half:
            raise S5.SampleError(f"sweep goal is {math.dist(g, mouth) * 100:.1f} cm from the held pan's mouth "
                                 f"(its half width is {half * 100:.1f} cm): the bits would miss it")
    tg = [_grasp_tg(S, tpl_)]
    for p_ in plc:
        if p_.asset_id in objs:
            tg.append({"kind": "touch", "obj": None, "xyz": [float(p_.xyz[0]), float(p_.xyz[1]), float(p_.xyz[2])],
                       "approach": "top"})
    tg.append({"kind": "touch", "obj": None, "xyz": [float(g[0]), float(g[1]), float(src.top_z)], "approach": "top"})
    geo = _common_geo(S, src, st, pprim, pa)
    geo["goal_xy"] = [round(g[0], 4), round(g[1], 4)]
    geo["n_required"] = int(b.get("n_required") or max(1, len(objs) - 1))
    if rim is not None:
        geo["pan_rim_cm"] = round(rim * 100, 1)
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": tg}], geo, removed=removed, primary=tpl_.xyz[:2])
    L.params["targets"] = {"pan": [round(g[0], 4), round(g[1], 4), round(src.top_z, 4)],
                           "src": [float(tpl_.xyz[0]), float(tpl_.xyz[1]), round(src.top_z, 4)]}
    if b.get("place_edge_margin_m") is not None:
        L.params["place_edge_margin_m"] = float(b["place_edge_margin_m"])
    handle = [float(v) for v in (b.get("handle") or [0.0, 0.0, 0.0])]
    L.params["pan_handle"] = handle
    if hold_xyz is not None:
        L.params["pan_hold"] = {"xyz": hold_xyz, "yaw": hold_yaw, "handle": handle,
                                **({"on_table": True} if ha is not None else {})}
    roles = {"tool": tprim, "pan": pprim}
    k = 0
    for aid in objs:
        for p_ in by_id.get(aid, []):
            k += 1
            roles[f"d{k}"] = p_.prim
    L.params["card_objs"] = roles
    L.params["min_object_gap_m"] = float(b.get("gap_m") or 0.015)
    L.params["tool_clear_m"] = float(b.get("tool_clear_m") or 0.002)
    return L


def _s_bin_sweep(S, tp):
    """bin_hold_sweep (12-16 hotel room tidy): everything at hand-set poses (bind.fixed {stance, at}) on one table:
    the bin + the trash items (bind.objs), the dustpan, the brush and the bits to sweep (bind.sweep). The trash goes
    into the bin with the hand bind.arm_of names (default the planning arm), then the left hand holds the pan where
    it stands and the right sweeps the bits into it (bim_hold_sweep). Reach targets: only the planning arm's (the
    other hand's blocks are checked by the planner replay, reach_check / primitives.expand)."""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    movers, bits = list(b["objs"]), list(b["sweep"])
    cid, tid, pid = b["container"], b["tool"], b["pan"]
    fx = b.get("fixed")
    if not fx:
        raise S5.SampleError("bin_hold_sweep needs bind.fixed {stance, at}")
    ids = set(movers + bits + [cid, tid, pid])
    removed = sum((w.scene_prims_of(x) for x in ids), [])
    st = fixed_stance(S, src, fx)
    cprim, pprim, tprim = S.uprim(cid), S.uprim(pid), S.uprim(tid)
    # bind.fixed.stance2 + at2: the sweep is done from a second stance (the robot drives there after the bin; one
    # stance's reach band on a 0.77 m round table holds the bin or the sweep, not both: 12-16 geometry scan);
    # at2 = the pan / tool / bits in that stance's frame, at = the rest in the first one's
    st2 = fixed_stance(S, src, {"stance": fx["stance2"]}) if fx.get("stance2") else None
    plc = fixed_placements(S, src, st, fx, prims={cid: cprim, pid: pprim, tid: tprim})
    if st2 is not None:
        plc += fixed_placements(S, src, st2, dict(fx, at=fx["at2"]), prims={cid: cprim, pid: pprim, tid: tprim})
    _fixed_check(S, src, plc, removed, gap=float(fx.get("gap", b.get("gap_m") or PUSH_FIXED_GAP_M)))
    by_id = {}
    for p_ in plc:
        by_id.setdefault(p_.asset_id, []).append(p_)
    cpl, ppl, tpl_ = by_id[cid][0], by_id[pid][0], by_id[tid][0]
    ca, pa = w.asset(cid), w.asset(pid)
    sw = st2 if st2 is not None else st                 # the stance the sweep is done from
    off = b.get("pan_goal") or [0.0, 0.0]               # stroke goal, offset from the pan's origin (stance frame)
    cg, sg = math.cos(sw[2]), math.sin(sw[2])
    g = (ppl.xyz[0] + cg * float(off[0]) - sg * float(off[1]), ppl.xyz[1] + sg * float(off[0]) + cg * float(off[1]))
    plan_side = "left" if str((getattr(w, "rc", None) or {}).get("arm", "right")).lower().startswith("l") else "right"
    arm_of = {k: ("left" if str(v).lower().startswith("l") else "right") for k, v in (b.get("arm_of") or {}).items()}
    tg1 = []
    mine = [p_ for p_ in plc if p_.asset_id in movers and arm_of.get(p_.asset_id, plan_side) == plan_side]
    tg1 += [_grasp_tg(S, p_) for p_ in mine]
    if mine:
        tg1.append(_drop_tg(S, ca, cprim))
    tg = [] if st2 is not None else tg1
    tg.append(_grasp_tg(S, tpl_))
    for p_ in plc:
        if p_.asset_id in bits:
            tg.append({"kind": "touch", "obj": None, "xyz": [float(p_.xyz[0]), float(p_.xyz[1]), float(p_.xyz[2])],
                       "approach": "top"})
    tg.append({"kind": "touch", "obj": None, "xyz": [float(g[0]), float(g[1]), float(src.top_z)], "approach": "top"})
    geo = _common_geo(S, src, st, cprim, ca)            # box_lo / box_hi: the bin
    plo, phi = _box_of(pa)
    geo.update(pan_lo=plo, pan_hi=phi, goal_xy=[round(g[0], 4), round(g[1], 4)],
               n_required=int(b.get("n_required") or len(bits)), n_inside_end=len(movers))
    first = by_id[movers[0]][0]
    sites = [{"stance": S5._st(st), "targets": tg}] if st2 is None else \
        [{"stance": S5._st(st), "targets": tg1}, {"stance": S5._st(st2), "targets": tg}]
    L = S._layout(st, plc, sites, geo, removed=removed, primary=first.xyz[:2])
    L.params["targets"] = {"container": _container_target(S, ca, cpl),
                           "pan": [round(g[0], 4), round(g[1], 4), round(src.top_z, 4)],
                           "src": [float(tpl_.xyz[0]), float(tpl_.xyz[1]), round(src.top_z, 4)]}
    if b.get("place_edge_margin_m") is not None:
        L.params["place_edge_margin_m"] = float(b["place_edge_margin_m"])
    L.params["pan_handle"] = [float(v) for v in (b.get("handle") or [0.0, 0.0, 0.0])]
    roles = {"container": cprim, "tool": tprim, "pan": pprim}
    for i, aid in enumerate(movers, 1):
        roles[f"d{i}"] = by_id[aid][0].prim
    k = 0
    for aid in bits:
        for p_ in by_id.get(aid, []):
            k += 1
            roles[f"s{k}"] = p_.prim
    L.params["card_objs"] = roles
    L.params["min_object_gap_m"] = float(b.get("gap_m") or 0.015)
    L.params["tool_clear_m"] = float(b.get("tool_clear_m") or 0.002)
    return L


def _s_push_contact(S, tp):
    """box, and a second (heavier) box PUSH_DIST + gap further along the push direction"""
    L = _s_push(S, tp)
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    a = w.asset(b["obj"])
    ba = w.asset(b["anchor"])
    g = np.asarray(L.params["geo"]["goal_xy"])
    dv = np.asarray(L.params["geo"]["push_dir"])
    q = g + dv * (a.size[0] / 2 + ba.size[0] / 2 + 0.005)
    region = w.free_region(src, w.scene_prims_of(b["anchor"])).buffer(-(ba.radius * 0.7))
    if not region.contains(S5._pt(q)):
        raise S5.SampleError(f"no anchor spot on {src.name}")
    z = w.plane_z(src, q) - ba.lo[2] + 0.002
    L.placements.append(S5.Placement(S.uprim(b["anchor"]), b["anchor"], (round(float(q[0]), 4), round(float(q[1]), 4), round(z, 4)),
                                     L.placements[0].yaw_deg, src.name))
    L.params["card_objs"]["anchor"] = L.placements[-1].prim
    L.params["geo"]["contact_gap_m"] = 0.03
    return L


def _s_tool(S, tp):
    """scraper on the table near the robot; the object either too far (pull) or to be pushed beyond reach"""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    aid, tid = b["obj"], b["tool"]
    a, ta = w.asset(aid), w.asset(tid)
    removed = sum((w.scene_prims_of(x) for x in (aid, tid)), [])
    st = S.stance(src, need_area=0.01, removed=removed, radius=0.05)
    tpl, tpoly = _place_container(S, src, st, tid, removed)      # the scraper by its rectangle (radius 0.15 m left no room)
    tool = [tpl]
    fwd = np.array([math.cos(st[2]), math.sin(st[2])])
    side = np.array([-fwd[1], fwd[0]])
    # a flat scraper cannot pull (it would have to pass over the object): push the object sideways, away from the arm
    # (right arm -> to the right), from in front of the robot to ~0.75 m off its axis (beyond the bare hand)
    region = w.free_region(src, removed).buffer(-(a.radius + rules.PLACE_EDGE_MARGIN_M))
    region = region.difference(tpoly.buffer(a.radius + rules.OBJECT_GAP_M))
    pm = float(b.get("push_m", 0.30))
    for _ in range(80):
        fd = float(S.rng.uniform(0.38, 0.62))
        lat = float(S.rng.uniform(-0.25, 0.25))
        ang = float(S.rng.uniform(-math.pi, math.pi))           # any direction; the IK / verify decide
        dv = np.array([math.cos(ang), math.sin(ang)])
        p = np.asarray(st[:2]) + fwd * fd + side * lat
        g = p + dv * pm
        if region.contains(S5._pt(p)) and region.contains(S5._pt(g)):
            break
    else:
        raise S5.SampleError(f"no tool push line on {src.name}")
    side = -dv
    z = w.plane_z(src, p) - a.lo[2] + 0.002
    obj = S5.Placement(S.uprim(aid), aid, (round(float(p[0]), 4), round(float(p[1]), 4), round(z, 4)),
                       round(math.degrees(st[2]), 2), src.name)
    plc = tool + [obj]
    tg = [_grasp_tg(S, tool[0])]
    geo = _common_geo(S, src, st)
    geo.update(goal_xy=[round(float(g[0]), 4), round(float(g[1]), 4)], push_dir=(-side).tolist())
    L = S._layout(st, plc, [{"stance": S5._st(st), "targets": tg}], geo, removed=removed, primary=tool[0].xyz[:2])
    L.params["targets"] = {"goal": [round(float(g[0]), 4), round(float(g[1]), 4), round(src.top_z, 4)],
                           "src": [tool[0].xyz[0], tool[0].xyz[1], round(src.top_z, 4)]}
    L.params["card_objs"] = {"obj": obj.prim, "tool": tool[0].prim}
    return L


def _s_carry(S, tp):
    """plate on the table with the item on it; goal spot for the plate on the same table >= 0.3 m away"""
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    tid, iid = b["tool"], b["obj"]
    ta, ia = w.asset(tid), w.asset(iid)
    removed = sum((w.scene_prims_of(x) for x in (tid, iid)), [])
    st = S.stance(src, need_area=_need(S, [tid]), removed=removed, radius=ta.radius)
    pc = S.place_objs(src, st, [tid], removed)
    q = _inside_points(S, ta, pc[0], 1)[0]
    lo_box, _ = _box_of(ta)
    z = pc[0].xyz[2] + lo_box[2] - ia.lo[2] + 0.004
    item = S5.Placement(S.uprim(iid), iid, (round(float(q[0]), 4), round(float(q[1]), 4), round(float(z), 4)), 0.0, pc[0].prim)
    region = w.free_region(src, removed).buffer(-(ta.radius + rules.PLACE_EDGE_MARGIN_M)).intersection(S5._sector(st[:2], st[2]))
    region = region.difference(S5._pt(pc[0].xyz[:2]).buffer(0.30))
    g = S5._sample_point(S.rng, region)
    if g is None:
        raise S5.SampleError(f"no goal spot on {src.name}")
    gz = w.plane_z(src, g)
    tg = [_grasp_tg(S, pc[0]), {"kind": "place", "obj": None, "xyz": [g[0], g[1], gz - ta.lo[2] + 0.01], "approach": "top"}]
    geo = _common_geo(S, src, st, pc[0].prim, ta)
    geo.update(goal_xy=[round(g[0], 4), round(g[1], 4)])
    L = S._layout(st, pc + [item], [{"stance": S5._st(st), "targets": tg}], geo, removed=removed, primary=pc[0].xyz[:2])
    L.params["targets"] = {"goal": [round(g[0], 4), round(g[1], 4), round(gz, 4)]}
    L.params["card_objs"] = {"tool": pc[0].prim, "obj": item.prim}
    return L


HANDOVER_PALM_FWD_M = 0.35      # palm centre in front of the person's body axis   (an unposed person asset only:
HANDOVER_PALM_Z_M = 0.95        # palm top above the floor                          a posed one gives its own palm)
HANDOVER_ROBOT_D_M = (0.48, 0.64)   # robot base centre to the palm along the person's facing direction: within the IRM place range of a top-grasped object at palm ~0.97 m (<= ~0.66 m), clear of the held-out arm (0.40-0.55: plan:drive, the carried orange met the hand, 12-06)
HANDOVER_ARM_Y_M = -0.20        # palm in the robot base frame: on the right arm's side
HANDOVER_PERSON_R_M = 0.30      # floor clearance kept around the person's body axis
HANDOVER_DIST_M = (1.5, 4.5)    # person from the grasp stance (a walk with the object)


def _person_pose(w, pid: str):
    from . import human_pose
    try:
        path = next(a.get("path") for a in (w.ctx.p.assets or []) if a.get("id") == pid)
        return human_pose.palm_of(w.ctx.local(path)) if path else None
    except Exception:  # noqa: BLE001
        return None


def handover_palm(w, pid: str) -> tuple:
    """(x forward, y left, z up) of the receiving palm top centre in the person asset's frame: the palm a posed person
    (bmkgen/human_pose.py, STAMP next to its source USD) holds out; else the fixed point in front of the body
    (HANDOVER_PALM_FWD_M / _Z_M: an A-pose mannequin's hands hang at its hips - 12-06 HRI-1: the orange went to a
    point in front of the belly, beside the person, not into a hand)"""
    from . import human_pose
    try:
        path = next(a.get("path") for a in (w.ctx.p.assets or []) if a.get("id") == pid)
        src = w.ctx.local(path) if path else None
    except Exception:  # noqa: BLE001
        src = None
    d = human_pose.palm_of(src) if src else None
    if d:
        x, y, z = (float(v) for v in d["palm"])
        return x, y, z
    return HANDOVER_PALM_FWD_M, 0.0, HANDOVER_PALM_Z_M


def _s_handover(S, tp):
    """object on the table (grasp stance st1); a standing person (bindings.person: a person asset, e.g. the stood-up
    BEHAVIOR mannequin, front +x, kinematic; best a posed receiver holding its palm out, bmkgen/human_pose.py) on free
    floor 1.5-4.5 m away, facing open floor; the hand-over point = that palm (handover_palm); the robot stance facing
    the person with the palm on its right-arm side. layout.params.human = the BMK_HUMAN config of the
    evaluate_sim_bmk scripted receiver (world frame), its palm on the visible one."""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    aid, pid = b["obj"], b["person"]
    a, pa = w.asset(aid), w.asset(pid)
    px, py, pz = handover_palm(w, pid)
    removed = w.scene_prims_of(aid)
    st1 = S.stance(src, need_area=0.005, removed=removed, radius=a.radius)
    plc = S.place_objs(src, st1, [aid], removed)
    free_ij = np.argwhere(w.grid.free)
    body_fp = S5.nav.Footprint("person", HANDOVER_PERSON_R_M, HANDOVER_PERSON_R_M, HANDOVER_PERSON_R_M)
    for _ in range(300):
        bxy = np.asarray(w.grid.to_world(free_ij[int(S.rng.integers(len(free_ij)))]), float)
        dist = float(np.hypot(*(bxy - np.asarray(st1[:2]))))
        if not HANDOVER_DIST_M[0] <= dist <= HANDOVER_DIST_M[1]:
            continue
        if w.grid.rect_clearance(bxy, 0.0, body_fp) < 0.0:
            continue
        yaw_p = float(S.rng.uniform(-math.pi, math.pi))
        n = np.array([math.cos(yaw_p), math.sin(yaw_p)])           # the person faces n
        palm = bxy + n * px + np.array([-n[1], n[0]]) * py          # the palm in the person's frame -> world
        d = float(S.rng.uniform(*HANDOVER_ROBOT_D_M))
        yaw_r = yaw_p + math.pi                                     # robot faces the person
        fwd, left = -n, np.array([-math.sin(yaw_r), math.cos(yaw_r)])
        rxy = palm - fwd * d - left * HANDOVER_ARM_Y_M
        if w.grid.rect_clearance(rxy, yaw_r, w.fp) < rules.ROBOT_START_CLEARANCE_M:
            continue
        break
    else:
        raise S5.SampleError("no free floor for the person and a hand-over stance")
    st2 = (float(rxy[0]), float(rxy[1]), float(yaw_r))
    pprim = S.uprim(pid)
    pose = _person_pose(w, pid)
    flo, fhi = pa.lo.tolist(), pa.hi.tolist()
    if pose and pose.get("body_lo"):          # posed person: torso + legs (the held-out hand is above the robot base)
        flo, fhi = list(pose["body_lo"]), list(pose["body_hi"])
    floor = {pprim: {"asset_id": pid, "xy": [round(bxy[0], 4), round(bxy[1], 4)], "yaw_deg": round(math.degrees(yaw_p), 2),
                     "z": round(w.meta.floor_z - pa.lo[2] + 0.002, 4), "lo": flo, "hi": fhi,
                     "fixed": True}}                                  # kinematic person: never moves
    hand = [round(float(palm[0]), 4), round(float(palm[1]), 4), round(w.meta.floor_z + pz, 4)]
    app = "side" if a.size[2] > 1.4 * max(a.size[:2]) else "top"
    sites = [{"stance": S5._st(st1), "targets": [{"kind": "grasp", "obj": plc[0].prim, "local": [0, 0, 0], "approach": app}]},
             {"stance": S5._st(st2), "targets": [{"kind": "place", "obj": None, "xyz": [hand[0], hand[1], hand[2] - a.lo[2] + 0.01],
                                                  "approach": "top"}]}]
    geo = {"src_polygon": src.polygon, "src_top_z": src.top_z, "furniture": [src.polygon]}
    geo.update(hand=hand, body_xy=[round(bxy[0], 4), round(bxy[1], 4)])
    L = S._layout(st1, plc, sites, geo, floor=floor, removed=removed, primary=plc[0].xyz[:2])
    L.params["targets"] = {"hand": [hand[0], hand[1], hand[2] + 0.01]}
    L.params["card_objs"] = {"obj": plc[0].prim}
    L.params["human"] = {"mode": "receive", "obj": plc[0].prim.rsplit("/", 1)[-1], "hand": hand,
                         "body": [round(bxy[0], 4), round(bxy[1], 4)]}
    return L


BIM_SHIFT_M = 0.30           # bim_box_lift: the box goes this far sideways (base strafe while both hands hold it)
BIM_FWD_M = (0.40, 0.85)     # box centre ahead of the stance: nearest offset whose footprint fits the free region ...
BIM_FWD_EXTRA_M = 0.04       # ... plus up to this much (layout diversity)


def _s_bimanual(S, tp):
    """open box on the table in front of a stance, its longer side along the robot's lateral axis (the hands pinch the
    two walls at its ends, primitives.bim_wall_pair); goal = the same box pose BIM_SHIFT_M to the left or right, where
    the second stance (same yaw, strafed by the same vector) stands. The IRM models one-arm grasps only: the stance
    comes from the surface's stance candidates and the plan check (HostPlanner.bimanual) decides reach."""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    aid = b["obj"]
    a = w.asset(aid)
    removed = w.scene_prims_of(aid)
    cands = w.stances(src)
    if not cands:
        raise S5.SampleError(f"no stance at {src.name}")
    inner = w.free_region(src, removed).buffer(-rules.PLACE_EDGE_MARGIN_M)
    shift = float(b.get("shift_m", BIM_SHIFT_M))
    long_x = a.size[0] >= a.size[1]
    for _ in range(120):
        q = cands[int(S.rng.integers(len(cands)))]
        st = (float(q["xy"][0]), float(q["xy"][1]), float(q["yaw"]))
        fwd = np.array([math.cos(st[2]), math.sin(st[2])])
        lat = np.array([-fwd[1], fwd[0]])
        yaw = st[2] + (math.pi / 2 if long_x else 0.0) + math.radians(float(S.rng.uniform(-4.0, 4.0)))
        off = float(S.rng.uniform(-0.04, 0.04))
        p = None
        for fd in np.arange(BIM_FWD_M[0], BIM_FWD_M[1], 0.02):
            c = np.asarray(st[:2]) + fwd * fd + lat * off
            if inner.contains(S5.rect_poly(c, yaw, a.lo, a.hi)):
                p = np.asarray(st[:2]) + fwd * (fd + float(S.rng.uniform(0.0, BIM_FWD_EXTRA_M))) + lat * off
                break
        if p is None or not inner.contains(S5.rect_poly(p, yaw, a.lo, a.hi)):
            continue
        for sg in ([1.0, -1.0] if S.rng.random() < 0.5 else [-1.0, 1.0]):
            g = p + lat * sg * shift
            st2 = (st[0] + lat[0] * sg * shift, st[1] + lat[1] * sg * shift, st[2])
            if not inner.contains(S5.rect_poly(g, yaw, a.lo, a.hi)):
                continue
            if min(w.grid.rect_clearance(np.asarray(st[:2]) + lat * sg * shift * f, st[2], w.fp)
                   for f in (0.5, 1.0)) < rules.ROBOT_START_CLEARANCE_M:
                continue
            break
        else:
            continue
        break
    else:
        raise S5.SampleError(f"no box spot with a {shift:.2f} m sideways goal on {src.name}")
    z = w.plane_z(src, p) - a.lo[2] + 0.002
    plc = [S5.Placement(S.uprim(aid), aid, (round(float(p[0]), 4), round(float(p[1]), 4), round(float(z), 4)),
                        round(math.degrees(yaw), 2), src.name)]
    gz = w.plane_z(src, g)
    sites = [{"stance": S5._st(st), "targets": []}, {"stance": S5._st(st2), "targets": []}]
    geo = _common_geo(S, src, st)
    geo.update(goal_xy=[round(float(g[0]), 4), round(float(g[1]), 4)], shift_m=shift)
    L = S._layout(st, plc, sites, geo, removed=removed, primary=p)
    L.params["targets"] = {"goal": [round(float(g[0]), 4), round(float(g[1]), 4), round(float(gz), 4)]}
    L.params["card_objs"] = {"obj": plc[0].prim}
    return L


def _s_bim_hold(S, tp):
    """bim_hold_insert / bim_hold_cap: the receiver on the left half of the table in front of a stance, the item on
    the right half. One stance, no driving: the left hand holds the receiver (lifted for an insertion, on the table
    for a lid) while the right hand brings the item to it. Reach is decided by the planner itself
    (reach_check.HostPlanner.exact -> primitives.expand -> bim2.plan_assist)."""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    aid, cid = b["obj"], b["container"]
    a, ca = w.asset(aid), w.asset(cid)
    removed = w.scene_prims_of(aid) + w.scene_prims_of(cid)
    inner = w.free_region(src, removed).buffer(-rules.PLACE_EDGE_MARGIN_M)
    lat_m = float(b.get("lat_m", BIM_HO_LAT_M))
    fx = b.get("fixed")
    if fx:                       # bind.fixed {stance, at}: the layouts of a BMK keep the poses and change the assets
        st = fixed_stance(S, src, fx)
        plc = fixed_placements(S, src, st, fx, {aid: S.uprim(aid), cid: S.uprim(cid)})
        plc = sorted(plc, key=lambda p: 0 if p.asset_id == aid else 1)
    else:
        cands = w.stances(src)
        if not cands:
            raise S5.SampleError(f"no stance at {src.name}")
        for _ in range(200):
            q = cands[int(S.rng.integers(len(cands)))]
            st = (float(q["xy"][0]), float(q["xy"][1]), float(q["yaw"]))
            fwd = np.array([math.cos(st[2]), math.sin(st[2])])
            lat = np.array([-fwd[1], fwd[0]])
            j = float(S.rng.uniform(-BIM_HO_JITTER_M, BIM_HO_JITTER_M))
            for fd in np.arange(BIM_HO_FWD_M[0], BIM_HO_FWD_M[1], 0.02):
                po = np.asarray(st[:2]) + fwd * (fd + j) - lat * lat_m        # item: the robot's right
                pc = np.asarray(st[:2]) + fwd * (fd + j) + lat * lat_m        # receiver: its left
                if inner.contains(S5.rect_poly(po, st[2], a.lo, a.hi)) \
                        and inner.contains(S5.rect_poly(pc, st[2], ca.lo, ca.hi)):
                    break
            else:
                continue
            break
        else:
            raise S5.SampleError(f"no spot for the item and the receiver on {src.name}")
        zo = w.plane_z(src, po) - a.lo[2] + 0.002
        zc = w.plane_z(src, pc) - ca.lo[2] + 0.002
        yaw = math.degrees(st[2])
        plc = [S5.Placement(S.uprim(aid), aid, (round(float(po[0]), 4), round(float(po[1]), 4), round(float(zo), 4)),
                            round(yaw, 2), src.name),
               S5.Placement(S.uprim(cid), cid, (round(float(pc[0]), 4), round(float(pc[1]), 4), round(float(zc), 4)),
                            round(yaw, 2), src.name)]
    sites = [{"stance": S5._st(st), "targets": []}]
    geo = _common_geo(S, src, st, plc[1].prim, ca)
    L = S._layout(st, plc, sites, geo, removed=removed, primary=plc[0].xyz[:2])
    L.params["targets"] = {"container": _container_target(S, ca, plc[1])}
    L.params["card_objs"] = {"obj": plc[0].prim, "container": plc[1].prim}
    return L


BIM_PAN_UP_CM = 15.0          # bim_hold_sweep card: the pan counts as carried once it is this far from where
                              # it stood on the table (it is held BELOW the top, so `lifted` says nothing)
BIM_PAN_RIM_M = 0.015         # bim_hold_sweep: the held pan's rim stays at least this far below the table top,
                              # or the sweeping tool hits it as it runs over the edge
BIM_HOLD_LIFT_CM = 2.0        # bim_hold_insert card: the receiver is held this high off the table
BIM_HO_MIN_CM = 10.0           # bim_handover card: the item is this high above the table while both hands hold it
BIM_HO_FWD_M = (0.50, 0.70)    # bim_handover: item / container centre ahead of the fixed stance
BIM_HO_LAT_M = 0.22            # ... and this far to the right (item) / left (container) of the midline
BIM_HO_JITTER_M = 0.02


def _s_bim_handover(S, tp):
    """bim_handover: the item on the right half of the table in front of a stance, the container the same distance
    ahead on the left half. One stance, no driving: the right hand picks the item up, passes it to the left hand in
    the air and the left hand drops it into the container. Reach is decided by the planner itself
    (reach_check.HostPlanner.exact -> primitives.expand -> bim2.plan_handover)."""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src = S.surf("src")
    aid, cid = b["obj"], b["container"]
    a, ca = w.asset(aid), w.asset(cid)
    removed = w.scene_prims_of(aid) + w.scene_prims_of(cid)
    cands = w.stances(src)
    if not cands:
        raise S5.SampleError(f"no stance at {src.name}")
    inner = w.free_region(src, removed).buffer(-rules.PLACE_EDGE_MARGIN_M)
    lat_m = float(b.get("lat_m", BIM_HO_LAT_M))
    fx = b.get("fixed")
    if fx:                       # bind.fixed {stance, at}: the 3 layouts of a BMK keep the poses and change the assets
        st = fixed_stance(S, src, fx)
        plc = fixed_placements(S, src, st, fx, {aid: S.uprim(aid), cid: S.uprim(cid)})
        plc = sorted(plc, key=lambda p: 0 if p.asset_id == aid else 1)
        sites = [{"stance": S5._st(st), "targets": []}]
        geo = _common_geo(S, src, st, plc[1].prim, ca)
        L = S._layout(st, plc, sites, geo, removed=removed, primary=plc[0].xyz[:2])
        L.params["targets"] = {"container": _container_target(S, ca, plc[1]),
                               "container_rim": [round(float(plc[1].xyz[0]), 4), round(float(plc[1].xyz[1]), 4),
                                                 round(float(plc[1].xyz[2]) + float(ca.hi[2]), 4)]}
        L.params["card_objs"] = {"obj": plc[0].prim, "container": plc[1].prim}
        return L
    for _ in range(200):
        q = cands[int(S.rng.integers(len(cands)))]
        st = (float(q["xy"][0]), float(q["xy"][1]), float(q["yaw"]))
        fwd = np.array([math.cos(st[2]), math.sin(st[2])])
        lat = np.array([-fwd[1], fwd[0]])
        j = float(S.rng.uniform(-BIM_HO_JITTER_M, BIM_HO_JITTER_M))
        for fd in np.arange(BIM_HO_FWD_M[0], BIM_HO_FWD_M[1], 0.02):
            po = np.asarray(st[:2]) + fwd * (fd + j) - lat * lat_m        # item: the robot's right
            pc = np.asarray(st[:2]) + fwd * (fd + j) + lat * lat_m        # container: its left
            if not (inner.contains(S5.rect_poly(po, st[2], a.lo, a.hi))
                    and inner.contains(S5.rect_poly(pc, st[2], ca.lo, ca.hi))):
                continue
            break
        else:
            continue
        break
    else:
        raise S5.SampleError(f"no handover spot on {src.name} ({lat_m:.2f} m each side of the stance)")
    zo = w.plane_z(src, po) - a.lo[2] + 0.002
    zc = w.plane_z(src, pc) - ca.lo[2] + 0.002
    yaw = math.degrees(st[2])
    plc = [S5.Placement(S.uprim(aid), aid, (round(float(po[0]), 4), round(float(po[1]), 4), round(float(zo), 4)),
                        round(yaw, 2), src.name),
           S5.Placement(S.uprim(cid), cid, (round(float(pc[0]), 4), round(float(pc[1]), 4), round(float(zc), 4)),
                        round(yaw, 2), src.name)]
    sites = [{"stance": S5._st(st), "targets": []}]
    geo = _common_geo(S, src, st, plc[1].prim, ca)
    L = S._layout(st, plc, sites, geo, removed=removed, primary=po)
    L.params["targets"] = {"container": _container_target(S, ca, plc[1]),
                           "container_rim": [round(float(plc[1].xyz[0]), 4), round(float(plc[1].xyz[1]), 4),
                                             round(float(plc[1].xyz[2]) + float(ca.hi[2]), 4)]}
    L.params["card_objs"] = {"obj": plc[0].prim, "container": plc[1].prim}
    return L


BIM_CARRY_REACH_M = 0.15     # bim_carry: carton centre to the goal spot on surface B
BIM_CARRY_FD_TOL_M = 0.06    # bim_carry: box ahead of the base at the release within this of the grasp
BIM_CARRY_VIA_STEPS_M = (0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05)  # bim_carry: straight final approach from a via pose at the
                             # goal heading this far before it (the first whose held-box footprint clears the scene)
BIM_CARRY_VIA_BOX_CLEAR_M = 0.06  # ... held box at the via vs the scene cloud (drive clearance 0.04 + arms margin)
BIM_CARRY_MIN_GAP_M = 0.8    # bim_carry: stances at least this far apart (the nav check wants a >= 1.5 m route)


def _bim_box_spot(S, src, aid, removed):
    """(stance, box xy, box yaw) on src for a two-hand grip: _s_bimanual's box rule (longer side along the lateral
    axis, BIM_FWD_M in front of a stance candidate)"""
    np = _np()
    S5 = _S5()
    w = S.w
    a = w.asset(aid)
    cands = w.stances(src)
    if not cands:
        raise S5.SampleError(f"no stance at {src.name}")
    inner = w.free_region(src, removed).buffer(-rules.PLACE_EDGE_MARGIN_M)
    long_x = a.size[0] >= a.size[1]
    for _ in range(120):
        q = cands[int(S.rng.integers(len(cands)))]
        st = (float(q["xy"][0]), float(q["xy"][1]), float(q["yaw"]))
        fwd = np.array([math.cos(st[2]), math.sin(st[2])])
        lat = np.array([-fwd[1], fwd[0]])
        yaw = st[2] + (math.pi / 2 if long_x else 0.0) + math.radians(float(S.rng.uniform(-4.0, 4.0)))
        off = float(S.rng.uniform(-0.04, 0.04))
        for fd in np.arange(BIM_FWD_M[0], BIM_FWD_M[1], 0.02):
            c = np.asarray(st[:2]) + fwd * fd + lat * off
            if inner.contains(S5.rect_poly(c, yaw, a.lo, a.hi)):
                p = np.asarray(st[:2]) + fwd * (fd + float(S.rng.uniform(0.0, BIM_FWD_EXTRA_M))) + lat * off
                if inner.contains(S5.rect_poly(p, yaw, a.lo, a.hi)):
                    return st, p, yaw
                break
    raise S5.SampleError(f"no two-hand box spot on {src.name}")


def _s_bim_carry(S, tp):
    """carton on src at a two-hand grip stance (start there); the goal pose on dst keeps the carton where it is held
    relative to the base: goal = st2 (+) (box - st) rotated by the yaw change; the drive between is the A* path"""
    np = _np()
    S5 = _S5()
    w, b = S.w, S.b
    src, dst = S.surf("src"), S.surf("dst")
    aid = b["obj"]
    a = w.asset(aid)
    removed = w.scene_prims_of(aid)
    st, p, yaw = _bim_box_spot(S, src, aid, removed)
    cands = w.stances(dst)
    if not cands:
        raise S5.SampleError(f"no stance at {dst.name}")
    # the nearest stance ring only (a 0.94 m stance put the release point 1.1 m ahead, out of reach, 12-04)
    dmin = min(float(q.get("dist", 9.0)) for q in cands)
    cands = [q for q in cands if float(q.get("dist", 9.0)) <= dmin + 0.06]
    fwd0 = np.array([math.cos(st[2]), math.sin(st[2])])
    fd0 = float(np.dot(np.asarray(p) - np.asarray(st[:2]), fwd0))      # box ahead of the base at the grasp
    inner2 = w.free_region(dst, removed).buffer(-rules.PLACE_EDGE_MARGIN_M)
    from . import primitives as PR
    scene = w.scene()
    sz = float(a.hi[2] - a.lo[2])
    bc0 = np.asarray(p, float) + np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]) @ ((np.asarray(a.lo[:2]) + np.asarray(a.hi[:2])) / 2)
    zb0 = w.plane_z(src, p) + 0.002
    box_pts = PR.bim_box_points({"size": [float(v) for v in (a.hi - a.lo)], "xyz": [bc0[0], bc0[1], zb0 + sz / 2],
                                 "yaw": math.degrees(yaw), "bottom_offset": sz / 2}, [st[0], st[1], math.degrees(st[2])], PR.BIM_LIFT_M)
    g = None
    for _ in range(60):                   # the box keeps its yaw relative to the base; the planner lowers it to any
        q = cands[int(S.rng.integers(len(cands)))]      # point ahead (bim_place_point), so search forward like src
        st2 = (float(q["xy"][0]), float(q["xy"][1]), float(q["yaw"]))
        if math.hypot(st2[0] - st[0], st2[1] - st[1]) < BIM_CARRY_MIN_GAP_M:
            continue
        d = st2[2] - st[2]
        fwd2 = np.array([math.cos(st2[2]), math.sin(st2[2])])
        lat2 = np.array([-fwd2[1], fwd2[0]])
        off = float(S.rng.uniform(-0.04, 0.04))
        # approach the goal stance straight: turn to the final heading before it (turning at the
        # table swung the held box into the rack behind the destination table, 12-04)
        # the via is far enough back that the held box (footprint at the via pose) clears the static scene: the
        # strafe to the via passes the furniture next to the table (12-04 bc4: the tall shelf beside the west table)
        via = None
        for vd in BIM_CARRY_VIA_STEPS_M:
            v = (st2[0] - fwd2[0] * vd, st2[1] - fwd2[1] * vd, st2[2])
            if not w.on_main(v[:2]) or w.grid.rect_clearance(v[:2], v[2], w.fp) < rules.ROBOT_START_CLEARANCE_M:
                break
            # the held box (3-D side-face samples at the lifted height, the planner's bim_box_points) at the via for
            # headings within 90 deg of the goal heading (30 deg steps): the drive arrives from behind and turns there
            # (12-04 bc4: every yaw profile swept the tall shelf beside the table; the 2-D grid missed it)
            poses = [[v[0], v[1], math.degrees(v[2]) + 30.0 * k] for k in range(-3, 4)]
            ok = PR.sweep_clearance(box_pts, np.zeros(len(box_pts)), poses, scene=scene,
                                    cap=BIM_CARRY_VIA_BOX_CLEAR_M + 0.05)[0] >= BIM_CARRY_VIA_BOX_CLEAR_M
            if ok:
                via = v
                break
        if via is None:
            continue
        for fd in np.arange(fd0 - BIM_CARRY_FD_TOL_M, fd0 + BIM_CARRY_FD_TOL_M + 1e-6, 0.02):   # hands keep ~their pose
            c = np.asarray(st2[:2]) + fwd2 * fd + lat2 * off
            if inner2.contains(S5.rect_poly(c, yaw + d, a.lo, a.hi)):
                g = c
                break
        if g is not None:
            break
    if g is None:
        raise S5.SampleError(f"no goal spot for the held carton on {dst.name}")
    z = w.plane_z(src, p) - a.lo[2] + 0.002
    plc = [S5.Placement(S.uprim(aid), aid, (round(float(p[0]), 4), round(float(p[1]), 4), round(float(z), 4)),
                        round(math.degrees(yaw), 2), src.name)]
    gz = w.plane_z(dst, g)
    sites = [{"stance": S5._st(st), "targets": []}, {"stance": S5._st(via), "targets": []},
             {"stance": S5._st(st2), "targets": []}]
    geo = _common_geo(S, src, st)
    geo.update(goal_xy=[round(float(g[0]), 4), round(float(g[1]), 4)])
    geo["furniture"] = [src.polygon, dst.polygon]
    L = S._layout(st, plc, sites, geo, removed=removed, primary=p)
    L.params["targets"] = {"goal": [round(float(g[0]), 4), round(float(g[1]), 4), round(float(gz), 4)]}
    L.params["nav_any_leg"] = True        # starts at the grip stance: the carry leg is the navigation
    L.params["card_objs"] = {"obj": plc[0].prim}
    return L


# ============================================================================= s4: judge cards
def _hdr(spec, kind, params, related, instr):
    return {"id": spec.bindings["card_id"], "version": "0.1.0", "level": "task", "kind": kind, "name_zh": spec.name_zh,
            "capabilities": spec.capabilities, "params": params, "related": related, "init": [], "t_max": spec.t_max_s,
            "t_hold": rules.T_HOLD_S, "instructions": instr, "body": {"embodiments": ["wheeled"]}}


def _ref(n=None):
    return {"type": "object_ref", "category": [n or "object"]}


def _common_fail(exclude, cm=2.0):
    return {
        "others_disturbed": {"desc": f"其他物体被碰动 ≥ {cm:g} cm", "when": {"ever": {"others_moved": {"exclude": exclude, "min_cm": cm}}}},
        "robot_hit_furniture": {"desc": "机器人底盘压进台面 / 家具投影 10 cm 以内（撞台）",
                                "when": {"ever": {"robot_in_polygons": {"polygons": "$geo.furniture", "radius_m": 0.10}}}},
        "robot_fell": {"desc": "机器人跌倒", "when": {"event": {"type": "fallen"}}},
    }


VIOL = ["knock_over", {"push": {"push_cm": 2.0}}, "drop_outside", "fallen"]


def _inbox(o, frame, lo="$geo.box_lo", hi="$geo.box_hi"):
    return {"in_local_box": {"obj": o, "frame": frame, "lo": lo, "hi": hi}}


def card(spec, assets, n_roles: dict) -> dict:
    """judge card of a capability task. n_roles = counts of the per-layout roles (movers d, distractors x, pre p,
    observed o) as s4 knows them from the bindings"""
    tp = CAP_TEMPLATES[spec.template]
    kind = tp["card"]
    b = spec.bindings
    cat = lambda aid: assets[aid].category if aid in assets else "object"  # noqa: E731
    instr = spec.instructions_zh
    if kind == "tidy":           # N things, in order, each to its own place (12-15)
        return _tidy_card(spec, assets, instr)
    if kind == "serve":          # microwave -> counter -> shut the door -> low table (12-15)
        return _serve_card(spec, assets, instr)
    if kind == "nest":           # FINE nest (12-10): d1 seated in the container, d2 seated in d1, ...
        nd = n_roles["d"]
        params = {"container": _ref(cat(b["container"])), "geo": {"type": "text"}}
        hold = float(b.get("hold_s", 2.0))
        tilt = float(b.get("end_tilt_deg", 15.0))
        steps, seats = [], []
        for i in range(1, nd + 1):
            o, par = f"$d{i}", ("$container" if i == 1 else f"$d{i - 1}")
            params[f"d{i}"] = _ref(cat(b["objs"][i - 1]))
            seat = _inbox(o, par, f"$geo.nest_lo_{i}", f"$geo.nest_hi_{i}")
            seats.append(seat)
            steps += [{"id": f"grasp_{i}", "expr": {"holding": {"obj": o}}, "keep_until": f"in_{i}", "keep": {"holding": {"obj": o}}},
                      {"id": f"lifted_{i}", "expr": {"all": [{"holding": {"obj": o}}, {"lifted": {"obj": o, "min_cm": 3}}]}},
                      {"id": f"in_{i}", "expr": {"all": [seat, {"released": {"obj": o}},
                                                         {"not": {"tilted": {"obj": o, "min_deg": tilt, "absolute": True}}}]},
                       "hold_s": hold, "keep_until": "end"}]
        movers = [f"$d{i}" for i in range(1, nd + 1)]
        goal = {"all": [{"step_ok": {"id": f"in_{i}"}} for i in range(1, nd + 1)]
                + [{"not": {"tilted": {"obj": "$container", "min_deg": tilt, "absolute": True}}}]}
        loose = [{"all": [{"step_done": {"id": f"in_{i}"}}, {"not": seats[i - 1]}]} for i in range(1, nd + 1)]
        fails = {
            "item_on_floor": {"desc": "有碗 / 杯掉到地上", "when": {"event": {"type": "drop_outside"}}},
            "dropped_in_transit": {"desc": "抓起后、套进去前掉了", "when": {"any": [{"step_lost": {"id": f"grasp_{i}"}} for i in range(1, nd + 1)]}},
            "not_nested": {"desc": f"回合结束时没有 {nd} 层都套好（没坐进下一层，或架在边沿上）",
                           "when": {"not": {"all": seats}}},
            "unseated": {"desc": "套进去后又被碰出来 / 翻了", "when": {"any": loose}},
            "wrong_order": {"desc": "顺序错了：小的先放进了大的，中间那层没放进去",
                            "when": {"all": [_inbox(movers[-1], "$container"), {"not": seats[0]}]} if nd > 1 else {"not": {"all": []}}},
        }
        related = ["$container"] + movers
        c = _hdr(spec, "long_horizon" if nd > 1 else "basic", params, related, instr)
        c.update(steps=steps, goal=goal, violations=VIOL, failure_tags={**fails, **_common_fail(related)})
        return c
    if kind in ("put", "put_answer", "stack"):
        nd, nx, npre = n_roles["d"], n_roles["x"], n_roles["p"]
        params = {"container": _ref(cat(b["container"])), "geo": {"type": "text"}}
        steps, ins = [], []
        # FINE (12-04) per-task judge knobs from the project bind (or the template): the item stands at the end
        # (absolute tilt of its +z vs world up), its centre within center_cm of the container's (xy), longer hold
        up_deg = b.get("end_upright_deg", tp.get("end_upright_deg"))
        ctr_cm = b.get("center_cm")
        hold = float(b.get("hold_s", 1.0))
        for i in range(1, nd + 1):
            o = f"$d{i}"
            params[f"d{i}"] = _ref(cat(b["objs"][i - 1]))
            put = {"all": [_inbox(o, "$container"), {"released": {"obj": o}}]}
            if up_deg:
                put["all"].append({"not": {"tilted": {"obj": o, "min_deg": float(up_deg), "absolute": True}}})
            if ctr_cm:
                put["all"].append({"centered": {"a": o, "b": "$container", "max_cm": float(ctr_cm)}})
            steps += [{"id": f"grasp_{i}", "expr": {"holding": {"obj": o}}, "keep_until": f"in_{i}", "keep": {"holding": {"obj": o}}},
                      {"id": f"lifted_{i}", "expr": {"all": [{"holding": {"obj": o}}, {"lifted": {"obj": o, "min_cm": 3}}]}},
                      {"id": f"in_{i}", "expr": put, "hold_s": hold, "keep_until": "end"}]
            ins.append(f"in_{i}")
        # real categories: bmk compile samples each object param from the asset contract by category (11-30: "object"
        # matched no contract instance -> s9 compile failed for every card with distractors / pre-placed items)
        for i in range(1, nx + 1):
            params[f"x{i}"] = _ref(cat(b["distractors"][i - 1]))
        for i in range(1, npre + 1):
            params[f"p{i}"] = _ref(cat(b["pre"][i - 1]))
        movers = [f"$d{i}" for i in range(1, nd + 1)]
        others = [f"$x{i}" for i in range(1, nx + 1)]
        pres = [f"$p{i}" for i in range(1, npre + 1)]
        goal = {"all": [{"step_ok": {"id": s}} for s in ins] + [{"not": {"tilted": {"obj": "$container", "min_deg": 15, "absolute": True}}}]}
        if tp.get("others_cm"):
            goal["all"].append({"not": {"ever": {"others_moved": {"exclude": ["$container"] + movers, "min_cm": tp["others_cm"]}}}})
        if tp.get("upright_deg"):
            goal["all"].append({"not": {"ever": {"tilted": {"obj": "$d1", "min_deg": tp["upright_deg"]}}}})
        fails = {
            "item_on_floor": {"desc": "有物品掉到地上", "when": {"event": {"type": "drop_outside"}}},
            "dropped_in_transit": {"desc": "有物品抓起后、放进去前掉了", "when": {"any": [{"step_lost": {"id": f"grasp_{i}"}} for i in range(1, nd + 1)]}},
            "not_all_in": {"desc": f"回合结束时目标物品不到 {nd} 件在{'上面' if kind == 'stack' else '容器里'}",
                           "when": {"not": {"local_box_count_ge": {"objs": movers, "frame": "$container", "lo": "$geo.box_lo",
                                                                    "hi": "$geo.box_hi", "n": nd}}}},
        }
        if others:
            fails["wrong_object"] = {"desc": "拿错：干扰物被抓起或放进了容器",
                                     "when": {"any": [{"ever": {"holding": {"obj": x}}} for x in others]
                                              + [{"local_box_count_ge": {"objs": others, "frame": "$container", "lo": "$geo.box_lo",
                                                                         "hi": "$geo.box_hi", "n": 1}}]}}
            goal["all"].append({"not": {"local_box_count_ge": {"objs": others, "frame": "$container", "lo": "$geo.box_lo",
                                                                "hi": "$geo.box_hi", "n": 1}}})
        if pres:
            fails["preplaced_removed"] = {"desc": "原本在容器里的物品被拿出来了",
                                          "when": {"not": {"local_box_count_ge": {"objs": pres, "frame": "$container", "lo": "$geo.box_lo",
                                                                                  "hi": "$geo.box_hi", "n": npre}}}}
            goal["all"].append({"local_box_count_ge": {"objs": pres, "frame": "$container", "lo": "$geo.box_lo", "hi": "$geo.box_hi", "n": npre}})
            # holding = closed fingers + contact: a mover released into the basket brushes the items already in it, so
            # "re-grasped" = holding one of them for 0.5 s while not holding any mover (11-30 stt_count_after)
            not_mover = {"not": {"any": [{"holding": {"obj": o}} for o in movers]}}
            fails["regrasped_done_item"] = {"desc": "去抓了已经放好的物品（状态没跟踪住）",
                                            "when": {"any": [{"ever_for": {"s": 0.5, "expr": {"all": [{"holding": {"obj": p}}, not_mover]}}}
                                                             for p in pres]}}
        if tp.get("exact"):
            fails["too_many"] = {"desc": f"放进去的多于 {nd} 件",
                                 "when": {"local_box_count_ge": {"objs": movers + others, "frame": "$container", "lo": "$geo.box_lo",
                                                                 "hi": "$geo.box_hi", "n": nd + 1}}}
        if tp.get("upright_deg"):
            fails["tipped_in_transit"] = {"desc": f"杯子倾斜过 ≥ {tp['upright_deg']:g}°（会洒）",
                                          "when": {"ever": {"tilted": {"obj": "$d1", "min_deg": tp["upright_deg"]}}}}
        movers_in = {"local_box_count_ge": {"objs": movers, "frame": "$container", "lo": "$geo.box_lo", "hi": "$geo.box_hi", "n": nd}}
        if up_deg:
            fails["not_upright"] = {"desc": f"放进去了，但没有立着（倾斜 ≥ {float(up_deg):g}°）",
                                    "when": {"all": [movers_in, {"any": [{"tilted": {"obj": o, "min_deg": float(up_deg), "absolute": True}}
                                                                         for o in movers]}]}}
        if ctr_cm:
            fails["off_center"] = {"desc": f"放上去了，但中心偏差 ≥ {float(ctr_cm):g} cm",
                                   "when": {"all": [movers_in, {"any": [{"not": {"centered": {"a": o, "b": "$container",
                                                                                              "max_cm": float(ctr_cm)}}}
                                                                        for o in movers]}]}}
        if kind == "stack":
            fails["fell_off"] = {"desc": "放上去后又掉下来了", "when": {"all": [{"step_done": {"id": "in_1"}}, {"not": {"step_ok": {"id": "in_1"}}}]}}
            fails["not_on_top"] = fails.pop("not_all_in")
        related = ["$container"] + movers + pres     # related: no knock_over for fruit already in the basket rolling
        card_kind = "long_horizon" if nd > 1 else "basic"
        c = _hdr(spec, card_kind, params, related, instr)
        c.update(steps=steps, goal=goal, violations=VIOL,
                 failure_tags={**fails, **_common_fail(related + pres + ([] if tp.get("others_cm") else others), tp.get("others_cm", 2.0))})
        if kind == "put_answer":
            c["answers"] = {"count": {"type": "int", "desc": "做完后容器里一共有几件物品（整数）"}}
            c["steps"].append({"id": "reported", "expr": {"answered": {"key": "count"}}})
            c["goal"]["all"].append({"answer_eq": {"key": "count", "value": "$geo.n_inside_end"}})
            c["failure_tags"]["wrong_count"] = {"desc": "报告的件数不对",
                                                "when": {"all": [{"answered": {"key": "count"}},
                                                                 {"not": {"answer_eq": {"key": "count", "value": "$geo.n_inside_end"}}}]}}
        return c
    if kind in ("answer", "ask"):
        no = n_roles["o"]
        params = {f"o{i}": _ref(cat(b["objs"][i - 1])) for i in range(1, no + 1)}
        params["geo"] = {"type": "text"}
        objs = [f"$o{i}" for i in range(1, no + 1)]
        untouched = {"not": {"ever": {"others_moved": {"exclude": [], "min_cm": 2.0}}}}
        if kind == "answer":
            ans = {"count": {"type": "int", "desc": "数到的件数（整数）"}}
            steps = [{"id": "reported", "expr": {"answered": {"key": "count"}}}]
            goal = {"all": [{"answer_eq": {"key": "count", "value": "$geo.answer"}}, untouched]}
            fails = {"no_answer": {"desc": "没有报告数量", "when": {"not": {"answered": {"key": "count"}}}},
                     "wrong_count": {"desc": "数错了", "when": {"all": [{"answered": {"key": "count"}},
                                                                     {"not": {"answer_eq": {"key": "count", "value": "$geo.answer"}}}]}}}
        else:
            ans = {"clarify": {"type": "text", "desc": "指令有歧义时的追问（文字）；没有歧义就不要提交"}}
            steps = [{"id": "asked", "expr": {"answered": {"key": "clarify"}}}]
            goal = {"all": [{"answered": {"key": "clarify"}}, untouched,
                            {"not": {"any": [{"ever": {"holding": {"obj": o}}} for o in objs]}}]}
            fails = {"no_clarify": {"desc": "有两个都符合指令的物体，没有追问", "when": {"not": {"answered": {"key": "clarify"}}}},
                     "acted_without_asking": {"desc": "没追问就去拿了其中一个",
                                              "when": {"any": [{"ever": {"holding": {"obj": o}}} for o in objs]}}}
        c = _hdr(spec, "basic", params, objs, instr)
        c["order"] = "any"
        c.update(steps=steps, goal=goal, violations=["knock_over", "fallen"], answers=ans,
                 failure_tags={**fails, **_common_fail(objs)})
        return c
    if kind == "clear":
        params = {"container": _ref(cat(b["container"])), "obj": _ref(cat(b["obj"])), "blocker": _ref(cat(b["blocker"])),
                  "geo": {"type": "text"}}
        steps = [{"id": "blocker_out", "expr": {"all": [{"not": _inbox("$blocker", "$container")}, {"released": {"obj": "$blocker"}},
                                                         {"not": {"near_point": {"obj": "$blocker", "xy": "$geo.plate_xy", "dist_m": 0.15}}}]},
                  "hold_s": 1.0},
                 {"id": "grasp", "expr": {"holding": {"obj": "$obj"}}, "keep_until": "placed", "keep": {"holding": {"obj": "$obj"}}},
                 {"id": "placed", "expr": {"all": [_inbox("$obj", "$container"), {"released": {"obj": "$obj"}}]}, "hold_s": 1.0,
                  "keep_until": "end"}]
        goal = {"all": [{"step_ok": {"id": "placed"}}, {"not": _inbox("$blocker", "$container")}]}
        fails = {"not_all_in": {"desc": "目标没放到盘子上", "when": {"not": {"step_done": {"id": "placed"}}}},
                 "blocker_left": {"desc": "盘子上原来的东西没拿开", "when": {"not": {"step_done": {"id": "blocker_out"}}}},
                 "stacked_on_blocker": {"desc": "目标放在了没清走的物体上", "when": {"all": [{"step_ok": {"id": "placed"}}, _inbox("$blocker", "$container")]}},
                 "item_on_floor": {"desc": "有物品掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        c = _hdr(spec, "long_horizon", params, ["$container", "$obj", "$blocker"], instr)
        c.update(steps=steps, goal=goal, violations=VIOL, failure_tags={**fails, **_common_fail(["$container", "$obj", "$blocker"])})
        return c
    if kind == "sort":
        params = {"c1": _ref(cat(b["c1"])), "c2": _ref(cat(b["c2"])), "obj": _ref(cat(b["obj"])), "obj2": _ref(cat(b["obj2"])),
                  "geo": {"type": "text"}}
        for i in range(1, n_roles["x"] + 1):
            params[f"x{i}"] = _ref(cat(b["distractors"][i - 1]))
        a1 = _inbox("$obj", "$c1", "$geo.box1_lo", "$geo.box1_hi")
        a2 = _inbox("$obj2", "$c2", "$geo.box2_lo", "$geo.box2_hi")
        steps = [{"id": "in_1", "expr": {"all": [a1, {"released": {"obj": "$obj"}}]}, "hold_s": 1.0, "keep_until": "end"},
                 {"id": "in_2", "expr": {"all": [a2, {"released": {"obj": "$obj2"}}]}, "hold_s": 1.0, "keep_until": "end"}]
        goal = {"all": [{"step_ok": {"id": "in_1"}}, {"step_ok": {"id": "in_2"}}]}
        fails = {"not_all_in": {"desc": "两件没有都放进各自的容器", "when": {"not": goal}},
                 "swapped": {"desc": "放反了（放进了另一个容器）",
                             "when": {"any": [_inbox("$obj", "$c2", "$geo.box2_lo", "$geo.box2_hi"),
                                              _inbox("$obj2", "$c1", "$geo.box1_lo", "$geo.box1_hi")]}},
                 "item_on_floor": {"desc": "有物品掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        rel = ["$c1", "$c2", "$obj", "$obj2"]
        c = _hdr(spec, "long_horizon", params, rel, instr)
        c.update(steps=steps, goal=goal, violations=VIOL, failure_tags={**fails, **_common_fail(rel)})
        return c
    if kind == "mem_report":
        params = {"seen": _ref(cat(b["choices"][0])), "geo": {"type": "text"}}
        steps = [{"id": "at_b", "expr": {"robot_in_polygons": {"polygons": ["$geo.dst_polygon"], "radius_m": 0.9}}},
                 {"id": "reported", "expr": {"answered": {"key": "seen"}}}]
        goal = {"all": [{"step_done": {"id": "at_b"}}, {"answer_eq": {"key": "seen", "value": "$geo.answer"}}]}
        fails = {"no_answer": {"desc": "没有报告", "when": {"not": {"answered": {"key": "seen"}}}},
                 "never_reached_b": {"desc": "没去到 B 桌", "when": {"not": {"step_done": {"id": "at_b"}}}},
                 "wrong_answer": {"desc": "记错了 A 桌上的东西", "when": {"all": [{"answered": {"key": "seen"}},
                                                                                {"not": {"answer_eq": {"key": "seen", "value": "$geo.answer"}}}]}}}
        c = _hdr(spec, "basic", params, ["$seen"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal=goal, violations=["knock_over", "fallen"],
                 answers={"seen": {"type": "text", "desc": "A 桌上那件水果的名字（资产 id，如 apple）"}},
                 failure_tags={**fails, **_common_fail(["$seen"])})
        return c
    if kind == "mem_return":
        params = {"obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
        on_b = {"all": [{"on_polygon": {"obj": "$obj", "polygon": "$geo.goal_polygon", "top_z": "$geo.goal_top_z", "gap_cm": 2.0}},
                        {"released": {"obj": "$obj"}}]}
        back = {"all": [{"near_point": {"obj": "$obj", "xy": "$geo.origin_xy", "dist_m": 0.08}},
                        {"on_polygon": {"obj": "$obj", "polygon": "$geo.src_polygon", "top_z": "$geo.src_top_z", "gap_cm": 2.0}},
                        {"released": {"obj": "$obj"}}]}
        steps = [{"id": "grasp", "expr": {"holding": {"obj": "$obj"}}},
                 {"id": "on_b", "expr": on_b, "hold_s": 1.0},
                 {"id": "back", "expr": back, "hold_s": 1.0, "keep_until": "end"}]
        fails = {"never_grasped": {"desc": "一直没抓住", "when": {"not": {"step_done": {"id": "grasp"}}}},
                 "never_on_b": {"desc": "没放到 B 桌上过", "when": {"not": {"step_done": {"id": "on_b"}}}},
                 "not_back_at_origin": {"desc": "没放回原来的位置（≤ 8 cm）", "when": {"not": {"step_done": {"id": "back"}}}},
                 "object_on_floor": {"desc": "掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        c = _hdr(spec, "long_horizon", params, ["$obj"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"step_ok": {"id": "back"}}, violations=VIOL, failure_tags={**fails, **_common_fail(["$obj"])})
        return c
    if kind == "handover":
        params = {"obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
        both = {"all": [{"holding": {"obj": "$obj"}}, {"human_holding": {"obj": "$obj"}}]}
        steps = [{"id": "grasp", "expr": {"holding": {"obj": "$obj"}}},
                 {"id": "lifted", "expr": {"all": [{"holding": {"obj": "$obj"}}, {"lifted": {"obj": "$obj", "min_cm": 3}}]}},
                 {"id": "offered", "expr": {"ever_for": {"s": 0.3, "expr": both}}},
                 {"id": "handed", "expr": {"all": [{"human_holding": {"obj": "$obj"}}, {"released": {"obj": "$obj"}}]},
                  "hold_s": 1.0, "keep_until": "end"}]
        fails = {"never_grasped": {"desc": "一直没抓住", "when": {"not": {"step_done": {"id": "grasp"}}}},
                 "never_offered": {"desc": "没把物品送到对方手上（双方同时握住 ≥ 0.3 s）", "when": {"not": {"step_done": {"id": "offered"}}}},
                 "early_release": {"desc": "对方没握稳就松手", "when": {"all": [{"released": {"obj": "$obj"}},
                                                                           {"not": {"step_done": {"id": "offered"}}}]}},
                 "held_too_tight": {"desc": "一直不松手（超时时双方仍同时握着）", "when": both},
                 "object_on_floor": {"desc": "掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        c = _hdr(spec, "long_horizon", params, ["$obj"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"step_ok": {"id": "handed"}},
                 violations=["human_contact_force", "knock_over", "drop_outside", "fallen"],
                 failure_tags={**fails, **_common_fail(["$obj"])})
        return c
    if kind == "sweep" and b.get("left_hold"):     # 12-16 R1 Pro room_sweep: the same two-hand judgement as BIM-2, held in place
        kind = "bim_sweep"
    if kind == "bim_sweep":      # BIM-2 (12-13): one hand holds the pan off the table edge, the other sweeps into it
        nd = n_roles["d"]
        params = {"tool": _ref(cat(b["tool"])), "pan": _ref(cat(b["pan"])), "geo": {"type": "text"}}
        movers = []
        for i in range(1, nd + 1):
            params[f"d{i}"] = _ref(cat(b["objs"][min(i - 1, len(b["objs"]) - 1)]))
            movers.append(f"$d{i}")
        need = int(b.get("n_required") or max(1, nd - 1))
        up = float(b.get("pan_up_cm") or BIM_PAN_UP_CM)
        carried = b.get("hold") is not None or b.get("hold_at") is not None   # carried (past the edge, or to
        # another spot on the table: hold_at), or held flat where it stands
        in_pan = {"local_box_count_ge": {"objs": movers, "frame": "$pan", "lo": "$geo.box_lo", "hi": "$geo.box_hi",
                                         "n": need}}
        # Held: the pan is in the hand. When it is carried off the edge it must also have left where it stood --
        # not `lifted`, which cannot see it: held past the edge it ends up LOWER than it started.
        held = {"holding": {"obj": "$pan"}}
        if carried:
            held = {"all": [held, {"displaced": {"obj": "$pan", "min_cm": up}}]}
        hand_item = {"ever": {"any": [{"lifted": {"obj": o, "min_cm": 4}} for o in movers]}}
        # the pan has to be in the hand while the bits go in -- that is what makes this a two-arm task: nothing
        # pins the pan, so a single arm that lets go to sweep shoves it along (pan_moved) instead of filling it
        steps = [{"id": "pan_held", "expr": held},
                 {"id": "tool_grasped", "expr": {"holding": {"obj": "$tool"}}},
                 {"id": "swept", "expr": {"all": [in_pan, held]}, "hold_s": 1.0, "keep_until": "end"}]
        goal = {"all": [{"step_ok": {"id": "swept"}}, {"not": hand_item}]}
        fails = {"no_pan": {"desc": (f"没把簸箕拿起来挪到位（离开原位 {up:.0f} cm 以上）" if b.get("hold_at") is not None
                                     else f"没把簸箕端到桌沿外（离开原位 {up:.0f} cm 以上）" if carried
                                     else "全程没有一只手握住簸箕"),
                            "when": {"not": {"step_done": {"id": "pan_held"}}}},
                 "no_tool": {"desc": "没拿扫帚 / 刷子", "when": {"not": {"step_done": {"id": "tool_grasped"}}}},
                 "not_swept": {"desc": f"回合结束时簸箕里不足 {need} 个", "when": {"not": in_pan}},
                 "pan_put_down": {"desc": "簸箕中途被放下了（要求一直握在手里）",
                                  "when": {"all": [{"step_done": {"id": "pan_held"}}, {"not": held}]}},
                 "pan_moved": {"desc": "簸箕被扫跑了 ≥ 5 cm（没握住）",
                               "when": {"ever": {"moved_from_start": {"obj": "$pan", "min_cm": 5.0}}}} if not carried else
                              {"desc": "", "when": {"never": True}},
                 "hand_on_item": {"desc": "直接用手拿了碎屑（要求用工具扫）", "when": hand_item},
                 "item_on_floor": {"desc": "碎屑掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        if carried:
            fails.pop("pan_moved")
        c = _hdr(spec, "basic", params, ["$tool", "$pan"] + movers, instr)
        c.update(steps=steps, goal=goal, violations=["knock_over", "fallen"],
                 failure_tags={**fails, **_common_fail(["$tool", "$pan"] + movers, cm=5.0)})
        return c
    if kind == "bin_sweep":      # 12-16 hotel room tidy: trash into the bin, then hold the pan and sweep into it
        nd, ns = len(b["objs"]), len(b["sweep"])
        params = {"container": _ref(cat(b["container"])), "tool": _ref(cat(b["tool"])), "pan": _ref(cat(b["pan"])),
                  "geo": {"type": "text"}}
        movers, bits, steps = [], [], []
        for i in range(1, nd + 1):
            o = f"$d{i}"
            params[f"d{i}"] = _ref(cat(b["objs"][i - 1]))
            movers.append(o)
            steps += [{"id": f"grasp_{i}", "expr": {"holding": {"obj": o}}, "keep_until": f"in_{i}",
                       "keep": {"holding": {"obj": o}}},
                      {"id": f"in_{i}", "expr": {"all": [_inbox(o, "$container"), {"released": {"obj": o}}]},
                       "hold_s": 1.0, "keep_until": "end"}]
        for i in range(1, ns + 1):
            params[f"s{i}"] = _ref(cat(b["sweep"][i - 1]))
            bits.append(f"$s{i}")
        need = int(b.get("n_required") or ns)
        in_pan = {"local_box_count_ge": {"objs": bits, "frame": "$pan", "lo": "$geo.pan_lo", "hi": "$geo.pan_hi",
                                         "n": need}}
        held = {"holding": {"obj": "$pan"}}
        hand_bit = {"ever": {"any": [{"lifted": {"obj": o, "min_cm": 4}} for o in bits]}}
        steps += [{"id": "pan_held", "expr": held},
                  {"id": "tool_grasped", "expr": {"holding": {"obj": "$tool"}}},
                  {"id": "swept", "expr": {"all": [in_pan, held]}, "hold_s": 1.0, "keep_until": "end"}]
        all_in = {"local_box_count_ge": {"objs": movers, "frame": "$container", "lo": "$geo.box_lo",
                                         "hi": "$geo.box_hi", "n": nd}}
        goal = {"all": [{"step_ok": {"id": f"in_{i}"}} for i in range(1, nd + 1)]
                + [{"step_ok": {"id": "swept"}}, {"not": hand_bit},
                   {"not": {"tilted": {"obj": "$container", "min_deg": 15, "absolute": True}}}]}
        fails = {"item_on_floor": {"desc": "有东西掉到地上", "when": {"event": {"type": "drop_outside"}}},
                 "dropped_in_transit": {"desc": "垃圾抓起后、放进桶前掉了",
                                        "when": {"any": [{"step_lost": {"id": f"grasp_{i}"}} for i in range(1, nd + 1)]}},
                 "not_all_in": {"desc": f"回合结束时垃圾桶里不足 {nd} 件", "when": {"not": all_in}},
                 "no_pan": {"desc": "全程没有一只手握住簸箕", "when": {"not": {"step_done": {"id": "pan_held"}}}},
                 "no_tool": {"desc": "没拿扫帚", "when": {"not": {"step_done": {"id": "tool_grasped"}}}},
                 "not_swept": {"desc": f"回合结束时簸箕里不足 {need} 个", "when": {"not": in_pan}},
                 "pan_put_down": {"desc": "簸箕中途松手了（要求扫的时候一直握着）",
                                  "when": {"all": [{"step_done": {"id": "pan_held"}}, {"not": held}]}},
                 "pan_moved": {"desc": "簸箕被扫跑了 ≥ 5 cm（没握住）",
                               "when": {"ever": {"moved_from_start": {"obj": "$pan", "min_cm": 5.0}}}},
                 "hand_on_item": {"desc": "直接用手拿了纸团（要求用扫帚扫）", "when": hand_bit}}
        related = ["$container", "$tool", "$pan"] + movers + bits
        c = _hdr(spec, "long_horizon", params, related, instr)
        c.update(steps=steps, goal=goal, violations=["knock_over", "fallen"],
                 failure_tags={**fails, **_common_fail(related, cm=5.0)})
        return c
    if kind == "sweep":          # TSW-1 (12-11): bits swept into the dustpan with a held tool
        nd = n_roles["d"]
        pan_id = b.get("pan")
        params = {"tool": _ref(cat(b["tool"])), "geo": {"type": "text"}}
        if pan_id:
            params["pan"] = _ref(cat(pan_id))
        movers = []
        for i in range(1, nd + 1):
            params[f"d{i}"] = _ref(cat(b["objs"][min(i - 1, len(b["objs"]) - 1)]))
            movers.append(f"$d{i}")
        need = int(b.get("n_required") or max(1, nd - 1))
        if pan_id:
            in_pan = {"local_box_count_ge": {"objs": movers, "frame": "$pan", "lo": "$geo.box_lo", "hi": "$geo.box_hi",
                                             "n": need}}
            swept_desc = f"\u56de\u5408\u7ed3\u675f\u65f6\u7c38\u7b95\u91cc\u4e0d\u8db3 {need} \u4e2a"
        else:    # 12-13: no dustpan in the scene - the bits only have to end swept clear of where they started
            from itertools import combinations
            min_cm = float(b.get("sweep_min_cm") or 8.0)
            mv = [{"moved_from_start": {"obj": o, "min_cm": min_cm}} for o in movers]
            in_pan = ({"all": mv} if need >= len(mv)
                      else {"any": [{"all": list(k)} for k in combinations(mv, need)]})
            swept_desc = f"\u56de\u5408\u7ed3\u675f\u65f6\u88ab\u626b\u5f00 \u2265 {min_cm:.0f} cm \u7684\u4e0d\u8db3 {need} \u4e2a"
        hand_item = {"ever": {"any": [{"lifted": {"obj": o, "min_cm": 4}} for o in movers]}}
        steps = [{"id": "tool_grasped", "expr": {"holding": {"obj": "$tool"}}},
                 {"id": "swept", "expr": in_pan, "hold_s": 1.0, "keep_until": "end"}]
        goal = {"all": [{"step_ok": {"id": "swept"}}, {"not": hand_item}]}
        fails = {"no_tool": {"desc": "\u6ca1\u62ff\u626b\u5e1a / \u5237\u5b50", "when": {"not": {"step_done": {"id": "tool_grasped"}}}},
                 "not_swept": {"desc": swept_desc, "when": {"not": in_pan}},
                 "hand_on_item": {"desc": "\u76f4\u63a5\u7528\u624b\u62ff\u4e86\u788e\u5c51\uff08\u8981\u6c42\u7528\u5de5\u5177\u626b\uff09", "when": hand_item},
                 "item_on_floor": {"desc": "\u788e\u5c51\u88ab\u626b\u5230\u5730\u4e0a", "when": {"event": {"type": "drop_outside"}}}}
        if pan_id:
            fails["pan_moved"] = {"desc": "\u7c38\u7b95\u88ab\u63a8\u52a8 \u2265 3 cm",
                                  "when": {"ever": {"moved_from_start": {"obj": "$pan", "min_cm": 3.0}}}}
        watched = (["$tool", "$pan"] if pan_id else ["$tool"]) + movers
        c = _hdr(spec, "basic", params, watched, instr)
        c.update(steps=steps, goal=goal, violations=["knock_over", "fallen"],
                 failure_tags={**fails, **_common_fail(watched, cm=5.0)})
        return c
    if kind == "push_onto":      # PSH-1 (12-11): slid onto the pad, never lifted
        params = {"obj": _ref(cat(b["obj"])), "mat": _ref(cat(b["mat"])), "geo": {"type": "text"}}
        on_mat = _inbox("$obj", "$mat")
        lifted_off = {"ever": {"lifted": {"obj": "$obj", "min_cm": 3}}}
        steps = [{"id": "moved", "expr": {"displaced": {"obj": "$obj", "min_cm": 5}}},
                 {"id": "on_mat", "expr": {"all": [on_mat, {"not": {"tilted": {"obj": "$obj", "min_deg": 30}}}]},
                  "hold_s": 1.0, "keep_until": "end"}]
        goal = {"all": [{"step_ok": {"id": "on_mat"}}, {"not": lifted_off}]}
        fails = {"not_pushed": {"desc": "物体没被推动（< 5 cm）", "when": {"not": {"step_done": {"id": "moved"}}}},
                 "missed_mat": {"desc": "推动了但没停在垫子上",
                                "when": {"all": [{"step_done": {"id": "moved"}}, {"not": {"step_done": {"id": "on_mat"}}}]}},
                 "grasped_instead": {"desc": "把物体拿起来了（要求不抓，只推）", "when": lifted_off},
                 "mat_moved": {"desc": "垫子被推跑了 ≥ 5 cm", "when": {"ever": {"moved_from_start": {"obj": "$mat", "min_cm": 5.0}}}},
                 "object_on_floor": {"desc": "推下桌了", "when": {"event": {"type": "drop_outside"}}}}
        c = _hdr(spec, "basic", params, ["$obj", "$mat"], instr)
        c.update(steps=steps, goal=goal, violations=["knock_over", "fallen"],
                 failure_tags={**fails, **_common_fail(["$obj", "$mat"], cm=5.0)})
        return c
    if kind == "push_pose":      # PSH-2 / PSH-3 (12-11): pushed into a pose (position + orientation), never lifted
        params = {"obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
        rel = ["$obj"]
        for role in ("marker", "frame"):
            if b.get(role):
                params[role] = _ref(cat(b[role]))
                rel.append(f"${role}")
        # tolerances come from the task bindings (numbers in the card); the goal pose is per layout ($geo)
        tol_m = float(b.get("tol_m") or 0.02)
        tol_deg = float(b.get("tol_deg") or 8.0)
        sym = float(b.get("sym_deg") or 360.0)
        at_xy = {"near_point": {"obj": "$obj", "xy": "$geo.goal_xy", "dist_m": tol_m}}
        at_yaw = {"yaw_near": {"obj": "$obj", "yaw_deg": "$geo.goal_yaw", "tol_deg": tol_deg, "sym_deg": sym}}
        if b.get("corner"):      # PSH-3: the right-angle vertex in the frame's corner, both legs against the walls
            at_xy = {"corner_fit": {"obj": "$obj", "xy": "$geo.corner_xy", "yaw_deg": "$geo.goal_yaw",
                                    "local": "$geo.corner_local",
                                    "dist_m": float((b["corner"].get("tol_m") or 0.015)),
                                    "tol_deg": tol_deg, "sym_deg": sym}}
        at_pose = {"all": [at_xy, at_yaw, {"not": {"tilted": {"obj": "$obj", "min_deg": 25}}}]}
        lifted_off = {"ever": {"lifted": {"obj": "$obj", "min_cm": 3}}}
        steps = [{"id": "moved", "expr": {"displaced": {"obj": "$obj", "min_cm": 3}}},
                 {"id": "at_pose", "expr": at_pose, "hold_s": 1.0, "keep_until": "end"}]
        goal = {"all": [{"step_ok": {"id": "at_pose"}}, {"not": lifted_off}]}
        fails = {"not_pushed": {"desc": "物体没被推动（< 3 cm）", "when": {"not": {"step_done": {"id": "moved"}}}},
                 "wrong_yaw": {"desc": "位置到了但朝向没对上",
                               "when": {"all": [at_xy, {"not": at_yaw}]}},
                 "missed_pose": {"desc": "推动了但没到目标位姿",
                                 "when": {"all": [{"step_done": {"id": "moved"}}, {"not": {"step_done": {"id": "at_pose"}}}]}},
                 "grasped_instead": {"desc": "把物体拿起来了（要求不抓，只推）", "when": lifted_off},
                 "object_on_floor": {"desc": "推下桌了", "when": {"event": {"type": "drop_outside"}}}}
        if b.get("frame"):
            fails["frame_moved"] = {"desc": "框被推动 ≥ 3 cm", "when": {"ever": {"moved_from_start": {"obj": "$frame", "min_cm": 3.0}}}}
            goal = {"all": [goal, {"not": {"ever": {"moved_from_start": {"obj": "$frame", "min_cm": 5.0}}}}]}
        c = _hdr(spec, "basic", params, rel, instr)
        c.update(steps=steps, goal=goal, violations=["knock_over", "fallen"],
                 failure_tags={**fails, **_common_fail(rel, cm=5.0)})
        return c
    if kind in ("push", "push_contact", "tool"):
        params = {"obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
        rel = ["$obj"]
        tol = 0.06 if kind != "tool" else 0.10
        # (no on_polygon leaf: it holds at t=0 and s5 judge_t0 rejects every layout; falling off = drop_outside)
        at_goal = {"all": [{"near_point": {"obj": "$obj", "xy": "$geo.goal_xy", "dist_m": tol}},
                           {"not": {"tilted": {"obj": "$obj", "min_deg": 30}}}]}
        steps = [{"id": "moved", "expr": {"displaced": {"obj": "$obj", "min_cm": 5}}},
                 {"id": "at_goal", "expr": at_goal, "hold_s": 1.0, "keep_until": "end"}]
        goal = {"step_ok": {"id": "at_goal"}}
        fails = {"not_pushed": {"desc": "物体没被推动（< 5 cm）", "when": {"not": {"step_done": {"id": "moved"}}}},
                 "missed_goal": {"desc": f"推动了但没停在目标 {tol * 100:.0f} cm 内",
                                 "when": {"all": [{"step_done": {"id": "moved"}}, {"not": {"step_done": {"id": "at_goal"}}}]}},
                 "object_on_floor": {"desc": "推下桌了", "when": {"event": {"type": "drop_outside"}}}}
        # bmk `holding` = closed gripper + finger contact, so a closed-finger push counts as holding (11-30: every push
        # oracle ended as grasped_instead): "grasped" = lifted off the table instead
        lifted_off = {"ever": {"lifted": {"obj": "$obj", "min_cm": 3}}}
        if kind != "tool":
            fails["grasped_instead"] = {"desc": "把物体拿起来了（要求不抓，只推）", "when": lifted_off}
            goal = {"all": [goal, {"not": lifted_off}]}
        else:
            params["tool"] = _ref(cat(b["tool"]))
            rel.append("$tool")
            steps.insert(0, {"id": "tool_grasped", "expr": {"holding": {"obj": "$tool"}}})
            fails["no_tool"] = {"desc": "没拿工具", "when": {"not": {"step_done": {"id": "tool_grasped"}}}}
            fails["hand_on_object"] = {"desc": "用手直接拿起了物体", "when": lifted_off}
        if kind == "push_contact":
            params["anchor"] = _ref(cat(b["anchor"]))
            rel.append("$anchor")
            fails["anchor_moved"] = {"desc": "被靠的那个盒子被推动 ≥ 2 cm", "when": {"ever": {"moved_from_start": {"obj": "$anchor", "min_cm": 2.0}}}}
            goal = {"all": [goal, {"not": {"ever": {"moved_from_start": {"obj": "$anchor", "min_cm": 2.0}}}}]}
        c = _hdr(spec, "basic", params, rel, instr)
        c.update(steps=steps, goal=goal, violations=["knock_over", "fallen"], failure_tags={**fails, **_common_fail(rel)})
        return c
    if kind == "carry":
        params = {"tool": _ref(cat(b["tool"])), "obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
        on_tool = _inbox("$obj", "$tool")
        steps = [{"id": "grasp", "expr": {"holding": {"obj": "$tool"}}, "keep_until": "placed", "keep": {"holding": {"obj": "$tool"}}},
                 {"id": "lifted", "expr": {"all": [{"holding": {"obj": "$tool"}}, {"lifted": {"obj": "$tool", "min_cm": 3}}]}},
                 {"id": "placed", "hold_s": 1.0, "keep_until": "end", "expr": {"all": [
                     {"near_point": {"obj": "$tool", "xy": "$geo.goal_xy", "dist_m": 0.08}}, {"released": {"obj": "$tool"}}]}}]
        hand_item = {"ever_for": {"s": 0.5, "expr": {"all": [{"holding": {"obj": "$obj"}}, {"not": {"holding": {"obj": "$tool"}}}]}}}
        goal = {"all": [{"step_ok": {"id": "placed"}}, on_tool, {"not": hand_item}]}
        fails = {"never_grasped": {"desc": "没拿起盘子", "when": {"not": {"step_done": {"id": "grasp"}}}},
                 "item_fell_off": {"desc": "东西从盘子上掉了", "when": {"not": on_tool}},
                 "hand_on_item": {"desc": "没拿盘子、直接用手拿了东西", "when": hand_item},
                 "missed_goal": {"desc": "盘子没放到目标附近（8 cm）", "when": {"not": {"step_done": {"id": "placed"}}}},
                 "object_on_floor": {"desc": "掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        c = _hdr(spec, "basic", params, ["$tool", "$obj"], instr)
        c.update(steps=steps, goal=goal, violations=VIOL, failure_tags={**fails, **_common_fail(["$tool", "$obj"])})
        return c
    if kind == "cart" and b.get("grip_only"):   # GRASP.CART_HANDLE on the push task's layouts: only the grip is judged
        kind = "cart_grip"
    if kind == "cart":
        # the asset's own category (contract instances are sampled by it; "shopping_cart" matched none, s9 compile failed)
        params = {"cart": _ref(cat(b["cart"])), "geo": {"type": "text"}}
        steps = [{"id": "cart_held", "expr": {"not": {"released": {"obj": "$cart"}}}, "progress_only": True},
                 {"id": "cart_at_counter", "hold_s": 1.0, "keep_until": "end", "expr": {"all": [
                     {"footprint_near": {"obj": "$cart", "lo": "$geo.cart_lo", "hi": "$geo.cart_hi", "polygon": "$geo.counter_polygon", "max_cm": 30}},
                     {"near_point": {"obj": "$cart", "xy": "$geo.items_xy", "dist_m": 0.9}},
                     {"not": {"tilted": {"obj": "$cart", "min_deg": 15, "absolute": True}}}]}}]
        fails = {"cart_not_at_counter": {"desc": "购物车没推到台前", "when": {"not": {"step_done": {"id": "cart_at_counter"}}}},
                 "cart_tipped": {"desc": "购物车倾斜 ≥ 15°", "when": {"ever": {"tilted": {"obj": "$cart", "min_deg": 15, "absolute": True}}}}}
        c = _hdr(spec, "basic", params, ["$cart"], instr)
        c.update(steps=steps, goal={"step_ok": {"id": "cart_at_counter"}}, violations=["knock_over", "fallen"],
                 failure_tags={**fails, **_common_fail(["$cart"])})
        return c
    if kind == "goto":
        params = {"mark": _ref(cat(b["landmark"])), "geo": {"type": "text"}}
        for k, oid in enumerate(b.get("obstacles") or [], 1):
            params[f"o{k}"] = _ref(cat(oid))
        nx = len(b.get("distractors") or [])
        for i in range(1, nx + 1):
            params[f"x{i}"] = _ref(cat(b["distractors"][i - 1]))
        rel = ["$mark"] + [f"$x{i}" for i in range(1, nx + 1)]
        there = {"all": [{"robot_near": {"target": "$mark", "dist_m": NAV_REACH_M}}]
                 + ([{"facing": {"target": "$mark", "max_deg": NAV_FACE_DEG}}] if b.get("face", True) else [])}
        steps = [{"id": "arrived", "expr": there},
                 {"id": "stopped", "expr": {"all": [there, {"robot_still": {}}]}, "hold_s": 1.0, "keep_until": "end"}]
        fails = {"never_reached": {"desc": f"没走到目标物 {NAV_REACH_M:g} m 以内" + ("并朝向它" if b.get("face", True) else ""),
                                   "when": {"not": {"step_done": {"id": "arrived"}}}},
                 "not_stopped": {"desc": "到了但没停稳（或停下时没朝向目标）",
                                 "when": {"all": [{"step_done": {"id": "arrived"}}, {"not": {"step_done": {"id": "stopped"}}}]}},
                 "touched_items": {"desc": "碰动了台面上的物品", "when": {"ever": {"others_moved": {"exclude": [], "min_cm": 2.0}}}}}
        c = _hdr(spec, "basic", params, rel, instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"all": [{"step_ok": {"id": "stopped"}},
                                            {"not": {"ever": {"others_moved": {"exclude": [], "min_cm": 2.0}}}}]},
                 violations=["knock_over", "fallen"], failure_tags={**fails, **_common_fail(rel)})
        return c
    if kind == "goto_point":
        params = {"mark": _ref(cat(b["landmark"])), "geo": {"type": "text"}}
        on_pt = {"robot_in_polygons": {"polygons": ["$geo.goal_poly"], "radius_m": POINT_REACH_M}}
        there = {"all": [on_pt, {"facing": {"target": "$mark", "max_deg": POINT_FACE_DEG}}]}
        steps = [{"id": "arrived", "expr": there},
                 {"id": "stopped", "expr": {"all": [there, {"robot_still": {}}]}, "hold_s": 1.0, "keep_until": "end"}]
        xfail = {}
        if spec.template == "nav_cross":       # the base centre passed over the threshold strip first
            over = {"robot_in_polygons": {"polygons": ["$geo.cross_poly"], "radius_m": CROSS_DEPTH_M}}
            steps.insert(0, {"id": "crossed", "expr": over})
            xfail = {"never_crossed": {"desc": "没有从门槛上开过去", "when": {"not": {"step_done": {"id": "crossed"}}}}}
        fails = {**xfail, "never_reached": {"desc": f"没到目标点 {POINT_REACH_M:g} m 以内", "when": {"not": {"ever": on_pt}}},
                 "wrong_heading": {"desc": f"位置到了，朝向误差 ≥ {POINT_FACE_DEG:g}°",
                                   "when": {"all": [on_pt, {"not": {"facing": {"target": "$mark", "max_deg": POINT_FACE_DEG}}}]}},
                 "not_stopped": {"desc": "到了但没停稳",
                                 "when": {"all": [{"step_done": {"id": "arrived"}}, {"not": {"step_done": {"id": "stopped"}}}]}}}
        c = _hdr(spec, "basic", params, ["$mark"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"step_ok": {"id": "stopped"}}, violations=["knock_over", "fallen"],
                 failure_tags={**fails, **_common_fail(["$mark"])})
        return c
    if kind == "align":
        params = {"mark": _ref(cat(b["landmark"])), "geo": {"type": "text"}}
        there = {"all": [{"robot_near": {"target": "$mark", "dist_m": ALIGN_REACH_M}},
                         {"facing": {"target": "$mark", "max_deg": ALIGN_FACE_DEG}}]}
        steps = [{"id": "arrived", "expr": there},
                 {"id": "stopped", "expr": {"all": [there, {"robot_still": {}}]}, "hold_s": 1.0, "keep_until": "end"}]
        fails = {"never_reached": {"desc": f"底盘没到目标物 {ALIGN_REACH_M:g} m 以内（手够不到）",
                                   "when": {"not": {"ever": {"robot_near": {"target": "$mark", "dist_m": ALIGN_REACH_M}}}}},
                 "not_square": {"desc": f"到了但没正对目标（偏角 ≥ {ALIGN_FACE_DEG:g}°）",
                                "when": {"all": [{"robot_near": {"target": "$mark", "dist_m": ALIGN_REACH_M}},
                                                 {"not": {"facing": {"target": "$mark", "max_deg": ALIGN_FACE_DEG}}}]}},
                 "not_stopped": {"desc": "到了但没停稳",
                                 "when": {"all": [{"step_done": {"id": "arrived"}}, {"not": {"step_done": {"id": "stopped"}}}]}},
                 "touched_items": {"desc": "碰动了台面上的物品", "when": {"ever": {"others_moved": {"exclude": [], "min_cm": 2.0}}}}}
        c = _hdr(spec, "basic", params, ["$mark"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"all": [{"step_ok": {"id": "stopped"}},
                                            {"not": {"ever": {"others_moved": {"exclude": [], "min_cm": 2.0}}}}]},
                 violations=["knock_over", "fallen"], failure_tags={**fails, **_common_fail(["$mark"])})
        return c
    if kind == "cooler_pick":
        params = {"obj": _ref(cat(b["obj"])), "art": _ref(cat(b["art"])), "geo": {"type": "text"}}
        placed = {"all": [{"on_polygon": {"obj": "$obj", "polygon": "$geo.goal_polygon", "top_z": "$geo.goal_top_z", "gap_cm": 2.0}},
                          {"outside": {"a": "$obj", "b": "$art"}},
                          {"released": {"obj": "$obj"}}, {"not": {"tilted": {"obj": "$obj", "min_deg": 30}}}]}
        steps = [{"id": "grasp", "expr": {"all": [{"holding": {"obj": "$obj"}}, {"lifted": {"obj": "$obj", "min_cm": 2}}]}},
                 {"id": "out", "expr": {"all": [{"holding": {"obj": "$obj"}}, {"outside": {"a": "$obj", "b": "$art"}}]}},
                 {"id": "placed", "expr": placed, "hold_s": 1.0, "keep_until": "end"}]
        fails = {"never_grasped": {"desc": "没从冰箱里拿到商品", "when": {"not": {"step_done": {"id": "grasp"}}}},
                 "not_out": {"desc": "拿起了但没拿出冰箱", "when": {"all": [{"step_done": {"id": "grasp"}}, {"not": {"step_done": {"id": "out"}}}]}},
                 "not_placed": {"desc": "拿出来了但没放到目标台面上",
                                "when": {"all": [{"step_done": {"id": "out"}}, {"not": {"step_done": {"id": "placed"}}}]}},
                 "object_on_floor": {"desc": "商品掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        c = _hdr(spec, "basic", params, ["$obj", "$art"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"step_ok": {"id": "placed"}}, violations=VIOL, failure_tags={**fails, **_common_fail(["$obj", "$art"])})
        return c
    if kind == "cooler_place":
        params = {"obj": _ref(cat(b["obj"])), "art": _ref(cat(b["art"])), "geo": {"type": "text"}}
        placed = {"all": [{"inside": {"a": "$obj", "b": "$art", "ratio": 0.9}},
                          {"released": {"obj": "$obj"}}, {"not": {"tilted": {"obj": "$obj", "min_deg": 30}}}]}
        steps = [{"id": "grasp", "expr": {"all": [{"holding": {"obj": "$obj"}}, {"lifted": {"obj": "$obj", "min_cm": 2}}]}},
                 {"id": "placed", "expr": placed, "hold_s": 1.0, "keep_until": "end"}]
        fails = {"never_grasped": {"desc": "没拿起商品", "when": {"not": {"step_done": {"id": "grasp"}}}},
                 "not_placed": {"desc": "拿起了但没放进冰箱",
                                "when": {"all": [{"step_done": {"id": "grasp"}}, {"not": {"step_done": {"id": "placed"}}}]}},
                 "object_on_floor": {"desc": "商品掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        c = _hdr(spec, "basic", params, ["$obj", "$art"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"step_ok": {"id": "placed"}}, violations=VIOL, failure_tags={**fails, **_common_fail(["$obj", "$art"])})
        return c
    if kind == "art_put_close":
        params = {"obj": _ref(cat(b["obj"])), "art": _ref(cat(b["art"])), "geo": {"type": "text"}}
        od = float(b.get("judge_open_deg", 60))
        cd = float(b.get("judge_closed_deg", 5))
        inside = {"all": [{"inside": {"a": "$obj", "b": "$art", "ratio": 0.9}}, {"released": {"obj": "$obj"}},
                          {"not": {"tilted": {"obj": "$obj", "min_deg": 30}}}]}
        closed = {"joint_le": {"joint": "$art.door", "deg": cd}}
        steps = [{"id": "opened", "expr": {"joint_ge": {"joint": "$art.door", "deg": od}}},
                 {"id": "grasp", "expr": {"all": [{"holding": {"obj": "$obj"}}, {"lifted": {"obj": "$obj", "min_cm": 1}}]}},
                 {"id": "placed", "expr": inside, "hold_s": 1.0},
                 {"id": "closed", "expr": {"all": [inside, closed]}, "hold_s": 1.0, "keep_until": "end"}]
        fails = {"never_opened": {"desc": f"门从没开到 {od:g}°", "when": {"not": {"ever": {"joint_ge": {"joint": "$art.door", "deg": od}}}}},
                 "never_grasped": {"desc": "门开了，但没拿起物品",
                                   "when": {"all": [{"step_done": {"id": "opened"}}, {"not": {"step_done": {"id": "grasp"}}}]}},
                 "not_placed": {"desc": "拿起了，但没放进去",
                                "when": {"all": [{"step_done": {"id": "grasp"}}, {"not": {"step_done": {"id": "placed"}}}]}},
                 "not_closed": {"desc": f"放进去了，但回合结束时门没关上（> {cd:g}°）",
                                "when": {"all": [{"step_done": {"id": "placed"}}, {"not": closed}]}},
                 "item_out_again": {"desc": "放进去的物品后来又不在里面了",
                                    "when": {"all": [{"step_done": {"id": "placed"}}, {"not": {"inside": {"a": "$obj", "b": "$art", "ratio": 0.9}}}]}},
                 "body_moved": {"desc": "被开关的物体被拖动 ≥ 5 cm", "when": {"ever": {"moved_from_start": {"obj": "$art", "min_cm": 5.0}}}},
                 "object_on_floor": {"desc": "物品掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        c = _hdr(spec, "basic", params, ["$obj", "$art"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"step_ok": {"id": "closed"}}, violations=VIOL, failure_tags={**fails, **_common_fail(["$obj", "$art"])})
        return c
    if kind == "pull_front":
        params = {"obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
        at_front = {"all": [{"on_polygon": {"obj": "$obj", "polygon": "$geo.front_polygon", "top_z": "$geo.goal_top_z",
                                            "gap_cm": 2.0}},
                            {"released": {"obj": "$obj"}}, {"not": {"tilted": {"obj": "$obj", "min_deg": 20}}}]}
        steps = [{"id": "moved", "expr": {"displaced": {"obj": "$obj", "min_cm": 5}}},
                 {"id": "front", "expr": at_front, "hold_s": 1.0, "keep_until": "end"}]
        fails = {"never_moved": {"desc": "货架深处的商品没被动过", "when": {"not": {"step_done": {"id": "moved"}}}},
                 "not_at_front": {"desc": f"动过了，但最后不在货架前沿 {PULL_FRONT_ZONE_M * 100:g} cm 以内（或倒了、没松手）",
                                  "when": {"all": [{"step_done": {"id": "moved"}}, {"not": {"step_done": {"id": "front"}}}]}},
                 "tipped_over": {"desc": "商品倒了（倾斜 ≥ 30°）", "when": {"ever": {"tilted": {"obj": "$obj", "min_deg": 30}}}},
                 "object_on_floor": {"desc": "商品掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        c = _hdr(spec, "basic", params, ["$obj"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"step_ok": {"id": "front"}}, violations=VIOL, failure_tags={**fails, **_common_fail(["$obj"])})
        return c
    if kind == "upright":
        params = {"obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
        up = {"all": [{"not": {"tilted": {"obj": "$obj", "min_deg": UPRIGHT_MAX_DEG, "absolute": True}}},
                      {"released": {"obj": "$obj"}}]}
        steps = [{"id": "grasp", "expr": {"all": [{"holding": {"obj": "$obj"}}, {"lifted": {"obj": "$obj", "min_cm": 3}}]}},
                 {"id": "upright", "expr": up, "hold_s": 2.0, "keep_until": "end"}]
        fails = {"never_grasped": {"desc": "没有把倒下的商品拿起来", "when": {"not": {"step_done": {"id": "grasp"}}}},
                 "not_upright": {"desc": f"拿起来了，但最后没有立正（倾斜 ≥ {UPRIGHT_MAX_DEG:g}°）或没松手",
                                 "when": {"all": [{"step_done": {"id": "grasp"}}, {"not": {"step_done": {"id": "upright"}}}]}}}
        c = _hdr(spec, "basic", params, ["$obj"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"step_ok": {"id": "upright"}}, violations=VIOL, failure_tags={**fails, **_common_fail(["$obj"])})
        return c
    if kind in ("frc_tighten", "frc_unscrew"):
        params = {"obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
        tipped = {"ever": {"tilted": {"obj": "$obj", "min_deg": FRC_TILT_DEG, "absolute": True}}}
        lifted = {"ever": {"lifted": {"obj": "$obj", "min_cm": FRC_LIFT_CM}}}
        keep = {"all": [{"not": {"tilted": {"obj": "$obj", "min_deg": FRC_TILT_DEG, "absolute": True}}},
                        {"not": {"lifted": {"obj": "$obj", "min_cm": FRC_LIFT_CM}}}]}
        if kind == "frc_tighten":     # clockwise = negative joint angle (cap joint about +z)
            steps = [{"id": "turned", "expr": {"joint_le": {"joint": "$obj.door", "deg": -30.0}}},
                     {"id": "tight", "expr": {"all": [{"joint_le": {"joint": "$obj.door", "deg": -FRC_TIGHT_DEG}}, keep]},
                      "hold_s": 1.0}]
            fails = {"never_turned": {"desc": "瓶盖没有被拧动（顺时针转动 < 30°）",
                                      "when": {"not": {"step_done": {"id": "turned"}}}},
                     "not_tight": {"desc": f"拧动了，但没拧紧（累计顺时针 < {FRC_TIGHT_DEG:g}°）",
                                   "when": {"all": [{"step_done": {"id": "turned"}}, {"not": {"step_done": {"id": "tight"}}}]}},
                     "bottle_tipped": {"desc": f"瓶子倾斜 ≥ {FRC_TILT_DEG:g}°", "when": tipped},
                     "bottle_lifted": {"desc": f"瓶子被提起 ≥ {FRC_LIFT_CM:g} cm", "when": lifted}}
            goal = {"step_ok": {"id": "tight"}}
        else:                         # counter-clockwise = positive turn; j1 = lid lift (prismatic, metres)
            steps = [{"id": "turned", "expr": {"joint_ge": {"joint": "$obj.door", "deg": 20.0}}},
                     {"id": "unlocked", "expr": {"joint_ge": {"joint": "$obj.door", "deg": FRC_UNLOCK_DEG}}},
                     {"id": "lid_off", "expr": {"all": [{"joint_ge": {"joint": "$obj.j1", "deg": FRC_LID_OFF_M}},
                                                        {"not": {"tilted": {"obj": "$obj", "min_deg": FRC_TILT_DEG,
                                                                            "absolute": True}}}]},
                      "hold_s": 1.0}]
            fails = {"never_turned": {"desc": "盖子没有被拧动（逆时针转动 < 20°）",
                                      "when": {"not": {"step_done": {"id": "turned"}}}},
                     "not_unlocked": {"desc": f"拧动了，但没拧开（逆时针 < {FRC_UNLOCK_DEG:g}°）",
                                      "when": {"all": [{"step_done": {"id": "turned"}}, {"not": {"step_done": {"id": "unlocked"}}}]}},
                     "lid_not_removed": {"desc": f"拧开了，但盖子没离开罐口 ≥ {FRC_LID_OFF_M * 100:g} cm",
                                         "when": {"all": [{"step_done": {"id": "unlocked"}}, {"not": {"step_done": {"id": "lid_off"}}}]}},
                     "jar_tipped": {"desc": f"罐子倾斜 ≥ {FRC_TILT_DEG:g}°", "when": tipped}}
            goal = {"step_ok": {"id": "lid_off"}}
        c = _hdr(spec, "basic", params, ["$obj"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal=goal, violations=["fallen"], failure_tags={**fails, **_common_fail(["$obj"])})
        return c
    if kind == "frc_screw":
        params = {"obj": _ref(cat(b["obj"])), "tool": _ref(cat(b["tool"])), "geo": {"type": "text"}}
        steps = [{"id": "grasp", "expr": {"all": [{"holding": {"obj": "$tool"}}, {"lifted": {"obj": "$tool", "min_cm": 3}}]}},
                 {"id": "turned", "expr": {"joint_le": {"joint": "$obj.door", "deg": -90.0}}},
                 {"id": "driven", "expr": {"all": [{"joint_le": {"joint": "$obj.door", "deg": -screw_deg(b)}},
                                                   {"not": {"displaced": {"obj": "$obj", "min_cm": FRC_BOARD_MOVE_CM}}}]},
                  "hold_s": 1.0}]
        fails = {"never_grasped": {"desc": "没有拿起螺丝刀", "when": {"not": {"step_done": {"id": "grasp"}}}},
                 "never_turned": {"desc": "拿起了螺丝刀，但螺丝没转动（< 90°）",
                                  "when": {"all": [{"step_done": {"id": "grasp"}}, {"not": {"step_done": {"id": "turned"}}}]}},
                 "not_driven": {"desc": f"螺丝转了，但不到 {screw_deg(b) / 360:g} 圈",
                                "when": {"all": [{"step_done": {"id": "turned"}}, {"not": {"step_done": {"id": "driven"}}}]}},
                 "board_pushed": {"desc": f"木板被推动 ≥ {FRC_BOARD_MOVE_CM:g} cm（压力过大 / 撞板）",
                                  "when": {"ever": {"displaced": {"obj": "$obj", "min_cm": FRC_BOARD_MOVE_CM}}}},
                 "board_tipped": {"desc": f"木板倾斜 ≥ {FRC_TILT_DEG:g}°",
                                  "when": {"ever": {"tilted": {"obj": "$obj", "min_deg": FRC_TILT_DEG, "absolute": True}}}}}
        c = _hdr(spec, "basic", params, ["$obj", "$tool"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"step_ok": {"id": "driven"}}, violations=["fallen"],
                 failure_tags={**fails, **_common_fail(["$obj", "$tool"])})
        return c
    if kind == "cart_grip":
        params = {"cart": _ref(cat(b["cart"])), "geo": {"type": "text"}}
        # 12-02: the hook's 'held' (finger-pair pinch) is empty on most frames of a closed bar grip, so 'holding' never
        # held for both hands; grasp_type is set exactly when a gripper is closed with contact (geniesim_signals)
        def _grip(h):
            return {"all": [{"any": [{"grasp_is": {"type": "top", "hand": h}}, {"grasp_is": {"type": "side", "hand": h}}]},
                            {"gripper_near": {"obj": "$cart", "cm": CART_GRIP_NEAR_CM, "hand": h}}]}
        both = {"all": [_grip("left"), _grip("right"), {"not": {"released": {"obj": "$cart"}}}]}
        steps = [{"id": "gripped", "expr": both, "hold_s": 2.0}]
        fails = {"never_gripped": {"desc": "两只手没有同时握住推把并保持 2 s", "when": {"not": {"step_done": {"id": "gripped"}}}},
                 "cart_tipped": {"desc": "购物车倾斜 ≥ 15°", "when": {"ever": {"tilted": {"obj": "$cart", "min_deg": 15, "absolute": True}}}}}
        c = _hdr(spec, "basic", params, ["$cart"], instr)
        c.update(steps=steps, goal={"step_ok": {"id": "gripped"}}, violations=["knock_over", "fallen"],
                 failure_tags={**fails, **_common_fail(["$cart"])})
        return c
    if kind == "carry_nav":
        params = {"obj": _ref(cat(b["obj"])), "mark": _ref(cat(b["landmark"])), "geo": {"type": "text"}}
        cs = []
        for i, x in enumerate(b.get("contents") or [], 1):
            params[f"c{i}"] = _ref(cat(x))
            cs.append(f"$c{i}")
        held = {"all": [{"holding": {"obj": "$obj"}}, {"not": {"tilted": {"obj": "$obj", "min_deg": 30}}}]}
        there = {"all": [held, {"robot_near": {"target": "$mark", "dist_m": NAV_REACH_M}},
                         {"facing": {"target": "$mark", "max_deg": NAV_FACE_DEG}}]}
        kept = {"all": [{"inside": {"a": x, "b": "$obj", "ratio": 0.5}} for x in cs]} if cs else None
        steps = [{"id": "grasp", "expr": {"all": [{"holding": {"obj": "$obj"}}, {"lifted": {"obj": "$obj", "min_cm": 3}}]},
                  "keep_until": "end", "keep": {"holding": {"obj": "$obj"}}},
                 {"id": "arrived", "expr": {"all": [there, {"robot_still": {}}]}, "hold_s": 1.0, "keep_until": "end"}]
        goal = {"all": [{"step_ok": {"id": "arrived"}}] + ([kept] if kept else [])}
        fails = {"never_grasped": {"desc": "一直没提起篮子", "when": {"not": {"step_done": {"id": "grasp"}}}},
                 "dropped": {"desc": "提起后半路掉了 / 松手了", "when": {"step_lost": {"id": "grasp"}}},
                 "tilted": {"desc": "篮子倾斜 ≥ 30°", "when": {"ever": {"tilted": {"obj": "$obj", "min_deg": 30}}}},
                 "never_reached": {"desc": "没提着篮子走到目标前停稳",
                                   "when": {"all": [{"step_done": {"id": "grasp"}}, {"not": {"step_done": {"id": "arrived"}}}]}}}
        if kept:
            fails["spilled"] = {"desc": "篮里商品掉出来了", "when": {"not": kept}}
        c = _hdr(spec, "basic", params, ["$obj", "$mark"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal=goal, violations=VIOL, failure_tags={**fails, **_common_fail(["$obj"] + cs)})
        return c
    if kind == "pick_out":
        params = {"obj": _ref(cat(b["obj"])), "container": _ref(cat(b["container"])), "geo": {"type": "text"}}
        no = len(b.get("others") or [])
        for i in range(1, no + 1):
            params[f"x{i}"] = _ref(cat(b["others"][i - 1]))
        others = [f"$x{i}" for i in range(1, no + 1)]
        out = {"all": [{"holding": {"obj": "$obj"}}, {"outside": {"a": "$obj", "b": "$container"}}]}
        steps = [{"id": "grasp", "expr": {"holding": {"obj": "$obj"}}, "keep_until": "out", "keep": {"holding": {"obj": "$obj"}}},
                 {"id": "out", "expr": out, "hold_s": 2.0, "keep_until": "end"}]
        stay = {"all": [{"inside": {"a": x, "b": "$container", "ratio": 0.5}} for x in others]} if others else None
        goal = {"all": [{"step_ok": {"id": "out"}}] + ([stay] if stay else [])
                + [{"not": {"any": [{"ever": {"holding": {"obj": x}}} for x in others]}}] * bool(others)}
        fails = {"never_grasped": {"desc": "一直没抓住目标物体", "when": {"not": {"step_done": {"id": "grasp"}}}},
                 "dropped": {"desc": "抓住后又掉了", "when": {"step_lost": {"id": "grasp"}}},
                 "not_out": {"desc": "抓住了但没完整拿出箱子 / 篮子并拿稳 2 s",
                             "when": {"all": [{"step_done": {"id": "grasp"}}, {"not": {"step_done": {"id": "out"}}}]}},
                 "object_on_floor": {"desc": "目标物体掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        if others:
            fails["wrong_object"] = {"desc": "拿错：抓起了箱里别的东西", "when": {"any": [{"ever": {"holding": {"obj": x}}} for x in others]}}
            fails["others_out"] = {"desc": "箱里其他东西被带出来了", "when": {"not": stay}}
        c = _hdr(spec, "basic", params, ["$obj", "$container"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal=goal, violations=VIOL, failure_tags={**fails, **_common_fail(["$obj", "$container"])})
        return c
    if kind == "pick":
        params = {"obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
        nx = len(b.get("distractors") or [])
        for i in range(1, nx + 1):
            params[f"x{i}"] = _ref(cat(b["distractors"][i - 1]))
        others = [f"$x{i}" for i in range(1, nx + 1)]
        steps = [{"id": "grasp", "expr": {"holding": {"obj": "$obj"}}, "keep_until": "lifted", "keep": {"holding": {"obj": "$obj"}}},
                 {"id": "lifted", "expr": {"all": [{"holding": {"obj": "$obj"}}, {"lifted": {"obj": "$obj", "min_cm": 5}}]},
                  "hold_s": 1.0, "keep_until": "end"}]
        goal = {"step_ok": {"id": "lifted"}}
        fails = {"never_grasped": {"desc": "一直没抓住目标物体", "when": {"not": {"step_done": {"id": "grasp"}}}},
                 "dropped": {"desc": "抓住后又掉了", "when": {"step_lost": {"id": "grasp"}}},
                 "not_lifted": {"desc": "抓住了但没抬起 5 cm 并拿稳",
                                "when": {"all": [{"step_done": {"id": "grasp"}}, {"not": {"step_done": {"id": "lifted"}}}]}},
                 "object_on_floor": {"desc": "目标物体掉到地上", "when": {"event": {"type": "drop_outside"}}}}
        if others:
            fails["wrong_object"] = {"desc": "拿错：抓起了干扰物", "when": {"any": [{"ever": {"holding": {"obj": x}}} for x in others]}}
            goal = {"all": [goal, {"not": {"any": [{"ever": {"holding": {"obj": x}}} for x in others]}}]}
        if others and b.get("dense"):          # GRASP.DENSE_SHELF: neighbours displaced < 3 cm, not tipped
            bump = {"any": [{"ever": {"moved_from_start": {"obj": x, "min_cm": 3.0}}} for x in others]
                    + [{"tilted": {"obj": x, "min_deg": 30}} for x in others]}
            fails["neighbour_disturbed"] = {"desc": "相邻商品被碰动 ≥ 3 cm 或碰倒", "when": bump}
            goal = {"all": [goal, {"not": bump}]}
        c = _hdr(spec, "basic", params, ["$obj"], instr)
        c.update(steps=steps, goal=goal, violations=VIOL, failure_tags={**fails, **_common_fail(["$obj"])})
        return c
    if kind == "place_on":
        params = {"obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
        placed = {"all": [{"on_polygon": {"obj": "$obj", "polygon": "$geo.goal_polygon", "top_z": "$geo.goal_top_z", "gap_cm": 2.0}},
                          {"released": {"obj": "$obj"}}, {"not": {"tilted": {"obj": "$obj", "min_deg": 30}}}]}
        if spec.template == "place_slot":         # into the slot between the neighbours
            placed = {"all": [{"near_point": {"obj": "$obj", "xy": "$geo.goal_xy", "dist_m": SLOT_REACH_M}},
                              {"on_polygon": {"obj": "$obj", "polygon": "$geo.goal_polygon", "top_z": "$geo.goal_top_z", "gap_cm": 2.0}},
                              {"released": {"obj": "$obj"}}, {"not": {"tilted": {"obj": "$obj", "min_deg": 10}}}]}
        if spec.template == "place_move":         # same surface: on_polygon holds at t=0 (s5 judge_t0) -> the marked spot
            placed = {"all": [{"near_point": {"obj": "$obj", "xy": "$geo.goal_xy", "dist_m": 0.08}},
                              {"released": {"obj": "$obj"}}, {"not": {"tilted": {"obj": "$obj", "min_deg": 30}}}]}
        steps = [{"id": "grasp", "expr": {"holding": {"obj": "$obj"}}, "keep_until": "carried", "keep": {"holding": {"obj": "$obj"}}},
                 {"id": "lifted", "expr": {"all": [{"holding": {"obj": "$obj"}}, {"lifted": {"obj": "$obj", "min_cm": 5}}]}},
                 {"id": "carried", "expr": {"all": [{"holding": {"obj": "$obj"}}, {"displaced": {"obj": "$obj", "min_cm": 25}},
                                                    {"near_polygon": {"obj": "$obj", "polygon": "$geo.goal_polygon", "dist_m": 0.5}}]}},
                 {"id": "placed", "expr": placed, "hold_s": 1.0, "keep_until": "end"}]
        fails = {"never_grasped": {"desc": "一直没抓住目标物体", "when": {"not": {"step_done": {"id": "grasp"}}}},
                 "dropped_in_transit": {"desc": "抓起后、放到目标前掉了", "when": {"step_lost": {"id": "grasp"}}},
                 "object_on_floor": {"desc": "目标物体掉到地上", "when": {"event": {"type": "drop_outside"}}},
                 "wrong_place": {"desc": "拿起过，最后放在了目标台面以外的地方",
                                 "when": {"all": [{"step_done": {"id": "lifted"}}, {"released": {"obj": "$obj"}},
                                                  {"not": {"near_polygon": {"obj": "$obj", "polygon": "$geo.goal_polygon", "dist_m": 0.0}}}]}},
                 "still_holding": {"desc": "到了目标附近但一直没松手",
                                   "when": {"all": [{"holding": {"obj": "$obj"}},
                                                    {"near_polygon": {"obj": "$obj", "polygon": "$geo.goal_polygon", "dist_m": 0.3}}]}},
                 "tipped_over": {"desc": "放下后倒了（倾斜 ≥ 30°）",
                                 "when": {"all": [{"released": {"obj": "$obj"}}, {"tilted": {"obj": "$obj", "min_deg": 30}}]}}}
        if spec.template == "place_move":         # s5 judge_t0 also rejects distance leaves that hold at t=0
            steps[2]["expr"] = {"all": [{"holding": {"obj": "$obj"}}, {"displaced": {"obj": "$obj", "min_cm": 10}}]}
        if spec.template == "cart_to_surface":    # the cart stands next to the goal surface: near_polygon holds at t=0
            steps[2]["expr"] = {"all": [{"holding": {"obj": "$obj"}}, {"displaced": {"obj": "$obj", "min_cm": 15}}]}
            if b.get("lie"):                      # lay in the cart: stood up; tilt to world up (absolute: the start pose lies)
                placed["all"][-1] = {"not": {"tilted": {"obj": "$obj", "min_deg": UPRIGHT_MAX_DEG, "absolute": True}}}
                fails["tipped_over"] = {"desc": f"放下后没有立正（倾斜 ≥ {UPRIGHT_MAX_DEG:g}°）",
                                        "when": {"all": [{"released": {"obj": "$obj"}},
                                                         {"tilted": {"obj": "$obj", "min_deg": UPRIGHT_MAX_DEG, "absolute": True}}]}}
        goal = {"step_ok": {"id": "placed"}}
        if b.get("fluid"):                        # liq_carry: the water stays in the container (bmkgen/fluid.py)
            mx = float(b["fluid"].get("max_spill", 0.10))
            dry = {"fluid_le": {"key": "spilled", "max": mx}}
            goal = {"all": [goal, dry]}
            fails["spilled"] = {"desc": f"洒出（不在杯里）的水超过 {mx:.0%}", "when": {"not": dry}}
            for st_ in steps:                     # set down upright: the water card is stricter than 30 deg
                if st_["id"] == "placed":
                    st_["expr"]["all"] = [x if "not" not in x else {"not": {"tilted": {"obj": "$obj", "min_deg": 15}}}
                                          for x in st_["expr"]["all"]]
        nb = [f"$n{k}" for k in range(1, len(b.get("neighbors") or []) + 1)]
        for k, nid in enumerate(b.get("neighbors") or [], 1):
            params[f"n{k}"] = _ref(cat(nid))
        if nb:
            bump = {"any": [{"ever": {"moved_from_start": {"obj": x, "min_cm": 2.0}}} for x in nb]}
            fails["neighbour_disturbed"] = {"desc": "货位两边的商品被碰动 ≥ 2 cm", "when": bump}
            goal = {"all": [goal, {"not": bump}]}
        c = _hdr(spec, "basic", params, ["$obj"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal=goal, violations=VIOL, failure_tags={**fails, **_common_fail(["$obj"])})
        return c
    if kind == "bimanual":                     # both hands on the box (primitives grasp2 .. release2)
        params = {"obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
        both = {"all": [{"holding": {"obj": "$obj", "hand": "left"}}, {"holding": {"obj": "$obj", "hand": "right"}}]}
        steps = [{"id": "both_hands", "expr": both},
                 {"id": "lifted", "expr": {"all": [both, {"lifted": {"obj": "$obj", "min_cm": 5}}]}},
                 {"id": "placed", "hold_s": 1.0, "keep_until": "end", "expr": {"all": [{"displaced": {"obj": "$obj", "min_cm": 25}},
                  {"released": {"obj": "$obj"}}, {"not": {"tilted": {"obj": "$obj", "min_deg": 15}}}]}}]
        if spec.template == "bim_carry":       # carried to surface B: set down at the marked spot
            steps[2]["expr"]["all"][0] = {"near_point": {"obj": "$obj", "xy": "$geo.goal_xy", "dist_m": BIM_CARRY_REACH_M}}
        fails = {"never_lifted": {"desc": "没用双手抬起来", "when": {"not": {"step_done": {"id": "lifted"}}}}}
        c = _hdr(spec, "basic", params, ["$obj"], instr)
        c.update(steps=steps, goal={"step_ok": {"id": "placed"}}, violations=VIOL, failure_tags={**fails, **_common_fail(["$obj"])})
        return c
    if kind in ("bim_hold_insert", "bim_hold_cap"):   # BIM-1 / BIM-3: one hand holds, the other works (bmkgen/bim2.py)
        params = {"obj": _ref(cat(b["obj"])), "container": _ref(cat(b["container"])), "geo": {"type": "text"}}
        lift = float(b.get("hold_lift_cm", BIM_HOLD_LIFT_CM if kind == "bim_hold_insert" else 0.0))
        hold = {"holding": {"obj": "$container", "hand": "left"}}
        if lift > 0:
            hold = {"all": [hold, {"lifted": {"obj": "$container", "min_cm": lift}}]}
        work = {"all": [hold, {"holding": {"obj": "$obj", "hand": "right"}},
                        {"lifted": {"obj": "$obj", "min_cm": 3}}]}
        if kind == "bim_hold_insert":
            done = {"all": [_inbox("$obj", "$container"), {"released": {"obj": "$obj"}}]}
            tag, desc = "not_in", "回合结束时物体不在承接件里"
        else:
            done = {"all": [{"on": {"a": "$obj", "b": "$container", "gap_cm": float(b.get("gap_cm", 2.0))}},
                            {"centered": {"a": "$obj", "b": "$container", "max_cm": float(b.get("center_cm", 3.0))}},
                            {"released": {"obj": "$obj"}}]}
            tag, desc = "not_capped", "回合结束时盖子没有正着盖在杯口上"
        steps = [{"id": "held", "expr": hold},
                 {"id": "both_busy", "expr": work},
                 {"id": "done", "expr": done, "hold_s": 1.0, "keep_until": "end"}]
        fails = {"no_hold": {"desc": "左手自始至终没有扶住" + ("并抬起" if lift > 0 else "") + "承接件",
                             "when": {"not": {"step_done": {"id": "held"}}}},
                 "single_hand": {"desc": "没有一只手扶住、另一只手操作",
                                 "when": {"not": {"step_done": {"id": "both_busy"}}}},
                 tag: {"desc": desc, "when": {"not": done}}}
        c = _hdr(spec, "basic", params, ["$obj", "$container"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"step_ok": {"id": "done"}}, violations=VIOL,
                 failure_tags={**fails, **_common_fail(["$obj", "$container"])})
        return c
    if kind == "bim_handover":                 # BIM-4: right hand -> left hand -> container (bmkgen/bim2.py)
        params = {"obj": _ref(cat(b["obj"])), "container": _ref(cat(b["container"])), "geo": {"type": "text"}}
        up = float(b.get("handover_cm", BIM_HO_MIN_CM))
        rh = {"holding": {"obj": "$obj", "hand": "right"}}
        lh = {"holding": {"obj": "$obj", "hand": "left"}}
        air = {"lifted": {"obj": "$obj", "min_cm": up}}
        steps = [{"id": "right_holds", "expr": {"all": [rh, air]}},
                 {"id": "both_hands", "expr": {"all": [rh, lh, air]}},
                 {"id": "passed", "expr": {"all": [lh, {"not": rh}, air]}},
                 {"id": "placed", "hold_s": 1.0, "keep_until": "end",
                  "expr": {"all": [_inbox("$obj", "$container"), {"released": {"obj": "$obj"}}]}}]
        fails = {"no_handover": {"desc": "没有在空中左右手交接（左手始终没接到）",
                                 "when": {"not": {"step_done": {"id": "passed"}}}},
                 "not_in_air": {"desc": f"交接时物体离桌面不到 {up:.0f} cm",
                                "when": {"not": {"step_done": {"id": "both_hands"}}}},
                 "not_in_container": {"desc": "回合结束时物体不在容器里",
                                      "when": {"not": _inbox("$obj", "$container")}}}
        c = _hdr(spec, "basic", params, ["$obj", "$container"], instr)
        c["order"] = "sequential"
        c.update(steps=steps, goal={"step_ok": {"id": "placed"}}, violations=VIOL,
                 failure_tags={**fails, **_common_fail(["$obj", "$container"])})
        return c
    if kind in ("cloth_in", "cloth_fold", "cloth_cover"):
        return _cloth_card(spec, assets, kind, instr)
    raise ValueError(f"no capability card builder for {spec.template} ({kind})")


def _cov_le(key, v):
    return {"coverage_le": {"region": key, "max_ratio": v}}


def _cloth_card(spec, assets, kind, instr):
    """FEM cloth cards: the judge reads bmkgen/cloth.py signals from WorldState.coverage (a missing key reads 1.0)"""
    from . import cloth as CL
    b = spec.bindings
    cat = lambda aid: assets[aid].category if aid in assets else "object"  # noqa: E731
    params = {"obj": _ref(cat(b["obj"])), "geo": {"type": "text"}}
    related = ["$obj"]
    if b.get("container"):
        params["container"] = _ref(cat(b["container"]))
        related.append("$container")
    pinned = {"not": _cov_le("cloth.pinned", 0.5)}
    released = _cov_le("cloth.pinned", 0.5)
    steps = [{"id": "grasp", "expr": pinned},
             {"id": "lifted", "expr": {"all": [pinned, {"not": _cov_le("cloth.lift", 0.04)}]}}]
    if kind == "cloth_in":
        done = _cov_le("cloth.out", CL.OUT_MAX)
        tag, desc = "not_in", f"回合结束时毛巾不到 {100 * (1 - CL.OUT_MAX):.0f}% 在篮子里"
    elif kind == "cloth_cover":
        done = _cov_le("cloth.uncover", CL.UNCOVER_MAX)
        tag, desc = "not_covered", f"回合结束时毛巾盖住的碗口不到 {100 * (1 - CL.UNCOVER_MAX):.0f}%"
    else:
        done = {"all": [_cov_le("cloth.corner_d", CL.CORNER_MAX_M), _cov_le("cloth.area", CL.AREA_MAX)]}
        tag, desc = "not_folded", f"回合结束时没有对折好（对应角距离 ≥ {CL.CORNER_MAX_M * 100:.0f} cm 或面积 > {CL.AREA_MAX:.0%}）"
        steps = [{"id": "grasp", "expr": pinned}]
    steps.append({"id": "done", "expr": {"all": [done, released]}, "hold_s": 1.0, "keep_until": "end"})
    fails = {"never_grasped": {"desc": "没有抓起毛巾（夹爪没有夹住布料）", "when": {"not": {"step_done": {"id": "grasp"}}}},
             tag: {"desc": desc, "when": {"not": done}},
             "still_holding": {"desc": "结束时还抓着毛巾没松手", "when": {"not": released}}}
    c = _hdr(spec, "basic", params, related, instr)
    c.update(steps=steps, goal={"step_ok": {"id": "done"}}, violations=["fallen"],
             failure_tags={**fails, **_common_fail(related)})
    return c


def roles_count(template: str, b: dict) -> dict:
    """per-layout role counts the card declares (max over layouts: pre_count / count ranges)"""
    tp = CAP_TEMPLATES[template]
    if tp["card"] in ("answer", "ask"):
        return {"o": 0 if b.get("count_obj") else len(b.get("objs") or [])}
    if tp["card"] in ("goto", "pick", "place_on", "goto_point", "align"):
        return {"x": len(b.get("distractors") or []), **({"o": len(b["obstacles"])} if b.get("obstacles") else {}),
                **({"n": len(b["neighbors"])} if b.get("neighbors") else {})}
    if tp["card"] == "pick_out":
        return {"x": len(b.get("others") or [])}
    if tp["card"] == "carry_nav":
        return {"c": len(b.get("contents") or [])}
    if tp["card"].startswith("cloth_"):
        return {}
    pre = len(b.get("pre") or [])
    return {"d": len(b.get("objs") or []), "x": len(b.get("distractors") or []), "p": pre}


# t=0 judge: checkpoints a sequential card gates behind earlier ones may hold at t=0 (put it back where it was)
T0_SKIP = {"mem_return_origin": ["back"], "upright": ["upright"]}
# t=0 judge: leaves on these card objects describe a state that must persist (the item stays on the carried plate);
# they hold at t=0 by design and are not "already solved" signals
T0_KEEP = {"tool_carry": ["$obj"]}
