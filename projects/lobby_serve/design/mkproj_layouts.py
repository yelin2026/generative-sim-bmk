"""Project of the two medium layouts of "bring the guest the hot drink": L0 of this project's predecessor
(lobby_serve_round_r1pro) stays as it is; here L1 = other table, L2 = microwave turned on the counter.
usage: mkproj_layouts.py <assets root> <nav grid of the round project> (reads serve_l1.json / serve_l2.json next to this file)"""
import copy, json, math, os, shutil, sys
import yaml
H = os.path.dirname(os.path.abspath(__file__)); A = sys.argv[1].rstrip("/") + "/"; P0 = H + "/../lobby_serve_round_r1pro.yaml"; NM = "lobby_serve_mid_r1pro"; OUT = "bmkgen_out/20261216_lobby_drink_layouts/"
S0 = A + "bmkgen_out/20261215_lobby_drink/scene_round/"; SC = "simready/scenes/real2sim/scene_798a54acd50446d094ec0aa1002ef19d/bmk_serve"
p = yaml.safe_load(open(P0)); sv0 = p["tasks"]["capability"][0]["bind"]["serve"]
circ = lambda c, r: [[round(c[0] + r * math.cos(2 * math.pi * k / 32), 4), round(c[1] + r * math.sin(2 * math.pi * k / 32), 4)] for k in range(32)]
C2, Z2 = (-3.584, 3.504), .7473
sm = json.load(open(S0 + "scene_meta.json")); sm["scene_usd"] = A + SC + "/scene.usda"; sm["surfaces"] = [s for s in sm["surfaces"] if s["name"] != "S05"] + [{"name": "round_table_plant", "top_z": Z2, "polygon": circ(C2, .40), "free_polygon": circ(C2, .38), "kind": "table", "source": "code"}]
D = A + OUT + "scene/"; os.makedirs(D, exist_ok=True); json.dump(sm, open(D + "scene_meta.json", "w"))
for f in ("nav_grid.npz", "scene_extra.json"): shutil.copy(S0 + f, D + f)
r = lambda x: [round(float(v), 4) for v in x]; q = lambda z: {k: round(float(v), 5) for k, v in z.items()}
def variant(d, cup):
    return {"mw": {"xyz": r(d["mw"]["xyz"]), "yaw": round(d["mw"]["yaw"], 3)}, "cup_front": cup, "spot": r(d["spot"]), "place": r(d["place"]["target"]), "start": r(d["start"]), "hub": r(d["hub"]), "q_ready": q(d["q_ready"]),
            "open": {"stance": r(d["open"]["stance"]), "cam": d["open"]["cam"], "q0": q(d["open"]["q0"])}, "close": {"stance": r(d["close"]["stance"]), "cam": d["close"]["cam"], "q0": q(d["close"]["q0"]), "shut": [r(x) for x in d["close"]["shut"]]},
            "grasp_stance": r(d["grasp"]["stance"]), "place_stance": r(d["place"]["stance"]), "routes": {k: [r(w) for w in v["pts"]] for k, v in d["routes"].items()}}
# where things are (the model gets no map: only this text, the cameras and its odometry), not how to do the task. Measured: the
# microwave stands 3.4 m along the 3.9 m bar; the tables 2.7 m beyond its left end, 6.3 m and 7.6 m from the microwave
ZH = ("客人的咖啡热好了，帮忙从吧台上的微波炉里拿出来，放到{0}上。微波炉在吧台的右端。面向吧台时，圆桌区在吧台左端再往左、沙发背后屏风的另一侧，靠窗有两张白色圆桌；{1}。"
      "先拉开微波炉门，把纸杯取出来放到旁边的台面上，关上微波炉门，再拿起纸杯放到那张圆桌上，全程杯子不能倒，咖啡不要洒出来。")
EN = ("The guest's coffee is ready: take it out of the microwave on the bar counter and put it on {0}. The microwave is at the right end of the bar. Facing the bar, the round tables are to the left, beyond the left end of the bar "
      "and on the other side of the screen behind the sofa: two white round tables by the window; {1}. Open the microwave door, take the paper cup out and put it on the counter next to it, close the microwave door, then pick the cup up again and set it on that round table. The cup must not tip over and the coffee must not spill.")
L1, L2 = (json.load(open(f"{H}/serve_l{k}.json")) for k in (1, 2))
v1 = {"name": "L1", **variant(L1, [-.02, .035]), "table": {"on": "round_table_plant", "top": Z2, "area": circ(C2, .39)}, "instruction_zh": ZH.format("绿植旁边、放着纸巾盒的那张白色圆桌", "要放的是离吧台较远的那张，离微波炉大约 7.5 米，旁边有一盆高大的绿植，桌上有纸巾盒"),
      "instruction_en": EN.format("the white round table next to the potted plant, the one with the tissue holder on it", "the one you want is the farther one from the bar, about 7.5 m from the microwave, with a tall potted plant beside it and a tissue holder on it"),
      "video_cams": [sv0["video_cams"][0], {"x": [-9, 2.78], "eye": [-2.3, 4.6, 1.6], "tgt": [-3.1, 3.45, .9]}]}
v2 = {"name": "L2", **variant(L2, [-.02, -.02]), "table": sv0["table"], "instruction_zh": ZH.format("离吧台最近的那张白色圆桌", "要放的是离吧台较近的那张，离微波炉大约 6 米，桌面是空的"),
      "instruction_en": EN.format("the white round table closest to the bar counter", "the one you want is the nearer one to the bar, about 6 m from the microwave, with nothing on it"), "video_cams": [sv0["video_cams"][0], {"x": [-9, 2.78], "eye": [-2.9, 4.6, 1.6], "tgt": [-2.0, 5.35, .9]}]}
p["name"], p["out"] = NM, "{assets_root}/" + OUT + NM; p["scene"].update(usd="{assets_root}/" + SC + "/scene.usda", genie_scene_dir=SC + "/genie_g2", genie_scene_usd=SC + "/genie_g2/background.usda", provided={"scene_meta": "{assets_root}/" + OUT + "scene/scene_meta.json"})
t = p["tasks"]["capability"][0]; t.update(name_zh="给客人取热饮·圆桌（中等）", zh=[ZH.format("指定的白色圆桌", "具体是哪一张见各布局的指令")], en=[EN.format("the white round table you are told", "each layout names its own")])
t["bind"]["serve"] = {**{k: sv0[k] for k in ("counter", "cup_yaw", "plate_z", "carry")}, "layouts": [v1, v2]}
p["layout"].update(per_task=2, min_layouts=2, n_try=6, workers=1); p["physics"]["host"] = "mm-dev4"; p["accept"]["oracle"]["port_base"] = 26500; p["report"]["name_zh"] = "给客人取热饮·中等（圆桌，两个布局）"
class Dm(yaml.SafeDumper):
    def ignore_aliases(self, data): return True
Dm.add_representer(list, lambda s, x: s.represent_sequence("tag:yaml.org,2002:seq", x, flow_style=all(not isinstance(e, dict) for e in x)))
open(H + f"/../{NM}.yaml", "w").write("# 给客人取热饮·中等难度的两个布局（12-16，酒店大厅，R1 Pro + 原装夹爪）：步骤同 lobby_serve_round_r1pro。第 1 个：送到绿植旁有纸巾盒的另一张圆桌，\n# 机器人从圆桌区出发；第 2 个：微波炉在台面上转 15°、杯子放在转盘右侧，送到离吧台最近的圆桌。数字来自 design/serve_l{1,2}.json\n# （tools/microwave/{serve_table,lobby_plan,serve_design}.py），本文件由 design/mkproj_layouts.py 生成\n"
    + yaml.dump(p, Dumper=Dm, allow_unicode=True, sort_keys=False, width=220)); print("project written")
