import json,os,math,yaml,sys
L=os.path.expanduser("~/scratch_lobby_mw/"); A=os.path.expanduser("~/codes/genie_sim_assets/"); d=json.load(open(L+"serve.json")); O,U,V=(.492,5.579),(.899,-.438),(.438,.899)
cw=lambda u,v:[round(O[0]+u*U[0]+v*V[0],4),round(O[1]+u*U[1]+v*V[1],4)]
sm=json.load(open(L+"lobby_scene_meta.json")); SC="simready/scenes/real2sim/scene_798a54acd50446d094ec0aa1002ef19d/bmk_serve"; sm["scene_usd"]=A+SC+"/scene.usda"
for s in sm["surfaces"]:
    if s["name"]=="S08": s["name"]="bar_counter"; s["top_z"]=.898
c=(1.279,2.129); circ=lambda r:[[round(c[0]+r*math.cos(2*math.pi*k/32),4),round(c[1]+r*math.sin(2*math.pi*k/32),4)] for k in range(32)]
sm["surfaces"].append({"name":"coffee_table","top_z":.3784,"polygon":circ(.40),"free_polygon":circ(.38),"kind":"table","source":"code"})
D=A+"bmkgen_out/20261215_lobby_drink/scene"; os.makedirs(D,exist_ok=True); json.dump(sm,open(D+"/scene_meta.json","w"))
Tf_cup=[-.02,.035]; r=lambda x:[round(float(v),4) for v in x]; q=lambda z:{k:round(float(v),5) for k,v in z.items()}
sv={"counter":{"on":"bar_counter","top":.898,"area":[cw(2.00,.0),cw(3.885,.0),cw(3.885,.75),cw(3.67,.75),cw(3.67,.225),cw(2.00,.225)]},
 "table":{"on":"coffee_table","top":.3784,"area":circ(.39)},"mw":{"xyz":r(d["mw"]["xyz"]),"yaw":round(d["mw"]["yaw"],3)},"cup_front":Tf_cup,"cup_yaw":130.0,"plate_z":.035,"spot":r(d["spot"]),"place":r(d["place"]["target"]),
 "start":r(d["start"]),"hub":r(d["hub"]),"carry":[.5,-.25,1.2],"q_ready":q(d["q_ready"]),
 "open":{"stance":r(d["open"]["stance"]),"cam":d["open"]["cam"],"q0":q(d["open"]["q0"])},
 "close":{"stance":r(d["close"]["stance"]),"cam":d["close"]["cam"],"q0":q(d["close"]["q0"]),"shut":[r(x) for x in d["close"]["shut"]]},
 "grasp_stance":r(d["grasp"]["stance"]),"place_stance":r(d["place"]["stance"]),"routes":{k:[r(p) for p in v["pts"]] for k,v in d["routes"].items()},
 "video_cams":[{"x":[2.78,9],"eye":[*cw(2.55,-1.15),1.75],"tgt":[*cw(3.45,.15),1.0]},{"x":[-9,2.78],"eye":[.75,.55,1.45],"tgt":[1.75,1.85,.6]}]}
p={"name":"lobby_serve_r1pro","out":"{assets_root}/bmkgen_out/20261215_lobby_drink/lobby_serve_r1pro","path_map":[["{assets_root}","/geniesim_assets"],["{genie_sim}","/workspace"]],
 "scene":{"usd":"{assets_root}/"+SC+"/scene.usda","genie_scene_dir":SC+"/genie_g2","genie_scene_usd":SC+"/genie_g2/background.usda","sim_support":False,"freeze_props":True,"provided":{"scene_meta":"{assets_root}/bmkgen_out/20261215_lobby_drink/scene/scene_meta.json"}},
 "assets":[{"id":"hot_cup","path":"{assets_root}/simready/objects/internal/lobby/hot_cup/asset.usda","keep_colliders":True,"solver":{"pos_iters":64,"vel_iters":1},"provided":{"annotation":{"category":"cup","name_zh":"黄色纸杯（热咖啡）","aliases":["paper cup","hot coffee"]}}},
  {"id":"microwave","path":"{assets_root}/simready/objects/internal/lobby/microwave_black/asset.usda","keep_colliders":True,"provided":{"annotation":{"category":"microwave","name_zh":"微波炉","aliases":["microwave oven"]}}}],
 "robot":{"preset":"r1pro"},
 "tasks":{"templates":[],"require_mobile_share":0.0,"capability":[{"id":"serve_hot_drink","template":"serve_hot_drink","src":"bar_counter","dst":"coffee_table","name_zh":"给客人取热饮",
   "zh":["客人的咖啡热好了，帮忙从微波炉里拿出来，送到沙发前的茶几上。先拉开微波炉门，把纸杯取出来放到旁边的台面上，关上微波炉门，再拿起纸杯送到茶几上，全程杯子不能倒，咖啡不要洒出来。"],
   "en":["The guest's coffee is ready: take it out of the microwave and bring it to the coffee table in front of the sofa. Open the microwave door, take the paper cup out and put it on the counter next to it, close the microwave door, then pick the cup up again and set it on the coffee table. The cup must not tip over and the coffee must not spill."],
   "bind":{"obj":"hot_cup","art":"microwave","serve":sv}}]},
 "layout":{"host":"local","per_task":1,"min_layouts":1,"n_try":3,"verify_rounds":0},"physics":{"host":"mm-dev8","local_fallback":False,"workers":1},"accept":{"oracle":{"port_base":25700}},"llm":{"enabled":False},
 "isaac":{"cmd":"tools/run_in_isaac.sh"},"external":{"bmk_repo":"{bmk_repo}","bmk_mirror":"{bmk_mirror}","genie_sim":"{genie_sim}"},"report":{"name_zh":"给客人取热饮（酒店大厅，R1 Pro）"}}
R=os.path.expanduser("~/codes/create_bmk_wt/lobby_mw/projects/lobby_serve"); os.makedirs(R,exist_ok=True)
class Dm(yaml.SafeDumper): pass
Dm.add_representer(list,lambda s,x:s.represent_sequence("tag:yaml.org,2002:seq",x,flow_style=all(not isinstance(e,dict) for e in x)))
open(R+"/lobby_serve_r1pro.yaml","w").write("# 给客人取热饮（12-15，酒店大厅）：R1 Pro + 原装夹爪，微波炉取纸杯 -> 台面 -> 关门 -> 茶几。bind.serve 的数字来自\n# robots/galaxea_r1pro/tools/microwave/{lobby_plan,table_plan,serve_design}.py（连续 IK + 真实网格余量 + 底盘路线）\n"+yaml.dump(p,Dumper=Dm,allow_unicode=True,sort_keys=False,width=220)); print("project written")
