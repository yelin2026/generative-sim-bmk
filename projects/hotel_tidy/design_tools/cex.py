import json,sys,glob,copy,os
sys.path.insert(0,os.getcwd())
from bmk.contract import AssetContract
from bmk.composite import load_any_spec,make_judge
from bmk.state import state_from_dict
B="/mnt/training/robot_learning/users/yelin/sim/genie_sim_assets/bmkgen_out/20261215_hotel_tidy/hotel_tidy_r1pro"
D=glob.glob(B+"/r1_runs/*/g1/hook/*")[0];raw=[json.loads(l) for l in open(D+"/states.jsonl") if l.strip()]
man=json.load(open(B+"/manifest_r1pro.json"))[0]
spec=load_any_spec(man["spec"].replace("/home/yelin/codes/genie_sim_assets",B.split("/bmkgen_out")[0]))
def shift(o,d,quat=None):
    o["pos"]=[a+b for a,b in zip(o["pos"],d)];o["aabb"]=[[a+b for a,b in zip(c,d)] for c in o["aabb"]]
    if quat: o["quat"]=quat
def run(name,edit=None):
    c=AssetContract.load(B+"/contract.yaml");c.control_hz=30.0
    j=make_judge(spec,{**man["bindings"],"difficulty":{}},c)
    last=None
    for r in raw:
        if edit: r=copy.deepcopy(r);edit(r)
        last=r
        if j.step(state_from_dict(r)): break
    else:                                   # hold the last frame until the limit
        for k in range(1,1400):
            q=dict(last,t=last["t"]+.5*k,step=last["step"]+15*k)
            if j.step(state_from_dict(q)): break
    r=j.result();r=r.get("result",r)
    print(f"{name:34s} success={r['success']} end={r['end_reason']} t={r['end_t']} progress={r['progress']} ok={[s['id'] for s in r['checkpoints'] if s['ok_at_end'] and s['id'].startswith('placed')]} tags={r['failure_tags']}",flush=True)
def after(t,obj,d,quat=None):
    return lambda r: shift(r["objects"][obj],d,quat) if r["t"]>t else None
run("control (no edit)")
run("cup on counter, not in tray",after(32.5,"SmallWhiteCup",[-.381,-.12,-.01]))
run("water on the tray side (on tray)",after(72.5,"MineralWater",[.36,.06,.01]))
run("water between, wrong side of kettle",after(72.5,"MineralWater",[.27,-.22,0]))
run("bag one level lower",after(129,"Handbag",[0,0,-.33]))
run("bag on the bench",after(129,"Handbag",[.8,0,-.40]))
run("bag upside down",after(129,"Handbag",[0,0,0],[0,1,0,0]))
run("bag lying on its side",after(129,"Handbag",[0,0,0],[.7071,.7071,0,0]))
run("bag hanging over the edge",after(129,"Handbag",[0,.10,0]))
run("kettle pushed 4 cm",after(60,"Kettle",[0,-.04,0]))
