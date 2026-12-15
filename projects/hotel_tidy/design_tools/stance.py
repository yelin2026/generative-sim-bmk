# per-leg stance search with the chain's own path (base stands clear of everything, whole tool path solved)
import sys,math,json,time,numpy as np,itertools
R="/home/yelin/codes/create_bmk_wt/hotel_tidy";sys.path[:0]=[R,R+"/robots/galaxea_r1pro"]
from bmk_robot_galaxea_r1pro import r1pro as R1
from bmk_robot_galaxea_r1pro import oracle_server as OS, oracle_chain as C
import os
os.environ["ASSETS_ROOT"]="/home/yelin/codes/genie_sim_assets"
R1.set_ee("gripper");rob=OS.Robot();rob.chain("power")
src=open("/tmp/hr_prev/st10.py").read();i=src.index("iy,ix=");j=src.index("import os\nR5");pre="import math,numpy as np\nO=np.load('/tmp/hr_prev/O.npy').copy();x0,y0,s=-9.6,-2.4,.02\n"
ns={};exec(pre+src[i:j],ns);clear=ns["clear"];conn=ns["conn"];R5=conn(.05);x0,y0,s=-9.6,-2.4,.02
legs=json.load(open("/tmp/hr_prev/legs.json"))
def cands(p,yaws,fw,la,mc=.06):
  o=[]
  for yd in yaws:
    a=math.radians(yd)
    for f in fw:
      for l in la:
        x=p[0]-(f*math.cos(a)-l*math.sin(a));y=p[1]-(f*math.sin(a)+l*math.cos(a))
        if not R5[(yd//15)%24,int((y-y0)/s),int((x-x0)/s)]: continue
        c=clear(x,y,a)
        if c>=mc: o.append((c,round(x,3),round(y,3),yd,f,l))
  return o
for L in legs:
  g=(C.planar(*L["start_xyz"][:2],L["start_yaw_deg"],L["start_xyz"][2])@np.array([*L["grasp"]["pos"],1]))[:3];pl=L["place"]["xyz"]
  A=cands(g,L["gyaws"],np.arange(.5,.86,.05),np.arange(-.40,.06,.05));B=cands(pl,L["pyaws"],L.get("pf") or np.arange(.5,.86,.05),L.get("pl") or np.arange(-.40,.06,.05))
  key=lambda c:-min(c[0],.15)+abs(c[5]+.2)*.2+abs(c[4]-.62)*.2
  A.sort(key=key);B.sort(key=key);print(L["obj"],"grasp cands",len(A),"place cands",len(B),flush=True)
  got=[];t=time.time();qs=C.ready_q(rob);print("  ready",len(qs),flush=True)
  for (a,b) in sorted(itertools.product(A[:14],B[:14]),key=lambda z:key(z[0])+key(z[1]))[:40]:
    leg=dict(L,grasp_stance=list(a[1:4]),place_stance=list(b[1:4]))
    best=None
    for sg in (0,1):
      for q in qs[:4]:
        r=C.dry_run(rob,{"legs":[leg]},[sg],q);k=(not r["ok"],r["worst"]+.1*r["jump"])
        if best is None or k<best[0]: best=(k,r,sg)
        if r["ok"]: break
      if best[1]["ok"]: break
    if best[1]["ok"]: got.append((a,b,best));print("  OK g",[round(float(v),3) for v in a],"p",[round(float(v),3) for v in b],"sign",best[2],best[1],flush=True)
    if len(got)>=4: break
  if not got: print("  none; last best",best,flush=True)
  print("  %.0fs, ready postures %d"%(time.time()-t,len(qs)),flush=True)
