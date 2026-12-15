exec(open("/tmp/hr_prev/bagst2.py").read().split("import multiprocessing")[0])
from bmk_robot_galaxea_r1pro import r1pro_reach as RR
rob.sv=RR.Solver(rob.urdf)
from pxr import Usd,UsdGeom,UsdPhysics
s=Usd.Stage.Open("/home/yelin/codes/genie_sim_assets/robot/galaxea_r1pro/r1pro_gripper.usda");XC=UsdGeom.XformCache();G={}
import re
for q in Usd.PrimRange(s.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
  if not q.IsA(UsdGeom.Mesh): continue
  b=q
  while b and not b.HasAPI(UsdPhysics.RigidBodyAPI): b=b.GetParent()
  if not b: continue
  n=b.GetName()
  if not re.match(r"right_arm|right_gripper|torso",n): continue
  P=np.array(UsdGeom.Mesh(q).GetPointsAttr().Get() or [],float)
  if not len(P): continue
  M=np.array(XC.GetLocalToWorldTransform(q))@np.linalg.inv(np.array(XC.GetLocalToWorldTransform(b)));P=P@M[:3,:3]+M[3,:3]
  G.setdefault(n,[]).append(P[np.random.default_rng(0).permutation(len(P))[:1500]])
G={k:np.concatenate(v) for k,v in G.items()};print({k:(v.min(0).round(2).tolist(),v.max(0).round(2).tolist()) for k,v in G.items()})
def links(q):
  o={}
  for n in G:
    try: o[n]=rob.sv.ch.link_pose(q,n)
    except Exception: pass
  return o

P_=p[(p[:,2]>.15)&(p[:,2]<1.95)&(p[:,1]<1.2)]
# movable things of the original scene: bottle, tissue box, tray (table), kettle
for cx,cy,hx,hy,z in ((-.454,-1.167,.05,.05,.757),(-.29,-1.10,.11,.10,.757),(-.342,-1.098,.18,.14,.757),(-3.4665,-1.6492,.10,.17,.91)):
  P_=P_[~((abs(P_[:,0]-cx)<hx)&(abs(P_[:,1]-cy)<hy)&(P_[:,2]>z))]
vx=np.unique((P_/.015).astype(int),axis=0)*.015
def boxp(cx,cy,cz,sx,sy,sz):
  g=lambda a:np.linspace(-a/2,a/2,max(2,int(a/.015)));return np.stack(np.meshgrid(g(sx),g(sy),g(sz)),-1).reshape(-1,3)+[cx,cy,cz]
legs=json.load(open("/tmp/hr_prev/legs3.json"))
# still objects as boxes (bag, bottle, kettle, tray)
OB={"handbag":boxp(-.40,-.90,.876,.234,.10,.247),"mineral_water":boxp(-.454,-1.167,.866,.066,.066,.229),"small_white_cup":boxp(-.615,-1.09,.783,.11,.087,.062)}
FIX=np.concatenate([boxp(-3.5165,-1.6492,1.0,.164,.26,.193),boxp(-3.286,-1.60,.914,.255,.329,.018),boxp(-.17,-1.22,.817,.157,.117,.129)])
mesh0=json.load(open("/tmp/hr_prev/mesh.json"));Q=[r[5] for r in mesh0[:2]]+[{k:float(v) for k,v in q.items() if k in rob.arm+rob.torso} for q in C.ready_q(rob)]
print("postures",len(Q))

RT=json.load(open("/tmp/hr_prev/routes.json"));names=["cup","water","bag"]
for n in ("base_link",):
  pass
obj={"small_white_cup":boxp(0,.041,-.026-.0,.11,.087,.062),"mineral_water":boxp(0,0,-.213+.1143,.066,.066,.229),"handbag":boxp(0,0,-.102,.234,.10,.247)}
for li,(L,nm) in enumerate(zip(legs,names)):
  gone=[a["obj"] for a in legs[:li+1]];still=np.concatenate([vx,FIX]+[v for k,v in OB.items() if k not in gone]);KD=cKDTree(still)
  q0=dict(rob.q_rest,**L["q_ready"]);P=C.Path(rob,q0,C.tool(C.READY,C.down(C.JAW0)));Tb=C.planar(*L["grasp_stance"]);To=C.planar(*L["start_xyz"][:2],L["start_yaw_deg"],L["start_xyz"][2])
  Tg=C.grasp_tool(L,To,Tb,L["sign"]);P.line(C.tool(C.READY,Tg[:3,:3]));P.line(C.with_z(Tg,max(1.15,Tg[2,3]+.1)));P.line(Tg);Tp=C.place_tool(L,np.linalg.inv(Tb)@To,Tg,C.planar(*L["place_stance"]))
  P.line(C.with_z(Tg,L["carry"][2]));P.line(C.tool(L["carry"],Tp[:3,:3]));qc=dict(rob.q_rest,**P.q);Tho=np.linalg.inv(Tg)@np.linalg.inv(Tb)@To
  Tc=P.T@Tho;ob=OB[L["obj"]]-L["start_xyz"]
  if L["obj"]=="handbag": pass
  for key,q,held in (("grasp_route",q0,False),("place_route",qc,True)):
    if not RT[nm][key]: print(nm,key,"none");continue
    lk=links(q);B=np.concatenate([G[n]@T[:3,:3].T+T[:3,3] for n,T in lk.items() if n!="torso_link1"]);K=len(B)
    if held: B=np.concatenate([B,ob@Tc[:3,:3].T+Tc[:3,3]])
    W=RT[nm][key];m=(9,);mo=(9,);mb=9
    if not held and li: 
      # previous object stays behind; kd already without it (placed), fine
      pass
    for a,b in zip(W,W[1:]):
      n_=max(2,int(max(math.hypot(b[0]-a[0],b[1]-a[1])/.03,abs(b[2]-a[2])/3)))
      for u in range(n_+1):
        c=[a[j]+(b[j]-a[j])*u/n_ for j in range(3)];T=C.planar(*c);d=KD.query(B@T[:3,:3].T+T[:3,3])[0];i=d[:K].argmin()
        if d[i]<m[0]: m=(round(float(d[i]),3),[round(v,2) for v in c])
        if held and d[K:].min()<mo[0]: mo=(round(float(d[K:].min()),3),[round(v,2) for v in c])
        mb=min(mb,clear(c[0],c[1],math.radians(c[2])))
    print(nm,key,"arm",m,"object",mo,"body %.3f"%mb,flush=True)
