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
legs=json.load(open("/tmp/hr_prev/legs2.json"))
# still objects as boxes (bag, bottle, kettle, tray)
OB={"handbag":boxp(-.40,-.90,.876,.234,.10,.247),"mineral_water":boxp(-.454,-1.167,.866,.066,.066,.229),"small_white_cup":boxp(-.615,-1.09,.783,.11,.087,.062)}
FIX=np.concatenate([boxp(-3.5165,-1.6492,1.0,.164,.26,.193),boxp(-3.286,-1.60,.914,.255,.329,.018),boxp(-.17,-1.22,.817,.157,.117,.129)])
mesh0=json.load(open("/tmp/hr_prev/mesh.json"));Q=[r[5] for r in mesh0[:2]]+[{k:float(v) for k,v in q.items() if k in rob.arm+rob.torso} for q in C.ready_q(rob)]
print("postures",len(Q))
done={}
for li,L in enumerate(legs):
  best=None
  still=np.concatenate([vx,FIX]+[v for k,v in OB.items() if k not in [a["obj"] for a in legs[:li+1]]]);KD=cKDTree(still)
  for qi,q0 in enumerate(Q):
   for sg in (0,1):
    tr=[];old=C.Path.line
    def rec(self,T1,name=""):
      a=old(self,T1,name);k=name.split(":")[1];st="G" if k in("turn","above","down","lift") or (k=="carry") else "P"
      tr.extend([(k,st,q) for q in a[0][::6]+[a[0][-1]]]);return a
    C.Path.line=rec;r=C.dry_run(rob,{"legs":[L]},[sg],dict(rob.q_rest,**q0));C.Path.line=old
    if not r["ok"]: continue
    m={"arm":(9,),"hand":(9,)}
    for k,st,q in tr:
      Tb=C.planar(*(L["grasp_stance"] if st=="G" else L["place_stance"]))
      for n,T in links(dict(rob.q_rest,**q)).items():
        if n in("torso_link1",): continue
        T=Tb@T;PP=G[n]@T[:3,:3].T+T[:3,3];d=KD.query(PP)[0];i=d.argmin();c="hand" if "gripper" in n else "arm"
        if d[i]<m[c][0]: m[c]=(round(float(d[i]),3),k,st,n,PP[i].round(2).tolist())
    key=-min(m["arm"][0],.10)-.5*min(m["hand"][0],.03)
    if best is None or key<best[0]: best=(key,qi,sg,m,r)
  print(L["obj"],best,flush=True)
  if best: L["q_ready"]=Q[best[1]];L["sign"]=best[2]
json.dump(legs,open("/tmp/hr_prev/legs3.json","w"),indent=1)
