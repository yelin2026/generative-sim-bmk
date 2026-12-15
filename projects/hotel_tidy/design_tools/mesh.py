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
R=json.load(open("/tmp/hr_prev/bagst2.json"));seen={}
def links(q):
  o={}
  for n in G:
    try: o[n]=rob.sv.ch.link_pose(q,n)
    except Exception: pass
  return o
res=[]
for r in R:
  cs,cb,sg,yd,f,l,px,py,by,x,y,w,j,q0=r
  key=(yd,f,l,px,by);seen[key]=seen.get(key,0)+1
  if seen[key]>3: continue
  leg=dict(legs[2],grasp_stance=[-1.15,-.70,0],place_stance=[x,y,yd],carry=[f,l,1.15],place=dict(xyz=[px,py,.82+.1238],yaw_deg=by));tr=[];old=C.Path.line
  def rec(self,T1,name=""):
    a=old(self,T1,name);k=name.split(":")[1]
    if k in("over","set_down","up"): tr.extend([(k,q) for q in a[0][::5]+[a[0][-1]]])
    if k=="carry": tr.append((k,a[0][-1]))
    return a
  C.Path.line=rec;C.dry_run(rob,{"legs":[leg]},[sg],dict(rob.q_rest,**q0));C.Path.line=old
  Tb=C.planar(x,y,yd);m=(9,)
  for k,q in tr:
    for n,T in links(dict(rob.q_rest,**q)).items():
      T=Tb@T;P=G[n]@T[:3,:3].T+T[:3,3];d=KD.query(P)[0];i=d.argmin()
      if d[i]<m[0]: m=(round(float(d[i]),3),k,n,P[i].round(2).tolist())
  res.append((m[0],cb,key,m,[round(v,3) for v in (x,y)],q0));
res.sort(key=lambda r:-min(r[0],r[1]))
for r in res[:14]: print(r[:5])
print(res[0][5]);json.dump(res,open("/tmp/hr_prev/mesh.json","w"))
