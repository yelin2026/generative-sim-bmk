exec(open("/tmp/hr_prev/stance.py").read().split("for L in legs:")[0])
from scipy.spatial import cKDTree
src=open("/tmp/hr_prev/route.py").read();exec(src[src.index("t=np.load"):src.index("def hgrid")])
m=(p[:,0]<-5.4)&(p[:,2]>.15)&(p[:,2]<1.95)&(p[:,1]<.3);q_=p[m];vx=np.unique((q_/.015).astype(int),axis=0)*.015+.0075;KD=cKDTree(vx);print("pts",len(vx),flush=True)
LK=[("right_arm_link3",(0,0,0),.07),("right_arm_link4",(0,0,0),.07),("right_arm_link5",(0,0,0),.06),("right_arm_link6",(0,0,0),.06),("right_arm_link7",(-.0295,0,-.10),.075),("right_arm_link7",(-.0295,0,-.17),.06)]
def arm(q):
  ch=rob.sv.ch;o=[];r=[]
  P_=[(ch.link_pose(q,l)@np.array([*k,1]))[:3] for l,k,_ in LK]
  for i,(a,(_,_,ra)) in enumerate(zip(P_,LK)):
    o.append(a);r.append(ra)
    if i<3:
      for u in (.33,.67): o.append(a+(P_[i+1]-a)*u);r.append(.06)
  return np.array(o),np.array(r)
bg=np.array([[x,y,z] for x in np.linspace(-.117,.117,5) for y in (-.05,.05) for z in np.linspace(-.115,.06,4)])

import multiprocessing as mp
leg0=legs[2]
from bmk_robot_galaxea_r1pro import r1pro_reach as RR
rob.sv=RR.Solver(rob.urdf)
def ready(i):
  g=np.random.default_rng(i);lim=None
  seed=dict(rob.q_rest)
  seed.update(dict(zip(rob.torso,[g.uniform(0,.9),g.uniform(-1.4,.3),g.uniform(-.9,.3),0.])))
  seed.update(dict(zip(rob.arm,[g.uniform(-2.5,.5),g.uniform(-2.9,0),g.uniform(-1.8,1.8),g.uniform(-2.1,-.6),g.uniform(-1.5,1.5),g.uniform(-.9,.9),g.uniform(-1.5,1.5)])))
  q,pe,re=rob.ik("power",C.tool(C.READY,C.down(C.JAW0)),seed,n_seeds=1)
  if pe<.004 and re<1.5 and rob.self_near(q)<1e-3: return {k:float(q[k]) for k in rob.arm+rob.torso}
def ev(job):
  yd,f,l,px,py,byaw,q0=job;a=math.radians(yd);x=px-(f*math.cos(a)-l*math.sin(a));y=py-(f*math.sin(a)+l*math.cos(a));cb=clear(x,y,a)
  if cb<.06: return None
  q0=dict(rob.q_rest,**q0);out=None
  for sg in (0,1):
    leg=dict(leg0,grasp_stance=[-1.15,-.70,0],place_stance=[x,y,yd],carry=[f,l,1.15],place=dict(xyz=[px,py,.82+.1238],yaw_deg=byaw));tr=[];old=C.Path.line
    def rec(self,T1,name=""):
      r=old(self,T1,name);k=name.split(":")[1]
      if k in ("over","set_down","up"): tr.extend([(k,q) for q in r[0][::4]+[r[0][-1]]])
      if k=="carry": tr.append((k,r[0][-1]))
      return r
    C.Path.line=rec
    try: r=C.dry_run(rob,{"legs":[leg]},[sg],q0)
    finally: C.Path.line=old
    if not r["ok"]: continue
    Tb=C.planar(x,y,yd);mc=9;w=""
    for n,q in tr:
      o,ra=arm(dict(rob.q_rest,**q));W_=o@Tb[:3,:3].T+Tb[:3,3];d=KD.query(W_)[0]-ra;k=d.argmin()
      if d[k]<mc: mc=d[k];w=(n,int(k),W_[k].round(2).tolist())
    if out is None or mc>out[0]: out=(round(float(mc),3),round(cb,3),sg,yd,f,l,px,py,byaw,round(x,3),round(y,3),w,r["jump"],{k:round(v,4) for k,v in q0.items() if k in rob.arm+rob.torso})
  return out
if __name__=="__main__":
  with mp.Pool(40) as P:
    R=[q for q in P.map(ready,range(600)) if q];U=[]
    for q in R:
      v=np.array([q[k] for k in rob.arm]);
      if all(np.abs(v-w).max()>.15 for w in U): U.append(v)
    keep=[q for q in R if any(np.abs(np.array([q[k] for k in rob.arm])-w).max()<1e-9 for w in U)];print("ready",len(R),"distinct",len(keep),flush=True)
    keep=keep[:70]
    J=[(yd,f,l,px,py,by,q) for q in keep for yd in (255,270,285) for f in (.57,.68) for l in (-.35,-.2,-.05) for px,py,by in ((-6.31,-1.86,0),(-6.31,-1.90,90),(-6.28,-1.90,90))]
    print("jobs",len(J),flush=True);res=[r for r in P.imap_unordered(ev,J,chunksize=8) if r]
  res.sort(key=lambda r:-min(r[0],r[1]));print(len(res))
  for r in res[:10]: print(r)
  json.dump(res[:60],open("/tmp/hr_prev/bagst2.json","w"))
