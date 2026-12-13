import json, math, numpy as np
from pxr import Usd, UsdGeom, Gf
P="/geniesim_assets/bmkgen_out/20261211_bim/bim2_l1/artifacts/s2_scene"
meta=json.load(open(P+"/scene_meta.json"))
st=Usd.Stage.Open((meta["collision_usd"] or meta["scene_usd"]).replace("/home/yelin/codes/genie_sim_assets","/geniesim_assets"))
sx,sy,syaw=-5.6958,-0.3216,math.radians(99.53)
c,si=math.cos(syaw),math.sin(syaw)
def stance(x,y): dx,dy=x-sx,y-sy; return (c*dx+si*dy, -si*dx+c*dy)
pts=[]
for pr in st.Traverse():
    if not pr.IsA(UsdGeom.Mesh): continue
    m=UsdGeom.Mesh(pr); P_=m.GetPointsAttr().Get()
    if not P_: continue
    M=UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(0)
    a=np.array([[p[0],p[1],p[2]] for p in P_]);
    a=np.array([list(M.Transform(Gf.Vec3d(*p)))for p in a])
    sel=(a[:,2]>0.45)&(a[:,2]<0.762)
    if not sel.any(): continue
    b=a[sel]
    f,l=np.array([stance(x,y) for x,y in b[:,:2]]).T
    k=(abs(l)<0.25)&(f>0.30)&(f<0.75)
    if k.any():
        pts.append((pr.GetPath().pathString, len(b[k]), round(f[k].min(),3), round(f[k].max(),3), round(b[k][:,2].min(),3), round(b[k][:,2].max(),3)))
for p in sorted(pts,key=lambda t:-t[1])[:12]: print(p)
print("total prims with points in the gap:",len(pts))
