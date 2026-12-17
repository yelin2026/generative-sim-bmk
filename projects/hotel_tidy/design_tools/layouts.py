# routes for the two new layouts of the medium tier (base frame of every grasp / placement as in L0)
import sys,json,math;sys.argv=["x"]
exec(open("/tmp/hr_prev/route.py").read().split('if __name__')[0])
import numpy as np
def st(p,yaw,f,l):
  a=math.radians(yaw);return [round(p[0]-(f*math.cos(a)-l*math.sin(a)),3),round(p[1]-(f*math.sin(a)+l*math.cos(a)),3),yaw%360]
def rel(p,s):
  a=math.radians(s[2]);dx,dy=p[0]-s[0],p[1]-s[1];return dx*math.cos(a)+dy*math.sin(a),-dx*math.sin(a)+dy*math.cos(a)
fw=rel((-.454,-1.167),(-1.078,-.793,345));fb=rel((-.4,-.9),(-1.15,-.7,0));print("rel water",fw,"bag",fb)
PW,PB=[-3.467,-1.0,270],[-6.118,-1.153,285]
V={"L1":dict(start=[-2.31,-.83,0],w=(-.43,-.885),wy=0,b=(-.42,-1.165),by=345,ket=(-3.5165,-1.6492)),
   "L2":dict(start=[-2.0,-.87,340],w=(-.50,-1.06),wy=350,b=(-.36,-.87),by=10,ket=(-3.30,-1.65))}
old=scrub;out={}
for n,v in V.items():
  def scrub(H,z0,k=v["ket"]):
    def box(cx,cy,hx,hy,val): H[int((cy-hy-y0)/s):int((cy+hy-y0)/s)+1,int((cx-hx-x0)/s):int((cx+hx-x0)/s)+1]=val
    for cx,cy,hx,hy in ((-.454,-1.167,.05,.05),(-.29,-1.10,.11,.10),(-3.4665,-1.6492,.10,.17)): box(cx,cy,hx,hy,0)
    if z0<1.098: box(k[0],k[1],.083,.152,1)
    return H
  F.clear();EL=(G_(1.15),.20,.45,-.50,-.08)
  LAY={"free":[EL,(G_(1.10),.42,.60,-.34,-.16)],"water":[EL,(G_(.93),.44,.56,-.31,-.19),(G_(1.10),.42,.60,-.34,-.16)],"bag":[EL,(G_(.88),.38,.66,-.39,-.21)]}
  gw,gb=st(v["w"],v["wy"],*fw),st(v["b"],v["by"],*fb);r={"grasp":[gw,gb]};cur=v["start"]
  print(n,"stances",gw,gb,"levels start",level("free",cur),"gw",level("free",gw),"gb",level("free",gb),flush=True)
  for kind,G,Pl in (("water",gw,PW),("bag",gb,PB)):
    a=plan("free",cur,G);b=plan(kind,G,Pl);print("  ",kind,"to grasp",a,"\n     to place",b,flush=True);r[kind]=[a and a[0],b and b[0]];cur=Pl
  out[n]=r
json.dump(out,open("/tmp/hr_prev/lay_routes.json","w"),indent=1)
