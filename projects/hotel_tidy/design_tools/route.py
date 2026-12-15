import json,math,sys,numpy as np
from scipy.signal import fftconvolve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
t=np.load("/tmp/hr_prev/tris.npz")["t"];O=np.load("/tmp/hr_prev/O.npy");x0,y0,s=-9.6,-2.4,.02
a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2;rng=np.random.default_rng(0)
n=np.maximum(1,np.ceil(a/8e-5)).astype(int).clip(1,400000);i=np.repeat(np.arange(len(t)),n);r1=np.sqrt(rng.random(len(i)));r2=rng.random(len(i))
p=(1-r1)[:,None]*t[i,0]+(r1*(1-r2))[:,None]*t[i,1]+(r1*r2)[:,None]*t[i,2]
def hgrid(lo,hi):
  q=p[(p[:,2]>lo)&(p[:,2]<hi)&(p[:,0]>x0)&(p[:,0]<1.28)&(p[:,1]>y0)&(p[:,1]<2.28)]
  H=np.zeros_like(O,bool);H[((q[:,1]-y0)/s).astype(int),((q[:,0]-x0)/s).astype(int)]=1;return H
def scrub(H,z0):
  def box(cx,cy,hx,hy,v): H[int((cy-hy-y0)/s):int((cy+hy-y0)/s)+1,int((cx-hx-x0)/s):int((cx+hx-x0)/s)+1]=v
  for cx,cy,hx,hy in ((-.454,-1.167,.05,.05),(-.29,-1.10,.11,.10),(-3.4665,-1.6492,.10,.17)): box(cx,cy,hx,hy,0)
  if z0<1.098: box(-3.5165,-1.6492,.083,.152,1)       # kettle at its new spot
  return H
def G_(lo): return scrub(hgrid(lo,1.7),lo)
EL=(G_(1.15),.20,.45,-.50,-.08)                        # forearm + elbow
# gripper + held object at the carry point: [height from, fwd, fwd, lat, lat]
LAY={"free":[EL,(G_(1.10),.42,.60,-.34,-.16)],"cup":[EL,(G_(1.12),.40,.62,-.36,-.14)],"water":[EL,(G_(.93),.44,.56,-.31,-.19),(G_(1.10),.42,.60,-.34,-.16)],"bag":[EL,(G_(.88),.38,.66,-.39,-.21)]}
NY=72
def field(kind,m,ma):
  fr=[]
  g=np.arange(-50,51)*s;X,Y=np.meshgrid(g,g)
  for k in range(NY):
    A=2*np.pi*k/NY;c,q=np.cos(A),np.sin(A);u=X*c+Y*q;v=-X*q+Y*c
    B=((u<=.235+m)&(u>=-.397-m)&(abs(v)<=.337+m)).astype(float)
    f=fftconvolve(O.astype(float),B[::-1,::-1],mode="same")<.5
    for H,u0,u1,v0,v1 in LAY[kind]:
      R=((u<=u1+ma)&(u>=u0-ma)&(v>=v0-ma)&(v<=v1+ma)).astype(float)
      f&=fftconvolve(H.astype(float),R[::-1,::-1],mode="same")<.5
    fr.append(f)
  return np.stack(fr)
F={}
def lv(kind):
  if kind not in F: F[kind]=[field(kind,m,ma) for m,ma in ((.03,.02),(.06,.04),(.10,.06),(.15,.08))]
  return F[kind]
def idx(q): return int(round(q[2]/360*NY))%NY,int((q[1]-y0)/s),int((q[0]-x0)/s)
def level(kind,q):
  k,j,i=idx(q);return sum(bool(f[k,j,i]) for f in lv(kind))
def plan(kind,A,B):
  L=lv(kind);ST=2;sub=[f[:,::ST,::ST] for f in L];fr=sub[0].copy();cost=np.where(sub[3],1.,np.where(sub[2],1.5,np.where(sub[1],3.,8.)))
  K,J,I=fr.shape;ia,ib=idx(A),idx(B);na=(ia[0],round(ia[1]/ST),round(ia[2]/ST));nb=(ib[0],round(ib[1]/ST),round(ib[2]/ST))
  for q in (na,nb):
    fr[q]=True
    if not sub[0][q]: print("   end not free at 3 cm",q)
  id_=np.arange(K*J*I).reshape(K,J,I);R,C,V=[],[],[]
  for dk,dj,di,w in [(0,0,1,.04),(0,1,0,.04),(0,1,1,.0566),(0,1,-1,.0566),(1,0,0,.045)]:
    a_=id_;b_=np.roll(id_,(-dk,-dj,-di),(0,1,2));ok=fr&np.roll(fr,(-dk,-dj,-di),(0,1,2))
    if dj: ok[:,-1,:]=False
    if di>0: ok[:,:,-1]=False
    if di<0: ok[:,:,0]=False
    c_=w*(cost+np.roll(cost,(-dk,-dj,-di),(0,1,2)))/2
    R.append(a_[ok]);C.append(b_[ok]);V.append(c_[ok])
  G=coo_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(C))),shape=(K*J*I,)*2).tocsr()
  d,pr=dijkstra(G,directed=False,indices=id_[na],return_predecessors=True)
  if not np.isfinite(d[id_[nb]]): return None
  P=[];u=id_[nb]
  while u!=-9999: P.append(u);u=pr[u]
  P=[np.unravel_index(u,fr.shape) for u in P[::-1]]
  W=[[x0+(i*ST+.5)*s,y0+(j*ST+.5)*s,k*360/NY] for k,j,i in P];W[0]=list(A);W[-1]=list(B)
  for i in range(1,len(W)): W[i][2]=W[i-1][2]+((W[i][2]-W[i-1][2]+180)%360-180)
  def seg(a,b):
    n_=max(2,int(max(math.hypot(b[0]-a[0],b[1]-a[1])/.02,abs(b[2]-a[2])/2.5)));return min(level(kind,[a[j]+(b[j]-a[j])*u/n_ for j in range(3)]) for u in range(n_+1))
  out=[W[0]];i=0
  while i<len(W)-1:
    base=min(level(kind,W[j]) for j in range(i,min(len(W),i+2)))
    best=i+1
    for j in range(len(W)-1,i,-1):
      m=min(level(kind,q) for q in W[i:j+1])
      if seg(W[i],W[j])>=max(1,m): best=j;break
    out.append(W[best]);i=best
  return [[round(float(v),3) for v in q] for q in out],[seg(a,b) for a,b in zip(out,out[1:])]
if __name__=="__main__":
  S0=[-2.0,-.95,0]
  st=json.load(open(sys.argv[1]));cur=S0;res={}
  for n,kind,G,Pl in st:
    r=plan("free",cur,G);print(n,"to grasp",r,"levels at ends",level("free",cur),level("free",G),flush=True)
    r2=plan(kind,G,Pl);print(n,"to place",r2,"end level",level(kind,Pl),flush=True)
    res[n]=dict(grasp_route=r and r[0],place_route=r2 and r2[0]);cur=Pl
  json.dump(res,open("/tmp/hr_prev/routes.json","w"),indent=1)
