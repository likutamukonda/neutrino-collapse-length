"""Referee's check of the endless lines: other cells than the paper (single places near the ends, hat-shaped charges up to the length L).

    python3 checks/endless.py          coarse cells, lengths 100 to 1e10 blurs
    python3 checks/endless.py fine     fine cells at 1e8 blurs (two minutes)

Every value is a lower limit and rises as the cells get finer.
"""
import numpy as np, sys
def U(r):
    r=np.abs(r); return np.where(r<2,1.2-r**2/2+3*r**3/16-r**5/160,1/np.maximum(r,1e-300))
def V(r): return 1/np.abs(r)
# second antiderivative F2''=U (even), fourth F4''''=U, exact pieces by integrating the polynomial / 1/r, matched at r=2
c2=(.6,-1/24,3/320,-1/6720); 
def poly4(r): return 1.2*r**4/24 - r**6/720 + 3/16*r**7*6/5040 - r**9/160*120/362880
def p2(r): return .6*r**2-r**4/24+3*r**5/320-r**7/6720
def p2d(r): return 1.2*r-r**3/6+3*r**4/64-r**6/960
def p4d(r): return 1.2*r**3/6-r**5/120+3/16*r**6*6/720-r**8/160*120/40320
A1=p2d(2.)-np.log(2.); A0=p2(2.)-(2*np.log(2.)-2)-2*A1
# outside: F2=r ln r - r + A1 r + A0 ; F4 = r^3 ln r/6 - 11 r^3/36 ... integrate twice: r ln r -> r^3 ln r/6-5r^3/36 ; -r -> -r^3/6
def o4(r,B1=0,B0=0): return r**3*np.log(r)/6-5*r**3/36-r**3/6+A1*r**3/6+A0*r**2/2+B1*r+B0
def o4d(r): return r**2*np.log(r)/2+r**2/6-5*r**2/12-r**2/2+A1*r**2/2+A0*r
B1=p4d(2.)-o4d(2.); B0=poly4(2.)-o4(2.)-2*B1
def F2(r):
    r=np.abs(r); s=np.maximum(r,1.); return np.where(r<2,p2(r),s*np.log(s)-s+A1*s+A0)
def F4(r):
    r=np.abs(r); s=np.maximum(r,1.); return np.where(r<2,poly4(r),o4(s,B1,B0))
def ddq(P,x,y):
    return P(x[:,None]-y[None])
xg,wg=np.polynomial.legendre.leggauss(6)
class Hats:
    def __init__(s,g):
        s.g=g; s.l=g[:-2]; s.c=g[1:-1]; s.r=g[2:]; s.n=len(s.c)
        s.k=np.stack([s.l,s.c,s.r],1); a=1/(s.c-s.l); b=1/(s.r-s.c); s.co=np.stack([a,-a-b,b],1)
        # quadrature: two panels
        X=[];W=[]
        for lo,hi,up in ((s.l,s.c,1),(s.c,s.r,0)):
            h=(hi-lo)/2; x=(lo+hi)[:,None]/2+h[:,None]*xg; t=(x-lo[:,None])/(hi-lo)[:,None]; X.append(x); W.append(h[:,None]*wg*(t if up else 1-t))
        s.X=np.concatenate(X,1); s.W=np.concatenate(W,1); s.q=(s.r-s.l)/2
def hh(P,h):    # hats x hats same line
    n=h.n; K=P(h.X.reshape(-1)[:,None]-h.X.reshape(-1)[None]).reshape(n,12,n,12); G=np.einsum('ia,iajb,jb->ij',h.W,K,h.W)
    D=F4(h.k[:,:,None,None]-h.k[None,None]); E=np.einsum('ia,iajb,jb->ij',h.co,D,h.co)
    w=(h.r-h.l)/2; mid=np.abs(h.c[:,None]-h.c[None]); wm=np.maximum(w[:,None],w[None])
    return np.where((mid>5*wm)|(wm<.12),G,E)
def ph(pts,h):
    K=U(pts[:,None,None]-h.X[None]); G=np.einsum('pja,ja->pj',K,h.W)
    E=np.einsum('pja,ja->pj',F2(pts[:,None,None]-h.k[None]),h.co); w=(h.r-h.l)/2
    return np.where((np.abs(pts[:,None]-h.c[None])>5*w[None])|(w[None]<.12),G,E)
def strength(d,pts,h,P,cache={}):
    key=(len(pts),h.n,h.g[-1],pts[1],pts[-1])
    q=np.concatenate([np.ones(len(pts)),h.q]); sc=np.concatenate([np.ones(len(pts)),1/np.sqrt(h.q)])
    if key not in cache:
        S=np.block([[U(pts[:,None]-pts[None]),ph(pts,h)],[ph(pts,h).T,hh(U,h)]])
        S=sc[:,None]*S*sc; Q=np.linalg.svd((sc*q)[None])[2][1:].T
        ev,R=np.linalg.eigh(Q.T@S@Q); k=ev>1e-11*ev[-1]; cache[key]=(sc[:,None]*(Q@R[:,k]/np.sqrt(ev[k])),ev[0])
    T,_=cache[key]
    X=np.concatenate([pts,h.X.reshape(-1)]); Wt=np.zeros((len(sc),len(X))); 
    Wt[np.arange(len(pts)),np.arange(len(pts))]=1
    for i in range(h.n): Wt[len(pts)+i,len(pts)+12*i:len(pts)+12*i+12]=h.W[i]
    Z=d+X[:,None]+X[None]; WT=Wt.T@T
    return np.linalg.svd(WT.T@(U(Z)-1j*P(Z))@WT,compute_uv=False)[0]
def limit(L,P,grow=1.09,h0=.12,dense=.12,eps=.004,lo=1.4,hi=2.4,steps=17):
    g=[0.];s=h0
    while g[-1]<L: g.append(g[-1]+s); s=s*grow if g[-1]>1.5 else s
    h=Hats(np.array(g)); pts=np.concatenate([[0,eps],np.arange(1,int(2.4/dense)+1)*dense])
    for _ in range(steps):
        m=(lo+hi)/2; lo,hi=(m,hi) if strength(m,pts,h,P)>1 else (lo,m)
    return lo
if __name__=="__main__":
    # check of F2, F4 by differences
    e=1e-3
    for r in (.7,1.9999,2.5,7.): print("F2'' - U",(F2(r+e)-2*F2(r)+F2(r-e))/e**2-U(r)," F4''-F2",(F4(r+e)-2*F4(r)+F4(r-e))/e**2-F2(r))
    if "fine" in sys.argv:
        for name,P in (("plain",V),("blurred",U)): print(name,"length 1e8, fine cells",round(limit(1e8,P,1.05,.05,.05,.0005,lo=1.78,hi=1.86,steps=12),5),flush=True)
    else:
        for name,P in (("plain",V),("blurred",U)):
            for L in (1e2,1e3,1e4,1e6,1e8,1e10): print(name,"length %.0e"%L,round(limit(L,P,1.16,.2,.2,.01),5),flush=True)
