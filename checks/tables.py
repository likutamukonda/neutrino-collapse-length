"""Referee's check of the tables and of Section 7 by other means than the paper's program.

    python3 checks/tables.py

Energies of finite bodies by Monte Carlo over points of the bodies and of the blur balls (no Fourier integrals)."""
import numpy as np
hb,G,c,eV=1.054571817e-34,6.6743e-11,299792458.,1.602176634e-19
R0=lambda m:hb*c/(2*m*1e-3*eV)
rng=np.random.default_rng(7)
def ball(n):
    v=rng.normal(size=(n,3)); v/=np.linalg.norm(v,axis=1)[:,None]; return v*rng.random(n)[:,None]**(1/3)
def EG(M,a,R,d,n=4_000_000):
    y=a*(ball(n)-ball(n))+R*(ball(n)-ball(n))
    near=1/np.linalg.norm(y,axis=1); y[:,0]+=d; far=1/np.linalg.norm(y,axis=1)
    e=near-far; return G*M*M*e.mean(), e.std()/np.sqrt(n)/e.mean()
def U(r): r=abs(r); return 1.2-r**2/2+3*r**3/16-r**5/160 if r<2 else 1/r
print("m   R0/um  crystal s   droplet s   rel.err")
for m in (.1,.5,1,2,5,10,30,450):
    e1,s1=EG(1e-14,.88026e-6,R0(m),250e-6); md=4/3*np.pi*1e-18*1000; e2,s2=EG(md,1e-6,R0(m),1.)
    print(f"{m:5} {R0(m)*1e6:9.4g} {hb/e1:9.4g} {hb/e2:9.4g}  {s1:.1e} {s2:.1e}")
for m in (.5,5): print("pointer",m,hb/EG(1e-9,(3e-9/(4*np.pi*1000))**(1/3),R0(m),1.)[0])
u=1.66053906892e-27; yr=365.25*86400
print("cluster 5 meV yr",hb/EG(1.7e5*u,4e-9,R0(5),1.)[0]/yr, 2*hb*R0(5)**3/(G*(1.7e5*u*133e-9)**2)/yr)
def drop(R): return hb/EG(4/3*np.pi*(12.5e-6)**3*1000,12.5e-6,R,1e-4)[0]
print("water drop 25um, 100um apart: s at 1.2, 1.27, 1.35 mm:",[round(drop(R*1e-3),5) for R in (1.2,1.27,1.35)])
# graphene plate, their Gaussian blur (std R0 per axis) and the even ball
sig=2*12.011*u/(np.sqrt(3)/2*(2.46e-10)**2); L=246e-6; M=sig*L*L
def plate(R,gauss,n=4_000_000):
    y=np.zeros((n,3)); y[:,:2]=L*(rng.random((n,2))-rng.random((n,2)))
    y+= R*np.sqrt(2)*rng.normal(size=(n,3)) if gauss else R*(ball(n)-ball(n))
    near=1/np.linalg.norm(y,axis=1); y[:,0]+=4*L; e=near-1/np.linalg.norm(y,axis=1); return G*M*M*e.mean()
for f,name in ((1,"G/2"),(8*np.pi,"their factor")):
    print("plate",name,"R0=1e-7,1e-5,1e-4,2e-4 Gauss:",[round(hb/(f*plate(R,True)),5) for R in (1e-7,1e-5,1e-4,2e-4)]," ball:",[round(hb/(f*plate(R,False)),5) for R in (1e-7,1e-4,2e-4)])
# proposal of Bose and others: full 4x4 matrix built from operators, no use of the paper's formula for K
def bose(m,t=2.5,rule=True,side=False,blur=False,Mc=1e-14):
    R=R0(m); s,C=250e-6/R,450e-6/R
    if side: C=200e-6/R
    A=np.array([[0,0],[s,0]]) if not side else np.array([[0,0],[0,s]]); B=A+np.array([C,0])
    d=lambda x,y:np.linalg.norm(x-y); k=G*Mc**2/(hb*R)*t; W=U if blur else (lambda r:1/r)
    st=[(i,j) for i in range(2) for j in range(2)]; rho=np.zeros((4,4),complex)
    for p,(i,j) in enumerate(st):
        for q,(k1,l) in enumerate(st):
            pts=[(A[i],1),(B[j],1),(A[k1],-1),(B[l],-1)]
            E=.5*sum(x*y*U(d(a,b)) for a,x in pts for b,y in pts)
            rho[p,q]=.25*np.exp(k*(1j*(W(d(A[i],B[j]))-W(d(A[k1],B[l])))-(E if rule else 0)))
    r=rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4); return np.linalg.eigvalsh(r)[0]
from scipy.optimize import brentq
print("proposal without the rule: in line",bose(1,rule=False)," side by side, nearest 200 um",bose(1,rule=False,side=True))
print("border in meV: in line, after 2.5 s",brentq(bose,.3,.45),"; at short times",brentq(lambda m:bose(m,1e-3),.3,.45),
      "; side by side",brentq(lambda m:bose(m,1e-3,side=True),.2,.8),"; in line with the blurred pull",brentq(lambda m:bose(m,1e-3,blur=True),.03,.12))
print("one crystal of the proposal at 0.8485 meV settles after s:",hb/EG(1e-14,.88e-6,R0(.8485),250e-6)[0])
