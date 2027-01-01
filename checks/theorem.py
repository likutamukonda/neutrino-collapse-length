"""Referee's test of Theorem 1 against the density matrix, own code.

    python3 checks/theorem.py

  The decay rate is taken from the double integral of the
difference of the two mass distributions (sum over signed points), not from the paper's formula for K.
Also: interleaved plates (kernel -|z|) against Layton & Panella 2026, d < (1-1/sqrt2) dx."""
import numpy as np
from scipy.linalg import eigh, expm
rng=np.random.default_rng(11)
Ub=lambda r:np.where(r<2,1.2-r**2/2+3*r**3/16-r**5/160,1/np.maximum(r,1e-9)); Vn=lambda r:1/r
from scipy.special import erf
Ug=lambda r:np.where(r<1e-6,1/np.sqrt(np.pi),erf(r/2)/np.maximum(r,1e-9))
def lowest_form(A,B,U,V):
    D=lambda X,Y:np.linalg.norm(X[:,None]-Y[None],axis=2); nA,nB=len(A),len(B)
    C=-(U(D(A,B))-1j*V(D(A,B))); M=np.block([[U(D(A,A)),C],[C.conj().T,U(D(B,B))]])
    PA=np.eye(nA)-1/nA; PB=np.eye(nB)-1/nB; P=np.block([[PA,np.zeros((nA,nB))],[np.zeros((nB,nA)),PB]])
    v,Q=np.linalg.eigh(P); Q=Q[:,v>.5]; return np.linalg.eigvalsh(Q.T@M@Q)[0]
def L(A,B,mA,mB,U,V):
    """complex rate of every matrix element, from signed point masses"""
    st=[(i,j) for i in range(len(A)) for j in range(len(B))]; n=len(st); R=np.zeros((n,n),complex)
    pts=np.concatenate([A,B]); K=U(np.linalg.norm(pts[:,None]-pts[None],axis=2)); mu=np.zeros((n,len(pts)))
    for s,(i,j) in enumerate(st): mu[s,i]=mA; mu[s,len(A)+j]=mB
    E=np.array([-mA*mB*V(np.linalg.norm(A[i]-B[j])) for i,j in st])
    d=mu[:,None]-mu[None]; EG=.5*np.einsum('abi,ij,abj->ab',d,K,d)
    return -1j*(E[:,None]-E[None])-EG
def pt(r,a,b): return r.reshape(a,b,a,b).transpose(0,3,2,1).reshape(a*b,a*b)
bad=0; cnt=dict(hold=0,fail=0); wh=0; wf=-1; wm=0
while min(cnt.values())<250:
    U,V=[(Ub,Vn),(Ub,Ub),(Ug,Ug),(Ug,Vn)][rng.integers(4)]
    a,b=rng.integers(2,6,2); A=rng.normal(size=(a,3))*rng.uniform(.1,1.2); B=rng.normal(size=(b,3))*rng.uniform(.1,1.2)+[0,0,rng.uniform(.3,4)]
    lam=lowest_form(A,B,U,V)
    if abs(lam)<1e-3: continue
    k='hold' if lam>-1e-3 else 'fail'
    if cnt[k]>=250: continue
    cnt[k]+=1; mA,mB=rng.uniform(.3,3,2); G=L(A,B,mA,mB,U,V)
    def rnd(n): 
        v=rng.normal(size=n)+1j*rng.normal(size=n); return v/np.linalg.norm(v)
    low=0
    if k=='hold':
        for _ in range(4):
            p=np.kron(rnd(a),rnd(b)); r=np.outer(p,p.conj())
            for t in (.01,.3,3): low=min(low,np.linalg.eigvalsh(pt(r*np.exp(G*t),a,b))[0])
        wh=min(wh,low)
        if cnt[k]<=60:      # with local motion: random local unitaries between steps
            r=np.outer(p,p.conj())
            for _ in range(40):
                HA=rng.normal(size=(a,a))+1j*rng.normal(size=(a,a)); HB=rng.normal(size=(b,b))+1j*rng.normal(size=(b,b))
                W=np.kron(expm(-.1j*(HA+HA.conj().T)),expm(-.1j*(HB+HB.conj().T))); r=W@(r*np.exp(G*.05))@W.conj().T
                wm=min(wm,np.linalg.eigvalsh(pt(r,a,b))[0])
    else:
        r=np.ones((a*b,a*b))/(a*b); low=min(np.linalg.eigvalsh(pt(r*np.exp(G*t),a,b))[0]/t for t in (1e-3,1e-2,1e-1)); wf=max(wf,low)
print("condition holds",cnt['hold'],"cases: lowest eigenvalue",wh,"with motion",wm); print("condition fails",cnt['fail'],"cases: eigenvalue/time nearest to zero",wf)
# plates
from scipy.optimize import brentq
f=lambda d:(lambda s:2*s*s-4)( -abs(d)-abs(d)+abs(1+d)+abs(1-d) )   # dx=1, u=-|z|, S_U=S_V, 4 (u(0)-u(1))^2 = 4
print("interleaved plates: limit d/dx",brentq(f,.1,.9),"  1-1/sqrt2 =",1-2**-.5)
