"""Referee's search for the best arrangement of two places each, by differential evolution (the paper uses Nelder-Mead).

    python3 checks/search.py ballplain 1 2        kernel (ballplain, ballblur, gaussblur) and seeds
"""
import sys

import numpy as np
from scipy.optimize import differential_evolution, brentq
from scipy.special import erf
U=lambda r: np.where(r<2,1.2-r**2/2+3*r**3/16-r**5/160,1/np.maximum(r,2))
V=lambda r:1/r
g=lambda r: erf(r/2)/r
t=np.geomspace(.3,8,160)
IA=np.array([0,1,0,1,0,2]);IB=np.array([2,3,3,2,1,3])
def reach(z,U,u0,P):
    p=np.array([[0,0,0],[0,0,10**z[0]],[z[1],0,z[2]],z[3:6]])
    D=np.sqrt(((p[IA]-p[IB])**2).sum(1)); m=D[:4].min()
    if m<1e-6: return 0.
    D/=m
    if D[4:].min()<3e-3: return 0.
    r=D[:,None]*t
    s=lambda F:F(r[0])+F(r[1])-F(r[2])-F(r[3])
    f=(s(U)**2+s(P)**2)/(4*(u0-U(r[4]))*(u0-U(r[5])))-1
    i=np.flatnonzero(f>1e-6)
    if len(i)==0 or i[-1]==len(t)-1: return 0.
    i=i[-1]; return t[i]+(t[i+1]-t[i])*f[i]/(f[i]-f[i+1])
bd=[(-2,1.3)]+[(-6,6)]*5
K={"ballplain":(U,1.2,V),"ballblur":(U,1.2,U),"gaussblur":(g,1/np.sqrt(np.pi),g)}
if len(sys.argv) < 2:
    sys.argv += ['ballplain', '1']
for a in sys.argv[2:]:
    o=differential_evolution(lambda z:-reach(z,*K[sys.argv[1]]),bd,seed=int(a),popsize=14,maxiter=160,tol=1e-9,polish=False)
    print(sys.argv[1],a,round(-o.fun,4),"step",round(10**o.x[0],3),flush=True)
if sys.argv[1]=="ballplain":
    dU=lambda r:-r+9*r**2/16-r**4/32
    print("closed form plain  ",brentq(lambda d:4*dU(d)**2+4/d**4-2*(1.2-float(U(2*d))),1.,1.99))
    print("closed form blurred",brentq(lambda d:8*dU(d)**2-2*(1.2-float(U(2*d))),1.,1.99))
