"""Referee's check of the discs: single places on a square lattice, the theorem itself, no pattern of weights assumed.

    python3 checks/discs.py DISTANCE SPACING WIDTH [WIDTH ...]     e.g. 2 0.4 18.6 19 19.3

A lattice has no places on the very edge, so the width at which the strength passes 1 lies a little above the value of the paper
and comes down to it as the spacing shrinks.
"""
import numpy as np,sys
Ub=lambda r:np.where(r<2,1.2-r**2/2+3*r**3/16-r**5/160,1/np.maximum(r,1e-9))
def low(D,W,h):
    n=int(W/2/h)+1; g=h*(np.arange(-n,n)+.5); x,y=np.meshgrid(g,g); k=x**2+y**2<=W*W/4; P=np.stack([x[k],y[k]],1)
    r=np.linalg.norm(P[:,None]-P[None],axis=2); S=Ub(r); z=np.hypot(r,D); X=Ub(z)-1j/z
    # equal discs, mirror symmetric: S commutes with exchange; singular values of X against S on zero-sum weights
    N=len(P); Q=np.linalg.svd(np.ones((1,N)))[2][1:].T
    s=Q.T@S@Q; e,R=np.linalg.eigh(s); T=Q@R[:,e>1e-9]/np.sqrt(e[e>1e-9]); return np.linalg.svd(T.T@X@T,compute_uv=False)[0],N
if len(sys.argv) < 4:
    sys.argv += ['2', '0.8', '18', '19', '20']
D,h=float(sys.argv[1]),float(sys.argv[2])
for W in map(float,sys.argv[3:]): print("distance",D,"spacing",h,"width",W,"places and strength (above 1: entangles)",low(D,W,h)[::-1],flush=True)
