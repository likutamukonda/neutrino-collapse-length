"""Referee's estimate: what the torsion balance of Lee and others (2020) says about a blurred pull.
Two flat plates: a pair energy -G m m f(r) gives between two sheets the force 2 pi G s1 s2 * z f(z).
Newton: z f = 1.  Yukawa: 1 + a exp(-z/L).  Blurred ball: x U(x), x = z/R0.  Plates 54 and 99 um thick, gap s.

    python3 checks/newton_test.py
"""
import numpy as np
from scipy.optimize import brentq
U=lambda x:np.where(x<2,1.2-x**2/2+3*x**3/16-x**5/160,1/np.maximum(x,1e-9))
g,w=np.polynomial.legendre.leggauss(60)
z1,w1=27*(g+1),27*w; z2,w2=49.5*(g+1),49.5*w
Z=z1[:,None]+z2[None]; W=w1[:,None]*w2[None]
yuk=lambda s,L:np.sum(W*np.exp(-(s+Z)/L))/W.sum()
ball=lambda s,R:np.sum(W*(1-(s+Z)/R*U((s+Z)/R)))/W.sum()
for L in (27.,38.6):
    print("alpha=-1 Yukawa range",L,"um")
    for s in (52,60,80,100): 
        R=brentq(lambda R:ball(s,R)-yuk(s,L),s/2+.01,400); print(f"   gap {s}: missing share of the force {yuk(s,L):.4f}; same for a ball blur R0 = {R:.1f} um -> m = {98.66349/R:.2f} meV")
    print("   by equal spread: R0 = sqrt5 * L =",round(5**.5*L,1),"um -> m =",round(98.66349/(5**.5*L),2),"meV")
print("first difference: 2 R0 = 52 um -> m =",98.66349/26)
