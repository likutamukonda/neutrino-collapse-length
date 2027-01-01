"""Two bodies whose places fill two equal discs that face each other: how wide do the discs have to be?

    python3 code/discs.py

Weights p(r) cos(phi) on a disc of radius W/2 add up to zero by themselves.  In this sector the condition of the theorem is a
matrix in r: the ring energies are means of U and V over the angle.  Gravity entangles exactly if the largest singular value
of the cross energies between normalized weights is above 1.  Distances are in blurs.
"""
import os
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blur import U_ball, V_plain


def rings(P, r, z, m, n):
    """mean over the angle phi of cos(m phi) P(distance of two rings, planes z apart)"""
    x, w = np.polynomial.legendre.leggauss(n)
    t = (x + 1) / 2
    phi, w = np.pi * t**2, w * t                     # angles crowd near zero, where close rings nearly touch
    c = 4 * r[:, None] * r[None] * np.sin(phi / 2)[:, None, None]**2
    d = np.sqrt((r[:, None] - r[None])**2 + c + z * z)
    return np.tensordot(w * np.cos(m * phi), P(d), 1)


def strength(d, W, P, m=1, per=1.6):
    """largest singular value for discs of width W at the distance d; about `per` rings for each blur of the radius"""
    R = W / 2
    N = int(max(24, per * R + 8) if R < 20 else per * R + 8)
    x, w = np.polynomial.legendre.leggauss(N)
    r, w = R * (x + 1) / 2, R * w / 2
    n = int(40 + 5 * np.sqrt(R))
    S = rings(U_ball, r, 0.0, m, n)
    C = rings(U_ball, r, d, m, n)
    X = C - 1j * (C if P is U_ball else rings(P, r, d, m, n))
    s = np.sqrt(w * r)[:, None]
    ev, Q = np.linalg.eigh(s * S * s.T)
    k = ev > 1e-10 * ev[-1]
    T = s * Q[:, k] / np.sqrt(ev[k])
    return np.linalg.svd(T.T @ X @ T, compute_uv=False)[0]


def width(d, P, m=1, per=1.6):
    """the smallest width that is enough at the distance d (0: any width will do)"""
    f = lambda W: strength(d, W, P, m, per) - 1
    lo, hi = .05, .05 * 1.12
    if f(lo) > 0:
        return 0.0
    while f(hi) < 0:
        lo, hi = hi, hi * 1.12
    return brentq(f, lo, hi, xtol=1e-4 * hi)


if __name__ == "__main__":
    for P, name in ((V_plain, "plain"), (U_ball, "blurred")):
        for d in (1.0, 1.05, 1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 2, 3, 5):
            print(name, "distance", d, "width", round(width(d, P), 3), "with finer rings", round(width(d, P, per=2.4), 3), flush=True)
