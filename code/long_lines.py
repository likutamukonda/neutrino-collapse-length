"""Many places in line: how far can gravity entangle two bodies whose places fill two half lines that face each other?

    python3 code/long_lines.py

Body A may stand anywhere from 0 down to -L, body B anywhere from d up to d + L.  The weights p and q of the theorem are
charges on small cells; within a cell the charge is spread evenly.  Pair energies are means over two cells: Gauss sums, or, for wide
cells next to each other, second differences of F with F'' = U.  A point charge and a dipole are added at the
ends that face each other, because the best weights pile up there.  Gravity entangles exactly if the largest singular value of
(cross energies) between normalized weights is above 1.  Every value above 1 is a proof for these cells, so the
distances found are lower limits; they settle as the cells get finer and the lines longer.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blur import U_ball, V_plain

LN2 = np.log(2.0)
_D2 = 1.2 * 2 - 8 / 6 + 48 / 64 - 64 / 960              # F' of the inner part at r = 2
_F2 = 1.2 * 2 - 16 / 24 + 96 / 320 - 128 / 6720         # F of the inner part at r = 2


def F_ball(x):
    """second antiderivative of the blurred pair energy (even ball), even in x"""
    r = np.abs(x)
    near = .6 * r**2 - r**4 / 24 + 3 * r**5 / 320 - r**7 / 6720
    a = _D2 - LN2
    b = _F2 - (2 * LN2 - 2) - 2 * a
    s = np.maximum(r, 1.0)
    return np.where(r < 2, near, s * np.log(s) - s + a * r + b)


XG, WG = np.polynomial.legendre.leggauss(5)


def mean_energy(F, U, a, b, c, e):
    """mean of U(x - y) for x in the cells [a, b] and y in the cells [c, e]"""
    x = (a + b)[:, None] / 2 + (b - a)[:, None] / 2 * XG
    y = (c + e)[:, None] / 2 + (e - c)[:, None] / 2 * XG
    v = U(np.abs(x.ravel()[:, None] - y.ravel()[None])).reshape(len(a), 5, len(c), 5)
    gauss = np.einsum("j,ajbk,k->ab", WG / 2, v, WG / 2)
    if F is None:
        return gauss
    a, b, c, e = np.broadcast_arrays(a[:, None], b[:, None], c[None], e[None])
    w1, w2 = b - a, e - c
    mid, w = np.abs((a + b) / 2 - (c + e) / 2), np.maximum(w1, w2)
    exact = (F(b - c) - F(b - e) - F(a - c) + F(a - e)) / (w1 * w2)
    return np.where((w <= .15) | (mid > 4 * w), gauss, exact)


def cells(h, L, grow=1.05):
    """edges: width h up to one blur, then growing slowly up to the length L"""
    g, s = [0.0], h
    while g[-1] < L:
        g.append(g[-1] + s)
        s = h if g[-1] < 1.0 else s * grow
    return np.array(g)


def d1(U, r):
    return -r + 9 * r**2 / 16 - r**4 / 32 if U is U_ball and r < 2 else -1 / r**2


def d2(U, r):
    return -1 + 9 * r / 8 - r**3 / 8 if U is U_ball and r < 2 else 2 / r**3


def with_ends(M, point, slope, pp, ps, ss):
    """adds a point charge and a dipole at the end of each line to the matrix of the cells"""
    top = np.array([[pp, ps], [ps, ss]])
    side = np.stack([point, slope])
    return np.block([[top, side], [side.T, M]])


def cross(P, F, d, a, b):
    M = mean_energy(None, P, a, b, -(d + b), -(d + a))
    pt = mean_energy(None, P, np.zeros(1), np.zeros(1), d + a, d + b)[0]
    return with_ends(M, pt, (P(d + b) - P(d + a)) / (b - a), float(P(d)), d1(P, d), d2(P, d))


def strength(d, edges, P):
    """largest singular value; gravity entangles if it is above 1"""
    a, b = edges[:-1], edges[1:]
    S = with_ends(mean_energy(F_ball, U_ball, a, b, a, b), mean_energy(None, U_ball, np.zeros(1), np.zeros(1), a, b)[0],
                  -(U_ball(b) - U_ball(a)) / (b - a), 1.2, 0.0, 1.0)
    CU = cross(U_ball, F_ball, d, a, b)
    CV = CU if P is U_ball else cross(P, None, d, a, b)
    w = np.concatenate([[1.0, 1.0], np.sqrt(b - a)])
    q = np.concatenate([[1.0, 0.0], np.ones(len(a))])       # total charge of each basis element
    B = w[:, None] * np.linalg.svd((w * q)[None])[2][1:].T
    ev, Q = np.linalg.eigh(B.T @ S @ B)
    k = ev > 1e-11 * ev[-1]
    T = B @ Q[:, k] / np.sqrt(ev[k])
    return np.linalg.svd(T.T @ (CU - 1j * CV) @ T, compute_uv=False)[0]


def border(P, h, L, lo=1.3, hi=2.6, steps=17):
    E = cells(h, L)
    assert strength(lo, E, P) > 1 > strength(hi, E, P)
    for _ in range(steps):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if strength(m, E, P) > 1 else (lo, m)
    return lo


def places_row(d, L, h, P):
    """the condition of the theorem itself for rows of single places: lowest eigenvalue on zero-sum weights"""
    x = h * np.arange(int(round(L / h)) + 1)
    n = len(x)
    s, c = U_ball(np.abs(x[:, None] - x[None])), d + x[:, None] + x[None]
    X = -(U_ball(c) - 1j * P(c))
    W = np.block([[s + 0j, X], [X.conj().T, s + 0j]])
    Q = np.linalg.svd(np.ones((1, n)))[2][1:].T
    B = np.zeros((2 * n, 2 * n - 2))
    B[:n, : n - 1], B[n:, n - 1:] = Q, Q
    return np.linalg.eigvalsh(B.T @ W @ B)[0]


def places_border(L, h, P, lo=.8, hi=2.4, steps=14):
    """largest distance at which that number is safely below zero (below -1e-9)"""
    for _ in range(steps):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if places_row(m, L, h, P) < -1e-9 else (lo, m)
    return lo


if __name__ == "__main__":
    for name, P in (("plain", V_plain), ("blurred", U_ball)):
        for h, L in ((.4, 1e4), (.2, 1e4), (.1, 1e4), (.05, 1e4), (.1, 1e2), (.1, 1e3), (.1, 1e6), (.1, 1e8)):
            print(name, "cells", h, "length", L, round(border(P, h, L), 5), flush=True)
