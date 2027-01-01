"""Checks of the theorem of Section 5 against the full density matrix, for random arrangements of places.

    python3 code/theorem_check.py

Units: hbar = G = R0 = 1.  Body A stands in the places a[i], body B in b[j]; V is the pull, U the blurred pair energy.
The state is evolved entry by entry with the exact solution of the master equation, or, with motion of each body
between its places, with the matrix exponential of the whole generator.  The condition of the theorem is evaluated on its own.
"""
import os
import sys

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blur import U_ball, U_gauss, V_plain

RNG = np.random.default_rng(20261229)
dist = lambda x, y: np.linalg.norm(x[:, None] - y[None], axis=-1)


def zero_sum(n):
    """columns: an orthonormal basis of the weights that add up to zero"""
    return np.linalg.svd(np.ones((1, n)))[2][1:].T


def condition(a, b, U, V):
    """lowest eigenvalue of the form of the theorem on zero-sum weights; gravity never entangles if it is >= 0"""
    X = -(U(dist(a, b)) - 1j * V(dist(a, b)))
    W = np.block([[U(dist(a, a)) + 0j, X], [X.conj().T, U(dist(b, b)) + 0j]])
    n, m = len(a), len(b)
    B = np.zeros((n + m, n + m - 2))
    B[:n, : n - 1], B[n:, n - 1:] = zero_sum(n), zero_sum(m)
    return np.linalg.eigvalsh(B.T @ W @ B)[0]


def rate(a, b, mA, mB, U, V):
    """the factor in front of rho(a,b;a',b') in the master equation, as an array [i,j,i',j']"""
    n, m = len(a), len(b)
    uab, vab = U(dist(a, b)), V(dist(a, b))
    e = (mA**2 * (U(0.0) - U(dist(a, a))))[:, None, :, None] + (mB**2 * (U(0.0) - U(dist(b, b))))[None, :, None, :]
    e = e + mA * mB * (uab[:, :, None, None] + uab[None, None] - uab[:, None, None, :] - uab.T[None, :, :, None])
    ph = mA * mB * (vab[:, :, None, None] - vab[None, None])
    return 1j * ph - e


def low_pt(rho):
    n, m = rho.shape[:2]
    return np.linalg.eigvalsh(rho.transpose(0, 3, 2, 1).reshape(n * m, n * m))[0]


def product_mixture(n, m, k=4):
    """a random separable state"""
    rho = np.zeros((n, m, n, m), complex)
    for w in RNG.dirichlet(np.ones(k)):
        x = RNG.normal(size=n) + 1j * RNG.normal(size=n)
        y = RNG.normal(size=m) + 1j * RNG.normal(size=m)
        s = np.outer(x, y) / np.linalg.norm(x) / np.linalg.norm(y)
        rho += w * np.einsum("ij,kl->ijkl", s, s.conj())
    return rho


def random_places():
    n, m = RNG.integers(2, 5, size=2)
    size = 10**RNG.uniform(-.7, .4)
    a = RNG.normal(size=(n, 3)) * size
    b = RNG.normal(size=(m, 3)) * size
    b[:, 2] += abs(a[:, 2]).max() + abs(b[:, 2]).max() + 10**RNG.uniform(-1, .5)
    return a, b


def generator(a, b, mA, mB, U, V):
    """the whole generator as a matrix, with random motion of each body between its places and random local noise"""
    n, m = len(a), len(b)
    N = n * m
    herm = lambda k: (lambda z: z + z.conj().T)(RNG.normal(size=(k, k)) + 1j * RNG.normal(size=(k, k)))
    H = np.kron(herm(n), np.eye(m)) + np.kron(np.eye(n), herm(m))
    LA = np.kron(RNG.normal(size=(n, n)), np.eye(m)) * .3
    I = np.eye(N)
    S = np.diag(rate(a, b, mA, mB, U, V).reshape(N * N))          # row-major: rho -> rho.reshape(N*N)
    S = S - 1j * (np.kron(H, I) - np.kron(I, H.T))
    S = S + np.kron(LA, LA.conj()) - .5 * (np.kron(LA.conj().T @ LA, I) + np.kron(I, (LA.conj().T @ LA).T))
    return S


def run(trials=300, moving=60):
    kernels = ((U_ball, V_plain), (U_ball, U_ball), (U_gauss, U_gauss))
    keep = fail = 0
    worst_keep, worst_fail, worst_move = np.inf, -np.inf, np.inf
    moved = 0
    while keep < trials or fail < trials or moved < moving:
        a, b = random_places()
        U, V = kernels[RNG.integers(3)]
        mA, mB = 10**RNG.uniform(-.5, .5, size=2)
        c = condition(a, b, U, V)
        if abs(c) < 1e-6:
            continue                                                # too close to the border for double precision
        n, m = len(a), len(b)
        r = rate(a, b, mA, mB, U, V)
        if c > 0 and keep < trials:
            keep += 1
            # half of the starts are the pure product state over all places, which sits on the border itself
            rho0 = product_mixture(n, m) if keep % 2 else np.full((n, m, n, m), 1 / (n * m), complex)
            for t in np.geomspace(1e-4, 1e2, 13):
                worst_keep = min(worst_keep, low_pt(rho0 * np.exp(t * r)))
        elif c < 0 and fail < trials:
            fail += 1
            plus = np.full((n, m, n, m), 1 / (n * m), complex)
            lows = [low_pt(plus * np.exp(t * r)) for t in np.geomspace(1e-6, 1e-1, 11)]
            worst_fail = max(worst_fail, min(lows))
        if c > 0 and moved < moving and n * m <= 9:
            moved += 1
            S = generator(a, b, mA, mB, U, V)
            step = expm(.15 * S)
            rho = product_mixture(n, m, 1 + moved % 4).reshape(-1)
            for _ in range(20):
                rho = step @ rho
                worst_move = min(worst_move, low_pt(rho.reshape(n, m, n, m)))
    return dict(keep=keep, fail=fail, moved=moved, worst_keep=worst_keep, worst_fail=worst_fail, worst_move=worst_move)


if __name__ == "__main__":
    for k, v in run().items():
        print(k, v)
