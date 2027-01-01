"""Referee's check of Proposition 1, without the formula for X^2 and without angular momentum.

    python3 checks/spread.py

Random two-component wave functions psi(k) = (polynomial in k1, k2, k3) x (Gaussian), spin and motion entangled, are integrated on a grid.
Each component X_i = i d/dk_i - (k x sigma)_i / (2 (E + 1)) is applied as it stands (hbar = m = c = 1), the mean is taken off, and the three
squared spreads are added.  Proposition 1 says: always above 1/4.  Mixtures of two such states are tested as well.  Then the states
k^l (sin theta e^{i phi})^l exp(-k/2) with spin up: the sum has to lie between 1/4 and 1/4 + 1/(2l + 1).
"""
import itertools

import numpy as np

rng = np.random.default_rng(5)
SIG = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)


def apply_X(K, psi, grad):
    """K: (3, n) momenta, psi: (2, n), grad: (3, 2, n) derivatives; returns (3, 2, n)"""
    E = np.sqrt(1 + (K**2).sum(0))
    sp = np.einsum("aij,jn->ain", SIG, psi)                       # sigma_a psi
    cross = np.stack([K[1] * sp[2] - K[2] * sp[1], K[2] * sp[0] - K[0] * sp[2], K[0] * sp[1] - K[1] * sp[0]])
    return 1j * grad - cross / (2 * (E + 1))


def moments(K, W, psi, grad):
    X = apply_X(K, psi, grad)
    norm = np.sum(W * np.abs(psi)**2)
    mean = np.array([np.sum(W * (psi.conj() * X[i]).sum(0)).real for i in range(3)]) / norm
    return mean, np.sum(W * np.abs(X)**2) / norm


def random_state(K, width, deg=4):
    powers = [p for p in itertools.product(range(deg + 1), repeat=3) if sum(p) <= deg]
    c = (rng.normal(size=(2, len(powers))) + 1j * rng.normal(size=(2, len(powers)))) / np.array([4.0**sum(p) for p in powers])**.5
    q, g = K / width, np.exp(-(K**2).sum(0) / (2 * width**2))
    mono = np.array([q[0]**a * q[1]**b * q[2]**e for a, b, e in powers])
    pol = c @ mono
    grad = []
    for i in range(3):
        d = np.array([p[i] * np.prod([q[j]**(p[j] - (j == i)) if p[j] - (j == i) >= 0 else 0 * q[0] for j in range(3)], axis=0) for p in powers])
        grad.append((c @ d - pol * q[i]) / width * g)
    return pol * g, np.array(grad)


low, lowmix, n = 9.0, 9.0, 36
x, w = np.polynomial.legendre.leggauss(n)
for _ in range(120):
    width = np.exp(rng.uniform(np.log(.5), np.log(20)))
    t, wt = 8 * width * x, 8 * width * w
    K = np.array(np.meshgrid(t, t, t, indexing="ij")).reshape(3, -1)
    W = np.einsum("a,b,c->abc", wt, wt, wt).ravel()
    r = [moments(K, W, *random_state(K, width)) for _ in range(2)]
    low = min(low, *(s - m @ m for m, s in r))
    a = rng.random()
    mean = a * r[0][0] + (1 - a) * r[1][0]
    lowmix = min(lowmix, a * r[0][1] + (1 - a) * r[1][1] - mean @ mean)
print(f"240 random entangled states: smallest sum of the squared spreads {low:.4f}; 120 mixtures: {lowmix:.4f}; bound 0.25")
assert low > .25 and lowmix > .25

for l in (0, 1, 3, 10, 30):
    top = 14 * (l + 4)
    k, wk = np.polynomial.legendre.leggauss(160)
    k, wk = top * (k + 1) / 2, top * wk / 2
    c, wc = np.polynomial.legendre.leggauss(l + 12)
    ph = 2 * np.pi * np.arange(2 * l + 8) / (2 * l + 8)
    kk, cc, pp = (v.ravel() for v in np.meshgrid(k, c, ph, indexing="ij"))
    ss = np.sqrt(1 - cc**2)
    K = np.array([kk * ss * np.cos(pp), kk * ss * np.sin(pp), kk * cc])
    W = np.einsum("a,b,c->abc", wk, wc, np.full(len(ph), 2 * np.pi / len(ph))).ravel() * kk**2
    z = K[0] + 1j * K[1]
    scale = np.exp(-kk / 2 + l * np.log(np.maximum(kk, 1e-300) / (2 * l + 2)))
    f = (z / kk)**l * scale
    psi = np.array([f, 0 * f])
    dz = l * f / z if l else 0 * f
    grad = np.array([[dz - K[0] / (2 * kk) * f, 0 * f], [1j * dz - K[1] / (2 * kk) * f, 0 * f], [-K[2] / (2 * kk) * f, 0 * f]])
    m, s = moments(K, W, psi, grad)
    v = s - m @ m
    print(f"l = {l:2d}: {v:.5f}, has to lie between 0.25 and {.25 + 1 / (2 * l + 1):.5f}")
    assert .25 < v < .25 + 1 / (2 * l + 1)
