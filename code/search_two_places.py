"""Search over all arrangements of two places for each body.

    python3 code/search_two_places.py

An arrangement is four points in space.  Its shape is kept and its size is changed until the ratio of Corollary 1 passes through 1
for the last time; the distance of the nearest places of A and B is then its reach.  Random shapes, the best of each
batch improved by the Nelder-Mead method.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blur import U_ball, U_gauss, V_plain

KERNELS = {"ballplain": (U_ball, V_plain), "ballblur": (U_ball, U_ball), "gaussblur": (U_gauss, U_gauss)}
SIZES = np.geomspace(.02, 60, 160)
PAIRS = np.array([(0, 2), (1, 3), (0, 3), (1, 2), (0, 1), (2, 3)])


def reach(z, U, P):
    """z: array (..., 12) of shapes; the reach of each"""
    z = np.asarray(z, float).reshape(-1, 4, 3)
    d = np.linalg.norm(z[:, PAIRS[:, 0]] - z[:, PAIRS[:, 1]], axis=-1)            # (n, 6)
    d = np.maximum(d / np.maximum(d[:, :4].min(1, keepdims=True), 1e-12), 1e-9)   # nearest places at distance 1

    def f(t):                                                                     # t: (n, k) sizes
        r = d[:, :, None] * t[:, None, :]
        s = lambda F: F(r[:, 0]) + F(r[:, 1]) - F(r[:, 2]) - F(r[:, 3])
        u0 = float(U(0.0))
        return s(U)**2 + s(P)**2 - 4 * (u0 - U(r[:, 4])) * (u0 - U(r[:, 5])), (u0 - U(r[:, 4])) * (u0 - U(r[:, 5]))

    t = np.broadcast_to(SIZES, (len(d), len(SIZES)))
    v, n = f(t)
    up = v > 1e-9 * n                                                             # above rounding
    last = np.where(up.any(1), len(SIZES) - 1 - up[:, ::-1].argmax(1), -1)
    ok = (last >= 0) & (last < len(SIZES) - 1) & (d[:, 4:].min(1) > 1e-3)         # smaller steps drown in rounding
    lo, hi = SIZES[np.maximum(last, 0)], SIZES[np.minimum(last + 1, len(SIZES) - 1)]
    for _ in range(30):
        m = (lo + hi) / 2
        g, n = f(m[:, None])
        up = g[:, 0] > 1e-9 * n[:, 0]
        lo, hi = np.where(up, m, lo), np.where(up, hi, m)
    return np.where(ok, lo, 0.0)


def job(a):
    key, seed, n = a
    U, P = KERNELS[key]
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 4, 3)) * np.exp(rng.normal(size=(n, 4, 1)) * 1.2)
    half = rng.random(n) < .5                                                     # half of them with a small step of one body
    z[half, 1] = z[half, 0] + rng.normal(size=(half.sum(), 3)) * 10**rng.uniform(-2, 0, size=(half.sum(), 1))
    r = reach(z, U, P)
    best = (0.0, None)
    for i in np.argsort(-r)[:2]:
        x = z[i].ravel() / np.abs(z[i]).max()
        for fev in (600, 400):
            o = minimize(lambda q: -reach(q, U, P)[0], x, method="Nelder-Mead",
                         options=dict(maxfev=fev, xatol=1e-8, fatol=1e-9))
            x = o.x
        best = max(best, (float(-o.fun), x), key=lambda t: t[0])
    return best


def search(key, batches=8, n=1000, workers=4):
    with ProcessPoolExecutor(workers) as ex:
        r = sorted(ex.map(job, [(key, s, n) for s in range(batches)]), key=lambda t: -t[0])
    return r, batches * n


if __name__ == "__main__":
    for key in KERNELS:
        r, n = search(key)
        z = r[0][1].reshape(4, 3)
        d = np.linalg.norm(z[PAIRS[:, 0]] - z[PAIRS[:, 1]], axis=-1)
        print(key, n, [round(x[0], 4) for x in r[:6]], "distances over the nearest one", np.round(d / d[:4].min(), 3))
