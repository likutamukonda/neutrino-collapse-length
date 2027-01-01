"""Referee's own checks of the recovered and of the new equations of draft 13.  Uses nothing from code/.

1. 2p level of hydrogen: Dirac's radial equation solved as a matrix problem, against first-order spin-orbit energy; the full sum.
2. Pauli: a Dirac particle in an even magnetic field as a matrix problem; the levels must be those of Pauli's equation with g = 2.
3. Neutron above a mirror: Schroedinger's equation on a grid.
4. E_G of a cube moved by a small step, from the attraction of its charged faces; gives the noise of LISA Pathfinder.
5. Heating: curvature of E_G of an even ball from random points; and from the Gaussian of Vinante and Ulbricht.
6. Border mass, and the width at which a packet settles when single runs are followed.
7. Lifetimes of the interference experiments from E_G in Fourier space.
"""
import csv
import math
import os

import warnings

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

warnings.filterwarnings("ignore")                            # rounding notes of quad where the integrand is tiny
h, hb, c, G, eV = 6.62607015e-34, 1.054571817e-34, 299792458.0, 6.6743e-11, 1.602176634e-19
al, me, mp, mn, u = 7.2973525643e-3, 9.1093837139e-31, 1.67262192595e-27, 1.67492750056e-27, 1.66053906892e-27
data = lambda n: list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", n + ".csv"))))


def dirac_2p(alpha, kappa, n=8):
    """energy (units of m c^2) of the 2p state with this kappa, both radial functions in the basis r^(gamma+i) exp(-alpha r / 2), 60 digits"""
    import mpmath as M
    M.mp.dps = 60
    a = M.mpf(alpha)
    g, lam = M.sqrt(kappa**2 - a**2), a / 2
    I = lambda p: M.gamma(p + 1) / (2 * lam)**(p + 1)            # integral of r^p exp(-2 lam r)
    S, H = M.matrix(2 * n, 2 * n), M.matrix(2 * n, 2 * n)
    for i in range(n):
        for j in range(n):
            q = 2 * g + i + j
            o, v = I(q), a * I(q - 1)
            S[i, j] = S[n + i, n + j] = o
            H[i, j], H[n + i, n + j] = o - v, -o - v
            H[i, n + j] = (kappa - (g + j)) * I(q - 1) + lam * o  # <P_i| -d/dr + kappa/r |Q_j>
            H[n + j, i] = H[i, n + j]
    Li = M.cholesky(S)**-1
    E = M.eigsy(Li * H * Li.T, eigvals_only=True)
    return min(E, key=lambda e: abs(e - (1 - a * a / 8)))


def hydrogen():
    lo, hi = dirac_2p(al, 1), dirac_2p(al, -2)       # kappa = +1: 2p1/2; kappa = -2: 2p3/2
    f = me * c * c / h / 1e6
    exact = float(hi - lo) * f
    first = al**4 * f / 32
    g = 2.00231930436118
    r = me / mp
    red = 1 / (1 + r)**3
    total = exact * red * ((g - 1) + g * r)
    rows = data("hydrogen")
    exp = float(rows[0]["value"]) + float(rows[1]["value"])
    err = math.hypot(float(rows[0]["error"]), float(rows[1]["error"]))
    print(f"1. 2p splitting: Dirac's radial equation {exact:.4f} MHz, first order {first:.4f}; with g and moving proton {total:.4f}; measured {exp:.4f} +- {err:.4f}")
    # <1/r^3> of the 2p state by integration, in units of the Bohr radius
    n1 = quad(lambda x: x**4 * math.exp(-x), 0, 60)[0]
    n3 = quad(lambda x: x * math.exp(-x), 0, 60)[0]
    print(f"   <1/r^3> of 2p times 24: {24 * n3 / n1:.10f}")


def pauli():
    """H = alpha.(p - q A) + beta m, q B = 1, in oscillator states: levels E - m against (n + 1/2) qB/m - (g/2) s qB/m"""
    m, N = 200.0, 40
    a = np.diag(np.sqrt(np.arange(1, N)), 1)
    s = lambda z: np.array(z, complex)
    sx, sy, one = s([[0, 1], [1, 0]]), s([[0, -1j], [1j, 0]]), np.eye(2)
    px, py = (a + a.T) / 2**.5, (a - a.T) / (2**.5 * 1j)         # [Pi_x, Pi_y] = i q B up to sign
    sp = np.kron(sx, px) + np.kron(sy, py)
    H = np.block([[m * np.eye(2 * N), sp], [sp, -m * np.eye(2 * N)]])
    E = np.sort(np.linalg.eigvalsh(H))
    E = (E[E > 0] - m) * m                                      # the second 0 belongs to the cut of the basis at its highest state
    print("2. Dirac levels in a magnetic field, (E - m) m / qB:", np.round(E[:7], 4), "  Pauli with g = 2: 0 1 1 2 2 3 3")


def neutrons():
    g = 9.80507
    z = np.linspace(0, 160e-6, 60001)[1:-1]
    d = z[1] - z[0]
    e = eigh_tridiagonal(hb**2 / (mn * d * d) + mn * g * z, np.full(len(z) - 1, -hb**2 / (2 * mn * d * d)), select="i", select_range=(0, 5), eigvals_only=True) / h
    print("3. neutron lines 1-3, 1-4, 1-6 on a grid:", [round(float(e[k] - e[0]), 3) for k in (2, 3, 5)], "Hz")


def cube():
    # two faces with the charges +-rho d: E_G = G/2 (2 self - 2 mutual); distances of random points of a unit square have a known density
    def mean(z):                                                 # mean of 1/r between two unit squares a distance z apart
        f = lambda y, x: 4 * (1 - x) * (1 - y) / math.sqrt(x * x + y * y + z * z)
        x, w = np.polynomial.legendre.leggauss(400)
        s, w = (x + 1) / 2, w / 2
        t, wt = s**4, w * 4 * s**3
        X, Y = np.meshgrid(t, t)
        return float(np.sum(np.outer(wt, wt) * 4 * (1 - X) * (1 - Y) / np.sqrt(X * X + Y * Y + z * z)))
    k = mean(0.0) - mean(1.0)
    print(f"4. cube moved by a small step: E_G / (G rho M d^2) = {k:.5f}, isotropic value 2 pi / 3 = {2 * math.pi / 3:.5f}")
    M, L = 1.928, .046
    D = hb * k * G * (M / L**3) * M                              # d<p^2>/dt = 2 D per axis, D / hbar^2 = E_G / (hbar d^2)
    print(f"   noise of the distance of two such cubes: {math.sqrt(2 * 4 * D) / M:.3e} m/s^2/sqrt(Hz)")


def heating():
    rng = np.random.default_rng(5)
    n = 4_000_000
    pt = lambda: rng.normal(size=(n, 3)) if False else (lambda v: v / np.linalg.norm(v, axis=1)[:, None] * rng.uniform(size=n)[:, None]**(1 / 3))(rng.normal(size=(n, 3)))
    a, b = pt(), pt()
    d = .5
    r0, r1 = np.linalg.norm(a - b, axis=1), np.linalg.norm(a - b + np.array([d, 0, 0]), axis=1)
    gap = (1 / r0 - 1 / r1).mean()
    form = d * d / 2 - 3 * d**3 / 16 + d**5 / 160
    print(f"5. U(0) - U(1/2) from random points {gap:.5f}, formula {form:.5f}")
    R = hb * c / (2 * 5e-3 * eV)
    lam = G / (2 * hb * R**3)                                    # decay rate over (m d)^2 at small d
    print(f"   heat at 5 meV: {3 * lam * hb**2:.3e} W/kg; from the neutrino mass {12 * G * (5e-3 * eV / c**2)**3 * c**3 / hb**2:.3e}")
    s = R / (6 * math.sqrt(math.pi))**(1 / 3)
    print(f"   Gaussian of Vinante and Ulbricht with R0 = {R / s:.3f} sigma: {G * hb / (4 * math.sqrt(math.pi) * s**3):.3e} W/kg")


def border():
    """a pure Gaussian packet whose position is followed all the time: width from the equations of its variances, units hbar = m = sigma_* = 1, D = 1/2"""
    from scipy.integrate import solve_ivp
    k = .5
    f = lambda t, y: [2 * y[1] - 8 * k * y[0]**2, y[2] - 8 * k * y[0] * y[1], 2 * k - 8 * k * y[1]**2]
    end = [solve_ivp(f, (0, 40), [V, 0, 1 / (4 * V)], method="LSODA", rtol=1e-10, atol=1e-12).y[0, -1]**.5 for V in (1e-2, .3, 4, 100)]
    print("6. width of a followed packet after a long time, in sigma_*, from four starts:", np.round(end, 6), " 1/sqrt 2 =", round(.5**.5, 6))
    for mev in (1, 5, 450):
        mnu = mev * 1e-3 * eV / c**2
        R = hb / (2 * mnu * c)
        x = brentq(lambda x: (hb**2 * R**3 / (G * 10**(3 * x)))**.25 / R - 1, -21, -14, xtol=1e-12)
        gap = lambda x: x * x / 2 - 3 * x**3 / 16 + x**5 / 160 if x < 2 else 1.2 - 1 / x
        w = brentq(lambda y: y * y * gap(y) - .5, .1, 5)             # full balance at the border mass: 2 m s^2/hbar = hbar/E_G(s)
        own = lambda m: (3 * m / (4 * math.pi * 1000))**(1 / 3)
        z = brentq(lambda q: 2 * 10**q * own(10**q)**2 / hb * G * 10**(2 * q) / R * gap(own(10**q) / R) / hb - 1, -20, -13, xtol=1e-12)
        print(f"   border at {mev} meV: {10**x:.2e} kg;  (2 m_P^2 m_nu)^(1/3) = {(2 * hb * c / G * mnu)**(1 / 3):.2e} kg;  width there {w:.3f} R0;  "
              f"packet as wide as a water ball at {10**z:.1e} kg (ball counted as a point)")


def lifetimes():
    def gap(x):                                                  # U(0) - U(x) of the even ball in Fourier space
        F = lambda k: (3 * (math.sin(k) - k * math.cos(k)) / k**3)**2 if k > 1e-3 else 1 - k * k / 5
        g = lambda k: F(k) * ((1 - math.sin(k * x) / (k * x)) if k * x > 1e-3 else (k * x)**2 / 6)
        return 2 / math.pi * sum(quad(g, lo, lo + 10, limit=300)[0] for lo in range(0, 100, 10))
    print("7. lifetimes in years at 5 and 450 meV, and time held over lifetime at 450 meV")
    for r in data("interference"):
        m, d, T = float(r["mass_u"]) * u, float(r["separation_m"]), float(r["time_s"])
        t = []
        for mev in (5, 450):
            R = hb * c / (2 * mev * 1e-3 * eV)
            t.append(hb * R / (G * m * m * (gap(min(d / R, 1e4)))) / 3.15576e7)
        print(f"   {r['label']:<30} {t[0]:.1e} {t[1]:.1e} {T / 3.15576e7 / t[1]:.0e}")


if __name__ == "__main__":
    for f in (hydrogen, pauli, neutrons, cube, heating, border, lifetimes):
        f()
