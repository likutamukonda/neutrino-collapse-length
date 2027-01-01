"""The known equations that the paper recovers (Sections 2 and 4, Appendix C): checks and numbers.

1. From boosts to Dirac's equation.  A spin at rest, boosted by the two rotors exp(+sigma.eta/2) and exp(-sigma.eta/2), gives two
   two-component parts that obey (E - c sigma.p) R = m c^2 L and (E + c sigma.p) L = m c^2 R.
2. From Dirac to Pauli: (sigma.Pi)^2 = Pi^2 - hbar q sigma.B, checked with symbols for any vector potential.
3. The splitting of the 2p level of hydrogen when the charge sits at each of the three centres.
4. Levels of a neutron above a mirror in the gravity of the Earth.
5. The moments of position and momentum under the rule: a density matrix on a line, followed step by step.
"""
import math

import mpmath as mp
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.special import ai_zeros

from blur import U_gauss

HBAR, H, C, EV = 1.054571817e-34, 6.62607015e-34, 2.99792458e8, 1.602176634e-19
ALPHA, M_ELECTRON, M_PROTON, M_NEUTRON = 7.2973525643e-3, 9.1093837139e-31, 1.67262192595e-27, 1.67492750056e-27
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def dirac_from_boosts(trials=40, seed=1):
    """largest gap in the two equations above, in units m = c = 1, for random directions and rapidities"""
    rng, worst = np.random.default_rng(seed), 0.0
    for _ in range(trials):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        eta, chi = rng.uniform(.01, 2.5), rng.normal(size=2) + 1j * rng.normal(size=2)
        s = np.einsum("k,kij->ij", n, PAULI)
        R, L = expm(s * eta / 2) @ chi, expm(-s * eta / 2) @ chi
        E, p = math.cosh(eta), math.sinh(eta)
        worst = max(worst, np.abs(E * R - p * s @ R - L).max(), np.abs(E * L + p * s @ L - R).max())
    return worst


def boost_of_moments(eta=.8, seed=2):
    """largest gap between the printed rule for N and J under a boost along axis 3 and the motion of the tensor itself"""
    from place_spin import NJ, from_NJ, lorentz
    N, J = np.random.default_rng(seed).normal(size=(2, 3))
    n, j = NJ(lorentz(np.zeros(3), np.array([0, 0, eta])) @ from_NJ(N, J) @ lorentz(np.zeros(3), np.array([0, 0, eta])).T)
    g, b = math.cosh(eta), math.tanh(eta)
    n0 = [g * (N[0] - b * J[1]), g * (N[1] + b * J[0]), N[2]]
    j0 = [g * (J[0] + b * N[1]), g * (J[1] - b * N[0]), J[2]]
    return max(np.abs(n - n0).max(), np.abs(j - j0).max())


def pauli_identity():
    """(sigma.Pi)^2 - Pi^2 + hbar q sigma.B on a two-component function, with symbols; 0 if the identity holds"""
    import sympy as sy
    x = sy.symbols("x1:4", real=True)
    q, h = sy.symbols("q hbar", positive=True)
    A = [sy.Function(f"A{k}")(*x) for k in range(3)]
    psi = sy.Matrix([sy.Function(f"f{k}")(*x) for k in range(2)])
    s = [sy.Matrix([[0, 1], [1, 0]]), sy.Matrix([[0, -sy.I], [sy.I, 0]]), sy.Matrix([[1, 0], [0, -1]])]
    P = lambda k, f: f.applyfunc(lambda g: -sy.I * h * sy.diff(g, x[k]) - q * A[k] * g)
    sP = lambda f: sum((s[k] * P(k, f) for k in range(3)), sy.zeros(2, 1))
    B = [sy.diff(A[(k + 2) % 3], x[(k + 1) % 3]) - sy.diff(A[(k + 1) % 3], x[(k + 2) % 3]) for k in range(3)]
    left = sP(sP(psi))
    right = sum((P(k, P(k, psi)) for k in range(3)), sy.zeros(2, 1)) - h * q * sum((B[k] * s[k] * psi for k in range(3)), sy.zeros(2, 1))
    return sum(1 for g in (left - right) if sy.simplify(sy.expand(g)) != 0)


def hydrogen(g):
    """Splitting of 2p3/2 and 2p1/2 in MHz: first order in the spin-orbit energy, step by step, and for the three centres"""
    unit = ALPHA**4 * M_ELECTRON * C**2 / 32 / H / 1e6                 # charge at the frame-independent centre, g = 2, heavy proton
    mp.mp.dps = 30
    a2 = mp.mpf(ALPHA)**2
    level = lambda k: 1 / mp.sqrt(1 + a2 / (2 - k + mp.sqrt(k * k - a2))**2)
    exact = float((level(2) - level(1)) * M_ELECTRON * C**2 / H / 1e6)  # Sommerfeld's formula: all orders of the fine structure constant
    r = M_ELECTRON / M_PROTON
    recoil = (1 + r)**-3
    at = {"frame": g - 1, "wigner": g, "energy": g + 1}                # coefficient of the spin-orbit energy for the charge at X, x, Q
    full = {k: unit * recoil * (v + g * r) for k, v in at.items()}
    return dict(unit=unit, with_g=unit * (g - 1), with_recoil=full["frame"], with_next=full["frame"] * exact / unit, exact=exact,
                frame=full["frame"] * exact / unit, wigner=full["wigner"] * exact / unit, energy=full["energy"] * exact / unit)


def neutron_level(n, g):
    """frequency E_n / h in Hz of level n of a neutron above a mirror"""
    return (M_NEUTRON * g * g * HBAR**2 / 2)**(1 / 3) * -ai_zeros(n)[0][n - 1] / H


def neutron_height(n, g):
    """turning height of level n, m"""
    return neutron_level(n, g) * H / (M_NEUTRON * g)


def moments(k=.6, steps=200, T=2.0, N=256, box=24.0, quartic=.03):
    """A density matrix on a line, hbar = m = 1, H = p^2/2 + x^2/2 + quartic x^4, and the rule for a Gaussian smearing of width 1, with
    the rate k (x - x')^2 / 2 at small distances.  (The even ball gives the same, but its kink needs a much finer line.)
    Returns the largest gaps in d<x>/dt = <p>, d<p>/dt = -<V'>, in the extra growth of <p^2>, and, for the harmonic force alone,
    between the mean path with and without the rule."""
    x = (np.arange(N) - N / 2) * box / N
    kx = 2 * np.pi * np.fft.fftfreq(N, box / N)
    X, Y = np.meshgrid(x, x, indexing="ij")
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    dt = T / steps

    def follow(q4, rate):
        V, dV = x**2 / 2 + q4 * x**4, x + 4 * q4 * x**3
        psi = np.exp(-(x - 1.2)**2 / 1.4 + .5j * x)
        rho = np.outer(psi, psi.conj())
        rho /= np.trace(rho).real
        lam = rate * (1 - math.sqrt(math.pi) * U_gauss(np.abs(X - Y))) * 6
        half = np.exp((-1j * (V[:, None] - V[None]) - lam) * dt / 2)
        kin = np.exp(-.5j * (KX**2 - KY**2) * dt)
        out = []
        for i in range(steps + 1):
            f = np.fft.ifft(kx[:, None] * np.fft.fft(rho, axis=0), axis=0)
            f2 = np.fft.ifft(kx[:, None]**2 * np.fft.fft(rho, axis=0), axis=0)
            P = np.real(np.diag(rho))
            out.append((P @ x, np.trace(f).real, P @ dV, np.trace(f2).real, 2 * np.real(np.sum(np.diag(f) * dV)), P.sum()))
            rho = half * rho
            rho = np.fft.ifft(np.fft.fft(np.fft.fft(np.fft.ifft(rho, axis=1), axis=0) * kin, axis=1), axis=0)
            rho = half * rho
        return np.array(out).T

    mx, p, f, p2, w, one = follow(quartic, k)
    d = lambda y: (y[:-4] - 8 * y[1:-3] + 8 * y[3:-1] - y[4:]) / (12 * dt)
    m = slice(2, -2)
    g1, g2 = np.abs(d(mx) - p[m]).max(), np.abs(d(p) + f[m]).max()
    g3 = np.abs(d(p2) + w[m] - k).max() / k                             # <p^2> grows at the rate k, on top of the work of the force
    a, b = follow(0.0, k), follow(0.0, 0.0)
    return dict(first=g1, second=g2, heat=g3, path=np.abs(a[0] - b[0]).max(), one=np.abs(one - 1).max(), extra=float(a[3][-1] - b[3][-1]))


if __name__ == "__main__":
    print(dirac_from_boosts(), boost_of_moments(), pauli_identity())
    print(hydrogen(2.00231930436118))
    print([(n, neutron_level(n, 9.80507) - neutron_level(1, 9.80507)) for n in (3, 4, 6)], neutron_level(6, 9.804925) - neutron_level(1, 9.804925), neutron_height(1, 9.80507))
    print(moments())
