"""Blurred pair energies and the test for two places each.

Everything is in units of the blur length: r = distance / R0 for the even ball,
r = distance / sigma for the Gaussian.  Energies are in units of G m_A m_B / R0.
Origin: two programs of the working notes, rewritten for the paper.
"""
import math

import mpmath as mp
import numpy as np
from scipy.special import erf


def U_ball(r):
    """Pair energy of two even balls of radius 1 whose centres are r apart."""
    r = np.asarray(r, float)
    near = 1.2 - r**2 / 2 + 3 * r**3 / 16 - r**5 / 160
    return np.where(r < 2, near, 1 / np.maximum(r, 1e-12))


def V_plain(r):
    """Plain Newtonian pair energy 1/r."""
    return 1 / np.maximum(np.asarray(r, float), 1e-12)


def U_gauss(r):
    """Pair energy of two Gaussians of width 1."""
    r = np.asarray(r, float)
    return np.where(r < 1e-4, (1 - r**2 / 12) / math.sqrt(math.pi), erf(r / 2) / np.maximum(r, 1e-12))


def ratio_two(a1, a2, b1, b2, U, P):
    """Two places each: gravity entangles exactly if this number is above 1.

    It is (s_U^2 + s_P^2) / (4 [U(0)-U(a12)] [U(0)-U(b12)]).
    """
    d = lambda x, y: float(np.linalg.norm(np.asarray(x, float) - np.asarray(y, float)))
    s = lambda f: float(f(d(a1, b1)) + f(d(a2, b2)) - f(d(a1, b2)) - f(d(a2, b1)))
    u0 = float(U(0.0))
    return (s(U)**2 + s(P)**2) / (4 * (u0 - float(U(d(a1, a2)))) * (u0 - float(U(d(b1, b2)))))


def form_ball(x):
    """Fourier transform of an even ball of radius 1 and mass 1."""
    return 3 * (math.sin(x) - x * math.cos(x)) / x**3 if x > 1e-2 else 1 - x * x / 10 + x**4 / 280


# The same three functions for arithmetic with 30 digits (used for the limiting distances).
mp.mp.dps = 30
MP = {
    "ball": lambda r: mp.mpf(6) / 5 - r**2 / 2 + 3 * r**3 / 16 - r**5 / 160 if r < 2 else 1 / r,
    "plain": lambda r: 1 / r,
    "gauss": lambda r: mp.erf(r / 2) / r if r > mp.mpf("1e-12") else 1 / mp.sqrt(mp.pi),
}
# U(0) and the strength u2 of the parabola at the origin, U(r) = U(0) - u2 r^2/2 + ...
MP_ORIGIN = {
    "ball": (mp.mpf(6) / 5, mp.mpf(1)),
    "gauss": (1 / mp.sqrt(mp.pi), 1 / (6 * mp.sqrt(mp.pi))),
}
