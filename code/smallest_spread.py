"""How sharp can the centre of a free particle with spin 1/2 be?  Checks behind Proposition 1 (Section 2.3, Appendix B).

    python3 code/smallest_spread.py

Units: hbar = m = c = 1, so lengths are in hbar/(mc) and the length of the paper, hbar/(2mc), is 1/2.
Wave functions live over the momentum p; E = sqrt(1 + p^2); s = sigma/2 is the spin.  Three centres:

    Newton-Wigner           x = i d/dp
    centre of energy        Q = x + (p x s) / (E (E + 1))         (each observer has another one)
    frame-independent       X = x - (p x s) / (E + 1)

symbolic_checks()   with exact derivatives on two spinor wave functions: the algebra of the pushes K, which centre moves with all
                    observers (world-line condition), the commutators, and the formula for X^2 used in the proof
lowest(l, sign)     smallest value of X^2 for orbital number l and total angular momentum l + 1/2 (sign +1) or l - 1/2 (sign -1)
"""
import numpy as np
import sympy as sp
from scipy.linalg import eigh_tridiagonal

P = sp.symbols("p1 p2 p3", real=True)
E = sp.sqrt(1 + sum(p**2 for p in P))
SIGMA = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
S = [m / 2 for m in SIGMA]
PXS = [P[1] * S[2] - P[2] * S[1], P[2] * S[0] - P[0] * S[2], P[0] * S[1] - P[1] * S[0]]


def centre(g):
    """the three operators x + g(p) (p x s)"""
    return [lambda f, i=i: sp.I * f.diff(P[i]) + g * PXS[i] * f for i in range(3)]


def symbolic_checks():
    """largest gaps, at one point, for two wave functions: algebra of K, world-line condition of the three centres, commutators, X^2"""
    p1, p2, p3 = P
    q = p1**2 + p2**2 + p3**2
    waves = [sp.Matrix([sp.exp(-(q + p2**2 + p1 * p2) / 2) * (1 + p1 + sp.I * p3), sp.exp(-q / 2) * (p2 + 2 * p1 * p3 - sp.I)]),
             sp.Matrix([sp.exp(-q / 3) * (p3 - sp.I * p1 * p2), sp.exp(-(q + p3) / 2) * (2 - p1 + sp.I * p2 * p3)])]
    at = {p1: sp.Rational(3, 7), p2: -sp.Rational(5, 9), p3: sp.Rational(2, 3)}
    num = lambda M: np.abs(np.array(sp.N(M.subs(at), 20)).astype(complex)).max()
    com = lambda A, B: (lambda f: A(B(f)) - B(A(f)))
    half = sp.Rational(1, 2)
    K = [lambda f, i=i: half * (E * sp.I * f.diff(P[i]) + sp.I * (E * f).diff(P[i])) + PXS[i] * f / (E + 1) for i in range(3)]
    L = [lambda f: -sp.I * (p2 * f.diff(p3) - p3 * f.diff(p2)), lambda f: -sp.I * (p3 * f.diff(p1) - p1 * f.diff(p3)),
         lambda f: -sp.I * (p1 * f.diff(p2) - p2 * f.diff(p1))]
    H = lambda f: E * f
    kinds = dict(free=centre(-1 / (E + 1)), energy=centre(1 / (E * (E + 1))), wigner=centre(sp.Integer(0)))
    ps = sum((P[k] * S[k] for k in range(3)), sp.zeros(2, 2))
    SQ = [S[k] / E + P[k] * ps / (E * (E + 1)) for k in range(3)]              # J - Q x p, the spin about the centre of energy
    out = dict(algebra=0.0, commutator=0.0, square=0.0, free=0.0, energy=np.inf, wigner=np.inf)
    for f in waves:
        out["algebra"] = max(out["algebra"], num(com(K[0], K[1])(f) + sp.I * (L[2](f) + S[2] * f)))
        for name, X in kinds.items():
            gap = 0.0
            for i in range(3):
                for j in range(3):                                              # [X_i, K_j] = (1/2){X_j, [X_i, H]}
                    v = com(X[i], H)
                    gap = max(gap, num(com(X[i], K[j])(f) - half * (X[j](v(f)) + v(X[j](f)))))
            out[name] = max(out[name], gap) if name == "free" else min(out[name], gap)
        X, Q = kinds["free"], kinds["energy"]
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            out["commutator"] = max(out["commutator"], num(com(X[a], X[b])(f) - sp.I * SQ[c] * f),
                                    num(com(Q[a], Q[b])(f) + sp.I * SQ[c] * f / E**2))
        square = sum((X[i](X[i](f)) for i in range(3)), sp.zeros(2, 1))
        lap = sum((f.diff(p, 2) for p in P), sp.zeros(2, 1))
        sl = sum((SIGMA[k] * L[k](f) for k in range(3)), sp.zeros(2, 1))
        out["square"] = max(out["square"], num(square + lap + sl / (E + 1) - (half - 1 / (E + 1)) * f))
    return out


def lowest(l, sign=1, n=200_000):
    """smallest value of X^2 in units of (hbar/mc)^2, by finite differences in the size p of the momentum"""
    top = 60 * (l + 1)
    h = top / n
    p = np.arange(1, n) * h
    sl = l if sign > 0 else -(l + 1)
    v = l * (l + 1) / p**2 + .5 - (1 + sl) / (np.sqrt(1 + p * p) + 1)
    return eigh_tridiagonal(2 / h**2 + v, -np.ones(n - 2) / h**2, select="i", select_range=(0, 0), eigvals_only=True)[0]


if __name__ == "__main__":
    print(symbolic_checks())
    for l in (0, 1, 2, 5, 10, 30, 100):
        print("l =", l, " smallest spread in units of hbar/(2mc):", round(2 * lowest(l)**.5, 4), " bound of the proof for its square:", 1 + 4 / (2 * l + 1))
