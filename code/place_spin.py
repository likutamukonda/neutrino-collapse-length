"""Checks behind Section 2 (place and spin) and Appendix A (the dictionary) of paper 1.

These are known results. The program only confirms that the formulas as printed in the paper hold,
in the conventions of the paper, and prints how closely they hold.

1. N + iJ moves as one complex vector.  M^{mu nu} is any antisymmetric tensor (mass moment and angular
   momentum together), with N_k = M^{k0} and J_k = (1/2) eps_{kij} M^{ij}.  Under a Lorentz map Lambda,
   M -> Lambda M Lambda^T.  If N + iJ moves complex-linearly, there is one complex 3x3 matrix W with
   W W^T = 1 and det W = 1 that does it, and a push of rapidity eta along e3 is W = rotation about e3 by
   the imaginary angle -i eta (or +i eta for the conjugate N - iJ).
2. The spacetime algebra.  Dirac matrices with metric (+,-,-,-); I = g0 g1 g2 g3; sigma_k = g_k g0;
   quaternion units q_k = -I sigma_k.  The eight elements 1, I, sigma_k, I sigma_k have the same
   multiplication table as 1, i, Pauli sigma_k, i Pauli sigma_k in the 2x2 complex matrices.  A push rotor
   exp(sigma_3 eta/2) equals the turn rotor exp(q_3 theta/2) at theta = I eta.
"""
import itertools

import numpy as np
from scipy.linalg import expm

RNG = np.random.default_rng(20261229)
EPS = np.zeros((3, 3, 3))
for i, j, k in itertools.permutations(range(3)):
    EPS[i, j, k] = np.linalg.det(np.eye(3)[[i, j, k]])
ETA = np.diag([1.0, -1, -1, -1])


def lorentz(rot, boost):
    """4x4 Lorentz map exp(rot.L + boost.K) acting on upper-index vectors"""
    A = np.zeros((4, 4))
    for k in range(3):
        A[0, k + 1] = A[k + 1, 0] = boost[k]
        for i in range(3):
            for j in range(3):
                A[i + 1, j + 1] -= EPS[k, i, j] * rot[k]
    return expm(A)


def NJ(M):
    N = np.array([M[k + 1, 0] for k in range(3)])
    J = np.array([0.5 * np.einsum("ij,ij", EPS[k], M[1:, 1:]) for k in range(3)])
    return N, J


def from_NJ(N, J):
    M = np.zeros((4, 4))
    for k in range(3):
        M[k + 1, 0], M[0, k + 1] = N[k], -N[k]
    M[1:, 1:] = np.einsum("kij,k->ij", EPS, J)
    return M


def complex_vector_check(trials=40):
    """largest gap from complex-linear motion of N + iJ, of W from complex orthogonality, and of the
    push from a turn by an imaginary angle"""
    worst_lin, worst_orth, worst_push = 0.0, 0.0, 0.0
    for _ in range(trials):
        L = lorentz(RNG.normal(size=3), RNG.normal(size=3))
        move = lambda N, J: NJ(L @ from_NJ(N, J) @ L.T)
        W = np.zeros((3, 3), complex)
        for k in range(3):
            e = np.eye(3)[k]
            n1, j1 = move(e, 0 * e)          # image of F = e_k
            n2, j2 = move(0 * e, e)          # image of F = i e_k
            W[:, k] = n1 + 1j * j1
            worst_lin = max(worst_lin, np.abs((n2 + 1j * j2) - 1j * W[:, k]).max())
        N, J = RNG.normal(size=3), RNG.normal(size=3)
        n, j = move(N, J)
        worst_lin = max(worst_lin, np.abs((n + 1j * j) - W @ (N + 1j * J)).max())
        worst_orth = max(worst_orth, np.abs(W @ W.T - np.eye(3)).max(), abs(np.linalg.det(W) - 1))
    # a push along e3 against a turn about e3 by an imaginary angle
    for eta in (0.3, 1.0, 2.5):
        L = lorentz(np.zeros(3), np.array([0, 0, eta]))
        W = np.zeros((3, 3), complex)
        for k in range(3):
            n1, j1 = NJ(L @ from_NJ(np.eye(3)[k], np.zeros(3)) @ L.T)
            W[:, k] = n1 + 1j * j1
        best = min(np.abs(W - rot3(th)).max() for th in (1j * eta, -1j * eta))
        worst_push = max(worst_push, best)
    sign = "-i eta" if np.abs(W - rot3(-1j * eta)).max() < 1e-9 else "+i eta"
    return worst_lin, worst_orth, worst_push, sign


def rot3(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], complex)


# ---------------------------------------------------------------- the spacetime algebra in Dirac matrices
P = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]
Z2, E2 = np.zeros((2, 2)), np.eye(2)
GAMMA = [np.block([[E2, Z2], [Z2, -E2]]).astype(complex)] + [np.block([[Z2, p], [-p, Z2]]) for p in P]


def algebra_check():
    g0, g1, g2, g3 = GAMMA
    one = np.eye(4)
    worst = max(np.abs(GAMMA[m] @ GAMMA[n] + GAMMA[n] @ GAMMA[m] - 2 * ETA[m, n] * one).max()
                for m in range(4) for n in range(4))                       # Clifford relations
    I = g0 @ g1 @ g2 @ g3
    sig = [GAMMA[k + 1] @ g0 for k in range(3)]
    q = [-I @ s for s in sig]
    checks = [I @ I + one, sig[0] @ sig[1] @ sig[2] - I]
    checks += [s @ s - one for s in sig] + [x @ x + one for x in q]
    checks += [q[0] @ q[1] - q[2], q[1] @ q[2] - q[0], q[2] @ q[0] - q[1]]
    checks += [I @ s - s @ I for s in sig] + [I @ g + g @ I for g in GAMMA]
    worst = max([worst] + [np.abs(c).max() for c in checks])
    # same multiplication table as the 2x2 complex matrices
    big = [one, I] + sig + [I @ s for s in sig]
    small = [E2, 1j * E2] + P + [1j * p for p in P]

    def coords(basis, X):
        A = np.array([np.concatenate([b.real.ravel(), b.imag.ravel()]) for b in basis]).T
        x = np.concatenate([X.real.ravel(), X.imag.ravel()])
        c, *_ = np.linalg.lstsq(A, x, rcond=None)
        return c, np.abs(A @ c - x).max()

    rank = np.linalg.matrix_rank(np.array([np.concatenate([b.real.ravel(), b.imag.ravel()]) for b in big]))
    table = 0.0
    for a, b in itertools.product(range(8), repeat=2):
        cb, rb = coords(big, big[a] @ big[b])
        cs, rs = coords(small, small[a] @ small[b])
        table = max(table, rb, rs, np.abs(cb - cs).max())
    # a push rotor is a turn rotor at the imaginary angle I eta
    rotor = max(np.abs(expm(sig[2] * eta / 2) - expm(q[2] @ (I * eta) / 2)).max() for eta in (0.3, 1.0, 2.5))
    # the turn rotor R = exp(q3 theta/2) turns g1 towards g2 in R g R^~ (R^~ = reverse)
    th = 0.7
    R = expm(q[2] * th / 2)
    Rrev = expm(-q[2] * th / 2)
    g1t = R @ g1 @ Rrev
    turn = min(np.abs(g1t - (np.cos(th) * g1 + s * np.sin(th) * g2)).max() for s in (1, -1))
    # a spacetime vector x: x g0 = x0 + x.sigma, and (x g0)(x g0)^bar = (x0^2 - |x|^2)
    x = RNG.normal(size=4)
    X = sum(x[m] * GAMMA[m] for m in range(4)) @ g0
    Xbar = x[0] * one - sum(x[k + 1] * sig[k] for k in range(3))
    norm = np.abs(X @ Xbar - (x[0]**2 - x[1:] @ x[1:]) * one).max()
    return worst, int(rank), table, rotor, turn, norm


if __name__ == "__main__":
    print(complex_vector_check())
    print(algebra_check())
