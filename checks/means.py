"""Referee's own check of Proposition 2 for two bodies at once, noise shared by both included.  Uses nothing from code/.

Two particles on a line with masses 1 and 2.5 and a Gaussian pair energy K(r) = exp(-r^2/2).  The new term multiplies rho(x, x') by
-Lambda = -(1/2) sum over charges of K, with the masses as charges at x and minus the masses at x'.  Its share in the change of the
probabilities, of <p_1>, <p_2> and <p_1 p_2> and of <p_i^2> is worked out on a mixed, entangled state."""
import numpy as np

n, box = 40, 13.0
x = (np.arange(n) - n / 2) * box / n
m = (1.0, 2.5)
K = lambda r: np.exp(-r * r / 2)
rng = np.random.default_rng(3)
X1, X2 = np.meshgrid(x, x, indexing="ij")
rho = np.zeros((n * n, n * n), complex)
for w in (.5, .3, .2):                                       # three pure states, each a sum of two shifted packets
    psi = 0
    for _ in range(2):
        a, b, p, q = rng.uniform(-1, 1, 4)
        psi = psi + np.exp(-(X1 - a)**2 / 1.6 - (X2 - b)**2 / 1.3 + .3 * X1 * X2 / 2 + 1j * (p * X1 + q * X2))
    v = psi.ravel() / np.linalg.norm(psi)
    rho += w * np.outer(v, v.conj())
P1, P2 = X1.ravel(), X2.ravel()
pos = [(m[0], P1[:, None]), (m[1], P2[:, None]), (-m[0], P1[None]), (-m[1], P2[None])]
Lam = .5 * sum(a * b * K(s - t) for a, s in pos for b, t in pos)
new = -Lam * rho
k = 2 * np.pi * np.fft.fftfreq(n, box / n)
F = np.fft.fft(np.eye(n), axis=0) / n**.5
one = F.conj().T @ np.diag(k) @ F
p = [np.kron(one, np.eye(n)), np.kron(np.eye(n), one)]
tr = lambda *a: np.trace(np.linalg.multi_dot(a) if len(a) > 2 else a[0] @ a[1]).real
print("largest change of a probability:", np.abs(np.diag(new)).max())
print("change of <p1>, <p2>:", tr(p[0], new), tr(p[1], new), "  for scale <p1>, <p2>:", tr(p[0], rho), tr(p[1], rho))
for i in (0, 1):
    print(f"change of <p{i + 1}^2>: {tr(p[i] @ p[i], new):.6f}   expected from body {i + 1} alone, m^2 |K''(0)|: {m[i]**2:.6f}")
