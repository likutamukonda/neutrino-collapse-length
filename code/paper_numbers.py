"""Prints every number that stands in the text and the tables of paper 1.

    python3 code/paper_numbers.py            all parts, side by side in several processes
    python3 code/paper_numbers.py --part C   one part only

Writes code/output/paper_numbers.txt (for people), paper/generated/numbers.tex (for LaTeX, used as \\val{key})
and the bodies of the generated tables.  The paper never contains a typed number that belongs here.

Rule of the paper: a superposition of two places ends after hbar/E_G, with every mass blurred evenly over
a ball of radius R0 = hbar/(2 m c), m the mass of the lightest neutrino.
"""
import argparse
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq
from scipy.special import erf, spherical_jn

import warnings
warnings.filterwarnings("ignore", category=IntegrationWarning)     # harmless: rounding near the zeros of the form factors; part A checks the integrals
from blur import MP, MP_ORIGIN, U_ball, V_plain, form_ball, mp, ratio_two

# ---------------------------------------------------------------- constants (CODATA 2022; exact since 2019 except G and the masses)
HBAR, G, C, EV = 1.054571817e-34, 6.67430e-11, 2.99792458e8, 1.602176634e-19
AMU, YEAR = 1.66053906892e-27, 365.25 * 86400
M_ELECTRON, M_PROTON = 9.1093837139e-31, 1.67262192595e-27
# ---------------------------------------------------------------- inputs from other people's work (sources: SOURCES.md)
KATRIN_MEV = 450.0          # upper limit on the neutrino mass, 90 % confidence
BLUR_MIN = 4.5e-10          # m, lower limit on the blur, 95 %
BLUR_MAX = 1e-4             # m, largest useful blur, order of magnitude
BOSE = dict(M=1e-14, step=250e-6, centres=450e-6, time=2.5)   # kg, m, m, s
NEWTON_MIN = 52e-6          # m, shortest distance at which Newton's law has been tested
NEWTON_PLATES = (54e-6, 99e-6)   # m, thickness of the two platinum bodies of that test
NEWTON_RANGE = 27e-6        # m, 95 % limit on the range of a missing pull -exp(-r/range)/r, as quoted by Braccini and others
DESI_MEV = 23.0             # upper limit on the lightest neutrino from cosmology, 95 %, in the standard model of cosmology
PAPER3_MEV = dict(a=2.9, b=5.3, c=6.7, d=7.4)   # lightest neutrino in paper 3 of the series, draft 04: two ranges, a to b and c to d
PAPER3_MAIN = 7.07          # the same in its main solution
PAPER3_SUM = (62, 69)       # sum of the three masses in the solutions of paper 3, meV
DESI_SUM_MEV = 59.2         # upper limit on that sum, 95 %, constant dark energy, arXiv:2607.27410, Table III
CLUSTER_AMU = 1.7e5         # largest cluster seen in two places
CLUSTER_SPLIT = 133e-9      # m, distance of its two places
CLUSTER_TIME = 2 * 0.983 / 160   # s, two grating distances at the mean speed: our estimate of its time of flight

R0 = lambda mev: HBAR * C / (2 * mev * 1e-3 * EV)             # m
KG = lambda mev: mev * 1e-3 * EV / C**2                       # kg, mass of a neutrino given in meV


def measured(name):
    """the rows of data/<name>.csv as dictionaries, numbers as floats; every row names its source"""
    def num(v):
        try:
            return float(v)
        except ValueError:
            return v
    with open(os.path.join(HERE, "..", "data", name + ".csv"), newline="") as f:
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def tex(x, digits=3):
    """number as LaTeX, with a power of ten when it is very large or very small"""
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    if -3 <= e < 5:
        s = f"{x:.{max(digits - 1 - e, 0)}f}"
        return s
    m = f"{x / 10**e:.{digits - 1}f}"
    if float(m) >= 10:
        m, e = f"{x / 10**(e + 1):.{digits - 1}f}", e + 1
    return rf"{m}\times 10^{{{e}}}"


def rounded(x):
    """one digit and zeros, with a thin space for the thousands"""
    e = 10**math.floor(math.log10(x))
    return f"{round(x / e) * e:,.0f}".replace(",", r"\,")


class Out:
    """collects lines for people and values for LaTeX"""

    def __init__(self):
        self.lines, self.vals, self.tables = [], {}, {}

    def say(self, s):
        self.lines.append(s)

    def val(self, key, x, digits=3, text=None):
        assert key not in self.vals, key
        self.vals[key] = text if text is not None else tex(x, digits)
        self.say(f"   {key:<28} = {self.vals[key]:<22} ({float(x)!r})")


def E_G(M, a, R, d):
    """gravitational energy of the difference: an even ball (mass M, radius a) in two places d apart, blurred over R"""
    L = max(a, R)                                          # unit of length of the integral, so that it converges in every case
    s = d / L
    sinc = lambda k: math.sin(k * s) / (k * s) if k * s > 1e-6 else 1.0
    f = lambda k: (form_ball(k * a / L) * form_ball(k * R / L))**2 * (1 - (sinc(k) if s < 1e3 else 0.0))
    v = sum(quad(f, lo, hi, limit=1000)[0] for lo, hi in ((0, 10), (10, 60), (60, 200)))
    return G * M * M / L * 2 / math.pi * v


# ================================================================ A: checks of the building blocks
def part_A(o):
    o.say("A. Checks of the building blocks")
    worst = 0
    for r in (0.0, 0.3, 1.0, 1.7, 2.0, 2.5, 6.0):
        f = lambda k: form_ball(k)**2 * (math.sin(k * r) / (k * r) if k * r > 1e-9 else 1.0)
        v = 2 / math.pi * sum(quad(f, lo, lo + 20, limit=400)[0] for lo in range(0, 300, 20))
        worst = max(worst, abs(v - float(U_ball(r))))
    o.val("checkUball", worst, 1)
    o.say("   largest gap between the closed form of U and its Fourier integral, at seven distances")
    M, R = 1e-14, R0(5.0)
    p = G * M * M / R * (1.2 - float(U_ball(3.0)))
    o.val("checkEGpoint", abs(E_G(M, 1e-4 * R, R, 3 * R) / p - 1), 1)
    o.say("   relative gap between E_G of a very small ball and G m^2 [U(0) - U(d)] / R0")
    assert worst < 1e-5 and abs(E_G(M, 1e-4 * R, R, 3 * R) / p - 1) < 1e-5


# ================================================================ B: the blur length
def part_B(o):
    o.say("B. The blur length")
    o.val("Rcoef", R0(1.0) * 1e6, 4)
    o.say("   R0 in micrometres for a lightest neutrino of 1 meV; it falls as 1/m")
    o.val("Rkatrin", R0(KATRIN_MEV) * 1e6, 2)
    o.val("KATRINmeV", KATRIN_MEV, 3)
    o.val("Relectron", HBAR / (2 * M_ELECTRON * C), 2)
    o.val("Rproton", HBAR / (2 * M_PROTON * C), 2)
    o.val("mAtBlurMax", R0(1.0) / BLUR_MAX, 2)
    o.say("   mass in meV at which R0 reaches the largest useful value, 1e-4 m")
    o.val("RkatrinOverLimit", R0(KATRIN_MEV) / BLUR_MIN, 2)
    o.say("   the smallest blur that KATRIN leaves open, over the lower limit on the blur")
    o.val("Rdesi", R0(DESI_MEV) * 1e6, 2)
    o.val("DESImeV", DESI_MEV, 2)
    o.say("   the blur at the cosmological limit on the lightest neutrino, um")
    for k, m in PAPER3_MEV.items():
        o.val(f"pthree:{k}", m, 2)
    o.val("pthree:main", PAPER3_MAIN, 3)
    o.val("pthree:sumlo", PAPER3_SUM[0], 2)
    o.val("pthree:sumhi", PAPER3_SUM[1], 2)
    o.val("DESInew", DESI_SUM_MEV, 3)
    o.val("pthreeR:main", R0(PAPER3_MAIN) * 1e6, 2)
    o.val("pthreeR:lo", R0(PAPER3_MEV["d"]) * 1e6, 2)
    o.val("pthreeR:hi", R0(PAPER3_MEV["a"]) * 1e6, 2)
    o.say("   lightest neutrino in paper 3 of the series (meV, inputs), and the smearing length that belongs to it, um")
    o.val("ballrms", math.sqrt(5 / 3), 3)
    o.say("   radius of an even ball over its root mean square distance from the centre: the ball that spreads as much as the sharpest centre")
    o.val("Ufar", 1.2, 2)
    o.val("blurmin", BLUR_MIN, 2)
    o.val("blurmax", BLUR_MAX, 1)
    o.say("   the two limits of others on the blur, in metres (inputs, see SOURCES.md)")


# ================================================================ C: the limiting distances for two places each
KERNELS = (("ballplain", "Even ball, plain pull", "ball", "plain"),
           ("ballblur", "Even ball, pull blurred too", "ball", "ball"),
           ("gaussblur", "Gaussian blur, pull blurred too", "gauss", "gauss"))


def last_root(f, lo, hi, n=300):
    """the largest x at which f falls from above 1 to below 1"""
    xs = np.linspace(lo, hi, n)
    v = [float(f(mp.mpf(float(x)))) - 1 for x in xs]
    k = [i for i in range(n - 1) if v[i] > 0 >= v[i + 1]][-1]
    return brentq(lambda x: float(f(mp.mpf(float(x)))) - 1, xs[k], xs[k + 1], xtol=1e-13)


def borders(U, P):
    u, p, (u0, u2) = MP[U], MP[P], MP_ORIGIN[U]
    D = mp.diff
    return {
        "line": last_root(lambda x: (D(u, x, 2)**2 + D(p, x, 2)**2) / u2**2, .05, 3),
        "side": last_root(lambda x: ((D(u, x) / x)**2 + (D(p, x) / x)**2) / u2**2, .05, 3),
        "sidefar": last_root(lambda x: (u(x)**2 + p(x)**2) / u0**2, .05, 4),
        "mid": last_root(lambda x: 2 * (D(u, x)**2 + D(p, x)**2) / (u2 * (u0 - u(2 * x))), .05, 4),
    }


def part_C(o):
    o.say("C. Two places each: largest distance of the nearest places at which gravity can entangle")
    o.say("   in units of R0 for the ball and of sigma for the Gaussian; limits of vanishing or of endless steps")
    b = {}
    for key, name, U, P in KERNELS:
        b[key] = borders(U, P)
        o.say(f"   {name}")
        for a in ("line", "side", "sidefar", "mid"):
            o.val(f"{key}:{a}", b[key][a], 7 if key == "gaussblur" and a == "sidefar" else (6 if key == "gaussblur" else 5))
    rows = (("line", "In line, small steps"), ("side", "Side by side, small steps"),
            ("sidefar", "Side by side, far apart steps"), ("mid", "Small step in the middle of the other's two positions"))
    o.tables["arrangements"] = "\n".join(
        f"{t} & " + " & ".join(rf"\val{{{k}:{a}}}" for k, *_ in KERNELS) + r" \\" for a, t in rows)
    o.say("   the middle arrangement with a step (between the two places in the middle) of 0.05, 0.1, 0.25, 0.5 R0 (even ball, plain pull)")
    for s, w in ((.05, "005"), (.1, "010"), (.25, "025"), (.5, "050")):
        f = lambda x: ratio_two((0, 0, -s / 2), (0, 0, s / 2), (0, 0, -x), (0, 0, x), U_ball, V_plain) - 1
        xs = np.linspace(s / 2 + .3, 3, 600)
        v = [f(x) for x in xs]
        k = [i for i in range(len(xs) - 1) if v[i] > 0 >= v[i + 1]][-1]
        o.val(f"midstep{w}", brentq(f, xs[k], xs[k + 1]) - s / 2, 4)
    o.val("wave", 4 * math.pi / math.log(2), 3)
    o.say("   a wave on both sheets entangles them if it is longer than this many times the distance (4 pi / ln 2)")
    # thin wide plates in two places each: the energy of a pair of plates falls as -(distance), whatever the blur
    f = lambda d: 2 * (abs(1 + d) + abs(1 - d) - 2 * abs(d))**2 - 4       # Corollary 2 with U = V = -|z|, step 1
    o.val("plates", brentq(f, .05, .95), 3)
    assert abs(brentq(f, .05, .95) - (1 - 2**-.5)) < 1e-9
    o.say("   two wide thin plates whose places interleave: limiting distance over the step, by our condition; Layton and Panella give 1 - 1/sqrt 2")


# ================================================================ D: the table over the mass of the lightest neutrino
MASSES = (.1, .5, 1, 2, 5, 10, 30, 450)


def part_D(o):
    o.say("D. How fast things settle, against the mass of the lightest neutrino")
    x1, x2 = (last_root(f, .5, 3) for f in _border_functions())
    rows = []
    for m in MASSES:
        R = R0(m)
        k = f"{m:g}".replace(".", "p")
        t = lambda M, a, d: HBAR / E_G(M, a, R, d)
        ball = lambda rho, a: 4 / 3 * math.pi * a**3 * rho
        q = dict(R=R * 1e6, line=x1 * R * 1e6, best=x2 * R * 1e6,
                 crystal=t(BOSE["M"], .88e-6, BOSE["step"]), droplet=t(ball(1000, 1e-6), 1e-6, 1.0))
        for n, v in q.items():
            o.val(f"{n}:{k}", v, {"R": 3, "line": 3, "best": 3}.get(n, 2))
        rows.append(f"{m:g} & " + " & ".join(rf"$\val{{{n}:{k}}}$" for n in q) + r" \\")
        if m in (.5, 1, 5, 30):
            o.val(f"pointer:{k}", t(1e-9, 6e-5, 1.0), 1)
            o.val(f"cluster:{k}", t(CLUSTER_AMU * AMU, 4e-9, 1.0) / YEAR, 1)
            o.val(f"clusterclose:{k}", t(CLUSTER_AMU * AMU, 4e-9, CLUSTER_SPLIT) / YEAR if m > 5 else
                  2 * HBAR * R**3 / (G * (CLUSTER_AMU * AMU * CLUSTER_SPLIT)**2) / YEAR, 1)
    o.tables["settling"] = "\n".join(rows)
    o.say("   crystal: 1e-14 kg, radius 0.88 um, places 250 um apart; droplet: water, radius 1 um, places far apart (1 m)")
    o.say("   pointer: 1e-9 kg, radius 60 um, far apart, seconds; cluster: 170 000 u, radius 4 nm, far apart, years; clusterclose: the same in places 133 nm apart, as in the experiment")
    o.val("clusterflight", CLUSTER_TIME * 1e3, 2)
    o.say("   estimate of the flight time of that cluster, ms")
    o.val("crystalradius", (3 * BOSE["M"] / (4 * math.pi * 3500))**(1 / 3) * 1e6, 2)
    o.say("   radius of a ball of diamond (3500 kg/m^3) of 1e-14 kg, um")
    for m in (1.0, 5.0):
        o.val(f"smallstep:{m:g}", 2 * HBAR * R0(m)**3 / (G * (4 / 3 * math.pi * 1e-15)**2 * 1e-12), 2)
    o.say("   the droplet of 1 um radius in places 1 um apart, seconds (formula for small steps)")


def _border_functions():
    u, p, (u0, u2) = MP["ball"], MP["plain"], MP_ORIGIN["ball"]
    D = mp.diff
    return (lambda x: (D(u, x, 2)**2 + D(p, x, 2)**2) / u2**2,
            lambda x: 2 * (D(u, x)**2 + D(p, x)**2) / (u2 * (u0 - u(2 * x))))


# ================================================================ R: the rule (Section 3) and the softness of the upper limit (Section 4)
SECONDS_AGE, C_WATER = 13.8e9 * 365.25 * 86400, 4186.0   # s (rounded age of the universe), J/(kg K)
PLATE = dict(side=246e-6, atoms_per_cell=2, cell=2.46e-10, step=4)          # graphene plate of Figurato and others
EYE_TIME = 0.01                                                            # s, their resolving time of the eye


def plate_energy(L, sigma, R, d, n=60):
    """E_G of a square plate (side L, mass per area sigma) in two places d apart along one side, blurred over balls of radius R"""
    x, w = np.polynomial.legendre.leggauss(n)
    # density of the difference vector of two points of a square: product of two triangles; polar-free Gauss rule on [0, L]
    t, wt = L * (x + 1) / 2, L * w / 2
    # finer near zero, where the pair energy has its peak: substitution t = L s^3
    s = (x + 1) / 2
    t, wt = L * s**3, L * w / 2 * 3 * s**2
    X, Y = np.meshgrid(t, t, indexing="ij")
    W = np.outer(wt * (L - t), wt * (L - t))
    u = lambda r: U_ball(r / R) / R
    near = 4 * np.sum(W * u(np.hypot(X, Y)))
    far = 2 * np.sum(W * (u(np.hypot(d + X, Y)) + u(np.hypot(d - X, Y))))
    return G * sigma**2 * (near - far)


def plate_time_theirs(R):
    """seconds until that plate settles as its authors calculate it: Gaussian blur of width R for each axis, energy 8 pi times ours"""
    a = PLATE["cell"]
    sigma = PLATE["atoms_per_cell"] * 12.011 * AMU / (math.sqrt(3) / 2 * a * a)
    L = PLATE["side"]
    x, w = np.polynomial.legendre.leggauss(80)
    s = (x + 1) / 2
    t, wt = L * s**3, L * w / 2 * 3 * s**2
    X, Y = np.meshgrid(t, t, indexing="ij")
    W = np.outer(wt * (L - t), wt * (L - t))
    u = lambda r: erf(r / (2 * R)) / r                      # two Gaussians of width R
    D = PLATE["step"] * L
    e = 4 * np.sum(W * u(np.hypot(X, Y))) - 2 * np.sum(W * (u(np.hypot(D + X, Y)) + u(np.hypot(D - X, Y))))
    return HBAR / (8 * math.pi * G * sigma**2 * e)


def drop_blur():
    """the largest blur at which a water drop 25 um across, in places 100 um apart, settles within EYE_TIME"""
    a = 12.5e-6
    md = 4 / 3 * math.pi * a**3 * 1000
    return brentq(lambda R: HBAR / E_G(md, a, R, 1e-4) - EYE_TIME, 2e-4, 2e-2)


NUCLEON_COMPTON = 2 * math.pi * HBAR / (M_PROTON * C)      # m, 2 pi hbar / m c, the choice discussed by Bahrami and others
ATOM = dict(mass=132.905 * AMU, split=1.9e-6, time=70.0)   # caesium, longest-lived superposition (Panda and others)


def water_energy(M, R, grains=False):
    """E_G of a water ball of mass M in two places far apart; grains: count each oxygen nucleus as a ball of its own as well"""
    e = E_G(M, (3 * M / (4 * math.pi * 1000))**(1 / 3), R, 1.0)
    if grains:                                             # needed when the blur is much smaller than the distance of the atoms
        e += M / (18 * AMU) * E_G(16 * AMU, 1.2e-15 * 16**(1 / 3), R, 1e-9)
    return e


def part_R(o):
    o.say("R. The rule: normalization, heat, and how soft the largest useful blur is")
    o.val("eightpi", 8 * math.pi, 3)
    o.say("   the collapse energy in the normalization of Donadi and of Figurato and others over ours")
    heat = lambda R: 1.5 * G * HBAR / R**3
    for m in (1.0, 5.0, KATRIN_MEV):
        k = f"{m:g}"
        o.val(f"heat:{k}", heat(R0(m)), 1)
    o.say("   heat that the rule puts into any matter, W/kg: 3 G hbar / (2 R0^3)")
    # independent check: second derivative of the decay rate at zero distance, by finite differences
    m, R = 1e-14, R0(5.0)
    h = 1e-3
    rate = lambda x: G * m * m / (HBAR * R) * float(MP_ORIGIN["ball"][0] - MP["ball"](mp.mpf(x)))
    lam = rate(h) / (h * R)**2
    assert abs(3 * lam * HBAR**2 / m**2 / heat(R) - 1) < 1e-3
    o.val("warm:450", heat(R0(KATRIN_MEV)) * SECONDS_AGE / C_WATER, 1)
    o.say("   the same at KATRIN's limit as the warming of water over the age of the universe, K")
    o.val("radcut:450", (BLUR_MIN / R0(KATRIN_MEV))**3, 1)
    o.say("   radiation goes as 1/R0^3: at KATRIN's limit it is at most this fraction of what the detectors exclude")
    o.val("nucleonblur", NUCLEON_COMPTON, 2)
    for tag, M, d in (("clusterothers", CLUSTER_AMU * AMU, None), ("bosebody", BOSE["M"], None)):
        for name, R, gr in (("nucleon", NUCLEON_COMPTON, True), ("min", BLUR_MIN, False), ("ours", R0(5.0), False)):
            o.val(f"{tag}:{name}", HBAR / water_energy(M, R, gr) / (YEAR if tag == "clusterothers" else 1.0), 1)
    o.say("   a water ball with the mass of the largest cluster (years) and of the proposal (seconds), places far apart, for the blur of")
    o.say("   a nucleon's Compton wavelength, for the smallest blur the radiation searches allow, and for ours at 5 meV")
    o.val("atom:ours", 2 * HBAR * R0(5.0)**3 / (G * (ATOM["mass"] * ATOM["split"])**2) / YEAR, 1)
    o.say("   caesium atom in places 1.9 um apart, ours at 5 meV, years")
    a = PLATE["cell"]
    sigma = PLATE["atoms_per_cell"] * 12.011 * AMU / (math.sqrt(3) / 2 * a * a)
    L = PLATE["side"]
    M = sigma * L * L
    o.val("plate:mass", M, 2)
    t = lambda R, f=1.0: HBAR / (f * plate_energy(L, sigma, R, PLATE["step"] * L))
    o.val("plate:ours0", t(1e-7), 1)
    o.val("plate:theirs0", t(1e-7, 8 * math.pi), 1)
    o.val("plate:theirs100", t(1e-4, 8 * math.pi), 1)
    o.val("plate:ours100", t(1e-4), 1)
    assert abs(plate_energy(L, sigma, 1e-7, 4 * L, 90) / plate_energy(L, sigma, 1e-7, 4 * L, 60) - 1) < 2e-3
    o.say("   the graphene plate of Figurato and others (246 um wide, places 4 widths apart), seconds until it settles:")
    o.say("   ours at a vanishing blur (0.1 um), theirs there, theirs at a blur of 1e-4 m, ours at 1e-4 m")
    o.val("plate:gauss100", plate_time_theirs(1e-4), 1)
    o.val("plate:gaussR", brentq(lambda R: plate_time_theirs(R) - EYE_TIME, 5e-5, 5e-4), 2)
    o.say("   the same plate with their factor and their Gaussian blur: seconds at 1e-4 m, and the blur in metres at which it needs 0.01 s")
    r = drop_blur()
    o.val("drop:R", r * 1e3, 2)
    o.val("drop:m", R0(1.0) / r, 1)
    o.say("   a water drop 25 um across in places 100 um apart settles within 0.01 s up to this blur (mm), so down to this neutrino mass (meV)")


# ================================================================ E: the proposal of Bose and others
def lowest_pt(R, P=V_plain, rule=True, time=None, side=False):
    """lowest eigenvalue of the partial transpose for the proposal after its running time (below zero: entangled); in line, or with the
    two steps side by side and the nearest places as far apart as in line"""
    s, c = BOSE["step"], BOSE["centres"]
    a, b = np.array([0, s]) / R, np.array([c, c + s]) / R       # places in the plane as complex numbers
    if side:
        a, b = np.array([0, 1j * s]) / R, np.array([c - s, c - s + 1j * s]) / R
    k = G * BOSE["M"]**2 / (HBAR * R) * (BOSE["time"] if time is None else time)
    U = lambda x: float(U_ball(abs(x)))
    W = lambda x: float(P(abs(x)))
    rho = np.zeros((2, 2, 2, 2), complex)
    for i in range(2):
        for j in range(2):
            for p in range(2):
                for q in range(2):
                    L = (2.4 - U(a[i] - a[p]) - U(b[j] - b[q]) + U(a[i] - b[j]) + U(a[p] - b[q])
                         - U(a[i] - b[q]) - U(a[p] - b[j])) if rule else 0.0
                    rho[i, j, p, q] = .25 * np.exp(k * (1j * (W(a[i] - b[j]) - W(a[p] - b[q])) - L))
    return np.linalg.eigvalsh(rho.transpose(0, 3, 2, 1).reshape(4, 4))[0]


def newton_blur():
    """Two flat plates with a gap: a pair energy -G m m f(r) gives two sheets at the distance z the force 2 pi G s1 s2 z f(z).
    Returns the share of the force that a pull weakened by -exp(-r/NEWTON_RANGE)/r would miss at the smallest gap, and the blur R0
    of the even ball that misses the same share.  An estimate: the real bodies have a pattern of slots."""
    x, w = np.polynomial.legendre.leggauss(60)
    t1, t2 = (h / 2 * (x + 1) for h in NEWTON_PLATES)
    z = NEWTON_MIN + t1[:, None] + t2[None]
    W = np.outer(w, w) / 4
    share = float(np.sum(W * np.exp(-z / NEWTON_RANGE)))
    ball = lambda R: float(np.sum(W * (1 - z / R * U_ball(z / R))))
    return share, brentq(lambda R: ball(R) - share, NEWTON_MIN / 2 * 1.001, 1e-3)


def part_E(o):
    o.say("E. The proposal of Bose and others: 1e-14 kg, steps of 250 um, centres 450 um apart, 2.5 s")
    s, c = BOSE["step"], BOSE["centres"]
    line = lambda R, P: ratio_two((0, 0, 0), (0, 0, s / R), (0, 0, c / R), (0, 0, (c + s) / R), U_ball, P)
    side = lambda R, P: ratio_two((0, 0, 0), (s / R, 0, 0), (0, 0, c / R), (s / R, 0, c / R), U_ball, P)
    near = lambda R, P: ratio_two((0, 0, 0), (s / R, 0, 0), (0, 0, (c - s) / R), (s / R, 0, (c - s) / R), U_ball, P)
    for tag, f, P in (("line", line, V_plain), ("side", side, V_plain), ("near", near, V_plain), ("lineblur", line, U_ball)):
        r = brentq(lambda R: f(R, P) - 1, 5e-5, 5e-3)
        o.val(f"boseR:{tag}", r * 1e6, 3)
        o.val(f"boseM:{tag}", R0(1.0) / r, 2)
    o.say("   blur in micrometres above which gravity entangles there, and the mass of the lightest neutrino in meV below which")
    o.say("   line: as proposed; side: steps side by side, centres 450 um apart; near: side by side, nearest places 200 um apart as in the proposal")
    o.val("boseNoRule", lowest_pt(1e-4, rule=False), 2)
    o.val("boseNoRuleNear", lowest_pt(1e-4, rule=False, side=True), 2)
    o.say("   the same number without the rule for the proposal in line, and for steps side by side with the nearest places 200 um apart")
    rows, sign = [], {}
    for m in (.05, .1, .2, .3, .4, .5, 1.0, 5.0):
        v = lowest_pt(R0(m))
        sign[m] = v
        rows.append(f"{m:g} meV {v:+.5f}")
    o.say("   lowest number of the partial transpose after 2.5 s (below zero: entangled): " + "; ".join(rows))
    edge = brentq(lambda m: lowest_pt(R0(m)), .3, .4)
    o.val("boseMtime", edge, 3)
    o.say("   the mass at which that number is zero after 2.5 s, by the full matrix and not by the criterion")
    m1 = brentq(lambda m: HBAR / E_G(BOSE["M"], .88e-6, R0(m), s) - BOSE["time"], .3, 5)
    o.val("boseSingle", m1, 2)
    o.say("   the mass in meV at which one of these crystals alone settles after just 2.5 s")
    best = last_root(_border_functions()[1], .5, 3)
    o.val("closest200", R0(1.0) * best / (c - s), 2)
    o.say("   below this mass in meV two places each can entangle at all when nothing comes closer than 200 um (best arrangement)")
    o.val("newton:m", 2 * R0(1.0) / NEWTON_MIN, 2)
    o.say("   mass in meV at which the blurred pull starts to differ from 1/r at 52 um, 2 R0 = 52 um")
    share, r = newton_blur()
    o.val("newton:share", 100 * share, 2)
    o.val("newton:R", r * 1e6, 2)
    o.val("newton:mlimit", R0(1.0) / r, 2)
    o.say("   blurred pull between two flat plates 52 um apart: percent of the force that may be missing (from the published limit on a range of")
    o.say("   27 um), the blur in um at which the even ball takes away as much, and the mass in meV below which the blur is larger")
    o.val("newton:1", 2 * R0(1.0) * 1e6, 3)
    o.say("   2 R0 in um at 1 meV")
    o.val("bosePhase", G * BOSE["M"]**2 * BOSE["time"] / (HBAR * (c - s)), 2)
    o.say("   phase of the nearest pair after 2.5 s, in radians")


# ================================================================ F: two wide discs
def disc_ratio(m, N=7):
    """width over distance at which two coaxial discs, far apart in blurs, become entangled; m is the symmetry sector"""
    ls = [l for l in range(m, m + 2 * N, 2) if l > 0]

    def low(dl):
        M = np.zeros((len(ls), len(ls)))
        for i, l in enumerate(ls):
            for j, n in enumerate(ls[: i + 1]):
                f = lambda k: math.exp(-k * dl) * spherical_jn(l, k) * spherical_jn(n, k)
                top = min(60 / dl, 200)
                v = sum(quad(f, x, min(x + 25, top), limit=200)[0] for x in np.arange(0, top, 25))
                M[i, j] = M[j, i] = 2 / math.pi * math.sqrt((2 * l + 1) * (2 * n + 1)) * v
        return math.sqrt(2) * np.linalg.eigvalsh(M)[-1] - 1

    return 2 / brentq(low, .04, 1.0, xtol=1e-5)


def part_F(o):
    o.say("F. Two wide discs facing each other, much farther apart than the blur")
    for m in (1, 0, 2):
        o.val(f"disc:{m}", disc_ratio(m), 3)
    o.say("   width over distance needed in the sectors m = 1 (the first to entangle), 0 and 2")


def part_W(o):
    from discs import width
    o.say("W. Two discs of places at any distance, pattern cos(phi): the smallest width that is enough, in blurs")
    for d in (1.5, 2, 5):
        k = f"{d:g}".replace(".", "p")
        v, v2 = width(d, V_plain), width(d, V_plain, per=2.4)
        assert abs(v2 / v - 1) < .015
        o.val(f"discwidth:{k}", v2, 3)


# ================================================================ H: many places in line
def part_H(o):
    from long_lines import border, places_border
    o.say("H. Many places in line, the first mass left of the second, even ball: largest distance of the nearest places")
    for tag, P in (("plain", V_plain), ("blur", U_ball)):
        o.val(f"row:{tag}", places_border(16, .1, P), 3)
        o.say("   rows of single places, 16 blurs long, 0.1 blurs apart, by the condition of the theorem itself")
        r = {(h, L): border(P, h, L) for h, L in ((.2, 1e4), (.1, 1e2), (.1, 1e3), (.1, 1e4), (.1, 1e6))}
        for (h, L), v in r.items():
            o.say(f"     dense lines, cells {h} blurs, length {L:.0e} blurs: {v:.4f}")
        assert abs(r[.2, 1e4] - r[.1, 1e4]) < 5e-4
        o.val(f"line100:{tag}", r[.1, 1e2], 3)
        o.val(f"lines:{tag}", r[.1, 1e6], 4)
        o.say("   dense lines, a million blurs long; a hundred times longer changes it by less than 0.0002")


# ================================================================ S: search over two places each
def part_S(o):
    from search_two_places import KERNELS as KS, search
    o.say("S. Search over all arrangements of two places for each body: random shapes, the best improved (Nelder-Mead)")
    for key in KS:
        r, n = search(key)
        z = r[0][1].reshape(4, 3)
        d = lambda i, j: float(np.linalg.norm(z[i] - z[j]))
        near = min(d(0, 2), d(0, 3), d(1, 2), d(1, 3))
        steps = sorted((d(0, 1) / near, d(2, 3) / near))
        o.val(f"search:{key}", r[0][0], 4)
        o.say(f"   best of {n} shapes; steps of the two bodies over the distance of the nearest places: {steps[0]:.4f} and {steps[1]:.3f} (the middle arrangement has 0 and 2)")
        assert steps[0] < .02 and abs(steps[1] - 2) < .03
    o.val("search:n", n, text=str(n))


# ================================================================ P: place and spin (Section 2, Appendix A)
def part_P(o):
    from place_spin import algebra_check, complex_vector_check
    o.say("P. Place and spin: checks of known results in the conventions of the paper")
    lin, orth, push, sign = complex_vector_check()
    o.val("checkNJlinear", max(lin, 1e-16), 1)
    o.say("   largest gap from complex-linear motion of N + iJ under 40 random Lorentz maps")
    o.val("checkNJorth", max(orth, 1e-16), 1)
    o.say("   largest gap of that complex 3x3 matrix W from W W^T = 1 and det W = 1")
    o.val("checkPushTurn", max(push, 1e-16), 1)
    o.say(f"   largest gap between a push of rapidity eta and a turn by the imaginary angle {sign}")
    o.val("checkNJtrials", 40, 2, text="40")
    worst, rank, table, rotor, turn, norm = algebra_check()
    o.val("checkSTA", max(worst, table, rotor, turn, norm, 1e-16), 1)
    o.say("   largest gap in the relations of Appendix A, the two multiplication tables, the rotors and the norm")
    o.val("checkSTArank", rank, 1, text=str(rank))
    o.say("   real dimension spanned by 1, I, sigma_k, I sigma_k (8 = the even part of the algebra)")
    assert max(lin, orth, push, worst, table, rotor, turn, norm) < 1e-10 and rank == 8 and sign == "-i eta"


# ================================================================ Q: the sharpest place (Section 2.3, Appendix B)
def part_Q(o):
    from smallest_spread import lowest, symbolic_checks
    o.say("Q. The smallest spread of the frame-independent centre of a free particle with spin 1/2, all three directions together")
    c = symbolic_checks()
    gap = max(c["algebra"], c["commutator"], c["square"], c["free"])
    o.val("checkSpread", max(float(gap), 1e-16), 1)
    o.say("   largest gap in the algebra of the pushes, the world-line condition of the frame-independent centre, the commutators and X^2")
    o.val("checkOthers", float(min(c["energy"], c["wigner"])), 1)
    o.say("   how far the other two centres miss the world-line condition, at least")
    for l in (0, 1, 2, 5, 10, 100):
        v = 2 * lowest(l)**.5
        o.val(f"spread:{l}", v, 4)
        assert 1 < v**2 < 1 + 4 / (2 * l + 1)
        assert l == 0 or lowest(l, -1) > .5
    o.say("   smallest spread in units of hbar/(2mc) for the orbital numbers l = 0, 1, 2, 5, 10, 100 (total angular momentum l + 1/2)")


# ================================================================ T: the theorem against full density matrices (Section 5)
def part_T(o):
    from theorem_check import run as check
    r = check()
    o.say("T. The theorem against full density matrices, random arrangements of 2 to 4 places for each body, three kernels")
    o.val("thm:n", r["keep"], text=str(r["keep"]))
    o.say("   arrangements for which the condition holds, and as many for which it fails")
    o.val("thm:moved", r["moved"], text=str(r["moved"]))
    o.say("   arrangements for which it holds, with random motion of each body between its places and random noise of its own")
    o.say(f"   condition holds: lowest number of the partial transpose over all starts and times {r['worst_keep']:.1e}")
    o.say(f"   the same with motion {r['worst_move']:.1e}")
    o.say(f"   condition fails: every arrangement gets a negative number at a short time; the one nearest to zero {r['worst_fail']:.1e}")
    tol = 1e-13
    assert r["worst_keep"] > -tol and r["worst_move"] > -tol and r["worst_fail"] < -1e-10
    o.val("thm:tol", tol, 1)
    o.say("   the largest negative number that rounding is allowed to make in the first two tests")


# ================================================================ L: known equations: boosts, Dirac, Pauli, hydrogen, neutrons (Sections 2 and 4)
def part_L(o):
    import known_limits as K
    o.say("L. Known equations recovered: from boosts to Dirac and Pauli, hydrogen for the three centres, neutrons above a mirror")
    o.val("checkDirac", max(K.dirac_from_boosts(), 1e-16), 1)
    o.say("   largest gap in Dirac's equation for a boosted spin, 40 random boosts")
    o.val("checkBoost", max(K.boost_of_moments(), 1e-16), 1)
    o.say("   largest gap between the printed rule for the boost of N and J and the motion of the tensor")
    assert K.pauli_identity() == 0
    o.say("   (sigma.Pi)^2 = Pi^2 - hbar q sigma.B holds with symbols for any vector potential")
    o.val("slow:atom", K.ALPHA**2 / 4, 2)
    o.val("slow:cluster", (160 / C)**2 / 4, 1)
    o.say("   size of the next term, v^2/4c^2: electron in hydrogen (v = alpha c), sodium cluster at 160 m/s")
    m = {r["quantity"]: r for r in measured("hydrogen")}
    g = m["g of the electron"]["value"]
    a, b = m["2s1/2 to 2p3/2"], m["2p1/2 to 2s1/2 (Lamb shift)"]
    exp, err = a["value"] + b["value"], math.hypot(a["error"], b["error"])
    h = K.hydrogen(g)
    o.val("H:measured", exp, text=f"{exp:.3f}")
    o.val("H:error", err, 2)
    o.val("H:low", (1 - h["unit"] / exp) * 100, 2)
    o.say("   measured 2p1/2 to 2p3/2 in MHz: the sum of two measured intervals")
    for k in ("unit", "with_g", "with_recoil", "with_next"):
        o.val("H:" + k.replace("_", ""), h[k], text=f"{h[k]:.{1 if k != 'with_next' else 3}f}")
        o.val("H:gap" + k.replace("_", ""), h[k] - exp, text=f"{h[k] - exp:+.{1 if k in ('unit', 'with_g') else 2 if k == 'with_recoil' else 3}f}")
    o.say("   charge at the frame-independent centre: g = 2 and a heavy proton; measured g; moving proton; next order of Dirac's equation; and the gaps to the measured value")
    for k in ("wigner", "energy"):
        o.val("H:" + k, h[k] / 1e3, 3)
    o.val("H:frameGHz", h["frame"] / 1e3, 4)
    o.say("   the same for the charge at the centre of Newton and Wigner and at the centre of energy, GHz")
    rows = measured("neutron_levels")
    for r in rows:
        k = f"{int(r['from'])}{int(r['to'])}"
        nu = K.neutron_level(int(r["to"]), r["g_used_m_per_s2"]) - K.neutron_level(1, r["g_used_m_per_s2"])
        o.val(f"n:{k}", nu, text=f"{nu:.{2 if k == '16' else 1}f}")
        o.val(f"nsigma:{k}", (r["frequency_Hz"] - nu) / r["error_Hz"], 2)
        o.val(f"npercent:{k}", 100 * (r["frequency_Hz"] / nu - 1), 1)
    o.say("   transitions 1-3, 1-4, 1-6 of the neutron in Hz, from Schroedinger's equation with m g z; gap of the measured value in its errors and in percent")
    o.val("n:height", K.neutron_height(1, 9.80507) * 1e6, 3)
    o.say("   turning height of the lowest level, um")
    o.val("n:rule", 1.2 * G * K.M_NEUTRON**2 / (HBAR * R0(KATRIN_MEV)), 1)
    o.say("   the most that the rule can broaden such a level, 1/s, at KATRIN's limit")


# ================================================================ M: means, heat, noise (Section 4, Appendix C)
def part_M(o):
    from known_limits import moments
    o.say("M. What the rule leaves unchanged and what it changes")
    c = moments()
    o.val("checkMoments", max(c["first"], c["second"], c["heat"]), 1)
    o.say("   largest gap in d<x>/dt = <p>/m, d<p>/dt = -<V'> and in the growth of <p^2>, for a density matrix on a line in an anharmonic force")
    o.val("checkPath", max(c["path"], 1e-16), 1)
    o.say("   harmonic force: largest gap between the mean path with and without the rule")
    ceil = lambda P: (1.5 * G * HBAR / P)**(1 / 3)
    rows = []
    for r in measured("heating"):
        k = {"Copper": "copper", "Neptun": "neptune", "Coldes": "neutronstar"}[r["label"][:6]]
        P = r["power_W_per_kg"]
        o.val(f"ceil:{k}", P, text=rf"10^{{{round(math.log10(P))}}}" if abs(math.log10(P) - round(math.log10(P))) < 1e-9 else tex(P, 1))
        o.val(f"ceilR:{k}", ceil(P), 1)
        rows.append(rf"{r['label']} \cite{{VinanteUlbricht2021}} & $\val{{ceil:{k}}}$ & \val{{heat:5}} & \val{{heat:450}} \\")
    o.tables["heating"] = "\n".join(rows)
    o.say("   measured powers per kilogram (W/kg), and the smearing length of the even ball below which the rule would exceed them (m)")
    f = measured("force_noise")[0]
    rho = f["mass_kg"] / f["side_m"]**3
    pair = math.sqrt(16 * math.pi * G * HBAR * rho / (3 * f["mass_kg"]))
    o.val("lisa", pair, 2)
    o.val("lisameas", f["noise_m_per_s2_per_rootHz"], 3)
    o.val("lisaratio", f["noise_m_per_s2_per_rootHz"] / pair, text=rounded(f["noise_m_per_s2_per_rootHz"] / pair))
    o.say("   noise of the relative acceleration of the two cubes of LISA Pathfinder by the rule, measured, and the ratio (m s^-2 / sqrt Hz)")
    o.val("noise:5", math.sqrt(2 * G * HBAR / R0(5.0)**3), 1)
    o.say("   the same for one body small against R0, whatever its mass, at 5 meV")
    o.val("spreadneutron", math.sqrt(G * HBAR / (3 * R0(5.0)**3)), 1)
    o.say("   extra spread of the position of any small body after 1 s of free flight, m, at 5 meV")
    mc = lambda mev: (2 * HBAR * C * KG(mev) / G)**(1 / 3)
    for m in (1.0, 5.0, KATRIN_MEV):
        o.val(f"mc:{m:g}", mc(m), 1)
    o.val("mcu:5", mc(5.0) / AMU, 1)
    o.val("mcratio:5", mc(5.0) / (1.72e5 * AMU), text=rounded(mc(5.0) / (1.72e5 * AMU)))
    assert abs(mc(5.0)**3 * G * R0(5.0) / HBAR**2 - 1) < 1e-9
    o.say("   border mass (2 m_P^2 m_nu)^(1/3) in kg at 1, 5, 450 meV; at 5 meV in atomic mass units; and over the mass of the largest cluster")
    o.val("sigma:5", (HBAR**2 * R0(5.0)**3 / (G * 1e-42))**.25 * 1e9, 2)
    o.say("   width in nm beyond which a free crystal of 1e-14 kg loses coherence before it can spread, 5 meV")
    r_c = (3 * mc(5.0) / (4 * math.pi * 1000))**(1 / 3)
    o.val("mcradius:5", r_c * 1e9, 1)
    o.say("   radius in nm of a water ball of that mass at 5 meV")
    o.val("widthatborder", free_width(mc(5.0), 5.0) / R0(5.0), 2)
    o.say("   width of a free packet at the border mass over R0, by the full formula (1 by the formula for small widths)")
    own = lambda M: (3 * M / (4 * math.pi * 1000))**(1 / 3)
    for m in (5.0, KATRIN_MEV):
        M = 10**brentq(lambda q: math.log(free_width(10**q, m) / own(10**q)), -20, -12, xtol=1e-4)
        o.val(f"ownsize:{m:g}", M, 1)
        o.val(f"ownradius:{m:g}", own(M) * 1e6, 1)
    o.say("   mass (kg) and radius (um) of the water ball whose free packet is as wide as its own radius, at 5 and at 450 meV")


# ================================================================ I: real interference experiments (Section 5)
def lifetime_small(m, d, mev):
    """seconds until a body small against R0 loses its coherence between two positions d apart"""
    R = R0(mev)
    x = d / R
    gap = x * x / 2 - 3 * x**3 / 16 + x**5 / 160 if x < 2 else 1.2 - 1 / x
    return HBAR * R / (G * m * m * gap)


def energy_far(mass_u, R):
    """E_G for positions far apart and any smearing length: a single nucleus for an atom, else a ball of water density with its nuclei"""
    if mass_u < 300:
        return E_G(mass_u * AMU, 1.2e-15 * mass_u**(1 / 3), R, 1e4 * max(R, 1e-13))
    return water_energy(mass_u * AMU, R, grains=R < 1e-12)


def lifetime_water(M, d, mev):
    """the same for a water ball of any size"""
    a, R = (3 * M / (4 * math.pi * 1000))**(1 / 3), R0(mev)
    if a < .03 * R:
        return lifetime_small(M, d, mev)
    d0 = max(d, .02 * max(a, R))                           # below d0 the energy grows as the square of the distance
    return HBAR / (E_G(M, a, R, d0) * (d / d0)**2)


def free_width(M, mev):
    """width at which a free packet of a water ball needs as long to widen, 2 M s^2 / hbar, as its coherence over that width lasts"""
    f = lambda q: math.log(2 * M * 10**(2 * q) / HBAR / lifetime_water(M, 10**q, mev))
    return 10**brentq(f, -16, 14, xtol=1e-6)


def part_I(o):
    o.say("I. Interference experiments: how long the superposition was held, and how long it would last by the rule")
    rows = []
    for i, r in enumerate(measured("interference")):
        m, d, T = r["mass_u"] * AMU, r["separation_m"], r["time_s"]
        a, b = lifetime_small(m, d, 5.0), lifetime_small(m, d, KATRIN_MEV)
        o.val(f"I:life5:{i}", a / YEAR, 1)
        o.val(f"I:life450:{i}", b / YEAR, 1)
        o.val(f"I:loss:{i}", T / b, 1)
        dd = {0.16: r"16\,cm", 1.9e-6: r"$1.9\um$", 266e-9: r"266\,nm", 133e-9: r"133\,nm"}[d]
        tt = {1.4: r"1.4\,s", 70.0: r"70\,s"}.get(T, rf"{T * 1e3:.2g}\,ms".replace("7.5", "7.5") + ("$^{*}$" if "estimate" in r["time_kind"] else ""))
        cc = "" if r["contrast_percent"] == "" else rf"{r['contrast_percent']:g}\pm{r['contrast_error_percent']:g}"
        mm = f"{r['mass_u']:.0f}" if r["mass_u"] < 1e4 else f"{r['mass_u']:,.0f}".replace(",", r"\,")
        rows.append(rf"{r['label']} \cite{{{r['source']}}} & ${mm}$ & {dd} & {tt} & ${cc}$ & $\val{{I:life5:{i}}}$ & $\val{{I:life450:{i}}}$ & $\val{{I:loss:{i}}}$ \\")
    o.tables["interference"] = "\n".join(rows)
    o.say("   lifetime by the rule in years at 5 and at 450 meV, and the largest share of the contrast that the rule can take away (at 450 meV)")
    o.val("clustermass", 1.72e5 * AMU, 1)
    o.say("   mass of the largest cluster, kg")
    # a sound wave in a crystal: density change of a standing wave, unsmeared: E_G = 2 pi G rho M d^2 is the most that the rule allows
    cat = HBAR / (2 * math.pi * G * 3980 * 16.2e-9 * (2.1e-18)**2)
    o.val("cat", cat / YEAR, 1)
    o.say("   the vibrating sapphire crystal of Bild and others: 16.2 ug, 2.1e-18 m, 3980 kg/m^3: least lifetime in years")
    weigh = lambda M, t: 5 * HBAR**2 / (12 * G * C * M * M * t) * C**2 / EV * 1e3
    o.val("weigh", weigh(1e-14, 1.0), 2)
    o.say("   mass of the lightest neutrino in meV if a small body of 1e-14 kg in positions far apart loses its coherence after 1 s")
    assert abs(lifetime_small(1e-14, 1.0, weigh(1e-14, 1.0)) - 1) < 1e-3
    x2 = last_root(_border_functions()[1], .5, 3)
    o.val("borderproduct", x2 * R0(1.0) * 1e6, 3)
    o.val("borderhalf", x2 / 2, 3)
    o.say("   two positions each entangle at most up to this many micrometres divided by the neutrino mass in meV; and the same number in units of hbar/(m c)")


PARTS = dict(P=part_P, Q=part_Q, L=part_L, A=part_A, B=part_B, R=part_R, M=part_M, C=part_C, T=part_T, D=part_D, I=part_I, E=part_E, F=part_F, H=part_H, S=part_S, W=part_W)


CACHE = os.path.join(HERE, "output", "parts.json")


def run(p):
    o = Out()
    PARTS[p](o)
    return p, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=PARTS, help="print one part, write nothing")
    ap.add_argument("--only", help="run only these parts, e.g. CD, and take the others from output/parts.json")
    a = ap.parse_args()
    if a.part:
        print("\n".join(run(a.part)[1].lines))
        return
    res = {}
    if a.only:
        with open(CACHE) as f:
            res = json.load(f)
    with ProcessPoolExecutor() as ex:
        for p, o in ex.map(run, a.only or PARTS):
            res[p] = dict(lines=o.lines, vals=o.vals, tables=o.tables)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "w") as f:
        json.dump(res, f, indent=0, ensure_ascii=False)
    text = "\n".join("\n".join(res[p]["lines"]) for p in PARTS) + "\n"
    print(text, end="")
    vals = {}
    for p in PARTS:
        assert not vals.keys() & res[p]["vals"].keys()
        vals.update(res[p]["vals"])
    gen = os.path.join(HERE, "..", "paper", "generated")
    os.makedirs(gen, exist_ok=True)
    with open(os.path.join(HERE, "output", "paper_numbers.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(gen, "numbers.tex"), "w") as f:
        f.write("% made by code/paper_numbers.py, do not edit\n")
        f.writelines(f"\\defval{{{k}}}{{{v}}}\n" for k, v in vals.items())
    for p in PARTS:
        for n, t in res[p]["tables"].items():
            with open(os.path.join(gen, f"table_{n}.tex"), "w") as f:
                f.write("% made by code/paper_numbers.py, do not edit\n" + t + "\n")


if __name__ == "__main__":
    main()
