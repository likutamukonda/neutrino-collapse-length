"""Draws the figures of paper 1 as PDF files in figures/.

    python3 code/figures.py            all figures
    python3 code/figures.py blur discs only these two

One dark blue and greys; every curve has its own line style and its name beside it, so nothing hangs on colour.
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from blur import U_ball, V_plain, ratio_two
from paper_numbers import (AMU, YEAR, G, KG, energy_far, free_width, lifetime_small, measured, ATOM, C, M_ELECTRON, M_PROTON, NUCLEON_COMPTON, lowest_pt, water_energy, BLUR_MAX, BLUR_MIN, BOSE, CLUSTER_AMU, CLUSTER_TIME, E_G, HBAR, KATRIN_MEV, R0, drop_blur)

OUT = os.path.join(HERE, "..", "figures")
BLUE, INK, GREY, LIGHT = "#1c5cab", "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "font.size": 9, "axes.edgecolor": GREY, "axes.linewidth": .6,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "xtick.major.width": .6, "ytick.major.width": .6, "xtick.minor.width": .4, "ytick.minor.width": .4,
                     "lines.solid_capstyle": "round", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.pad_inches": .03})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), metadata={"CreationDate": None})
    plt.close(fig)
    print("wrote", name)


def fig_blur():
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    m = np.geomspace(.02, 1500, 200)
    ax.axvspan(KATRIN_MEV, 1500, color=LIGHT, lw=0)
    ax.axhspan(1e-5, BLUR_MIN * 1e6, color=LIGHT, lw=0)
    ax.loglog(m, [R0(x) * 1e6 for x in m], color=BLUE, lw=2)
    ax.axhline(BLUR_MAX * 1e6, color=GREY, lw=1.1, ls=(0, (6, 4)))
    ax.axhline(DROP_UM, color=GREY, lw=1.1, ls=(0, (2, 2)))
    ax.text(11, 11, r"$R_0=\hbar/(2m_\nu c)$", va="bottom", ha="left", color=INK)
    ax.text(420, 118, "largest useful length of Figurato and others", ha="right", va="bottom", fontsize=8, color=GREY)
    ax.text(420, DROP_UM * 1.18, "a visible water drop still decays within 0.01 s", ha="right", va="bottom", fontsize=8, color=GREY)
    ax.text(820, 3e1, "excluded by KATRIN", rotation=90, ha="center", va="center", fontsize=8)
    ax.text(.025, 5.2e-5, "excluded: matter would radiate too much", fontsize=8, va="center")
    ax.set_xlim(.02, 1500)
    ax.set_ylim(1e-5, 1e4)
    ax.set_xlabel(r"mass of the lightest neutrino $m_\nu$ (meV)")
    ax.set_ylabel(r"smearing length $R_0$ ($\mu$m)")
    save(fig, "blur.pdf")


def fig_settling():
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    M = np.geomspace(1e-27, 1e-6, 64)
    styles = {.5: (0, (1, 1.6)), 1.0: (0, (5, 1.5, 1, 1.5)), 5.0: "-", 30.0: (0, (5, 2.5))}
    for mev, ls in styles.items():
        R = R0(mev)
        t = [HBAR / E_G(x, (3 * x / (4 * math.pi * 1000))**(1 / 3), R, 1.0) for x in M]
        ax.loglog(M, t, color=BLUE, lw=1.7, ls=ls, label=f"{mev:g} meV")
    ax.plot([CLUSTER_AMU * AMU], [CLUSTER_TIME], "o", ms=6, color=INK, mec="white", mew=1)
    ax.annotate("largest cluster seen in\ntwo positions: still there\nafter its flight", (CLUSTER_AMU * AMU, CLUSTER_TIME),
                xytext=(1.2e-26, 1e-7), fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=.7))
    ax.plot([BOSE["M"]], [BOSE["time"]], "s", ms=6, mfc="white", mec=INK, mew=1.2)
    ax.annotate("proposal of Bose\nand others", (BOSE["M"], BOSE["time"]), xytext=(3e-13, 1e8), fontsize=8,
                va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=.7))
    ax.axhline(4.35e17, color=GREY, lw=1.1, ls=(0, (6, 4)))
    ax.text(2.2e-19, 9e17, "age of the universe", ha="left", va="bottom", fontsize=8, color=GREY)
    ax.legend(title=r"lightest neutrino $m_\nu$", frameon=False, fontsize=8, title_fontsize=8, loc="lower left",
              bbox_to_anchor=(.66, .74), handlelength=3.2)
    ax.set_xlabel("mass of the body (kg)")
    ax.set_ylabel(r"lifetime of the superposition $\hbar/E_G$ (s)")
    ax.set_xlim(1e-27, 1e-6)
    ax.set_ylim(1e-17, 1e31)
    save(fig, "settling.pdf")


def last_border(shape, U, P, lo, hi, n=300):
    """the largest x at which the ratio of Corollary 1 for the four places shape(x) passes through 1; nan if none"""
    f = lambda x: ratio_two(*shape(x), U, P) - 1
    xs = np.linspace(lo, hi, n)
    v = [f(x) for x in xs]
    k = [i for i in range(n - 1) if v[i] > 0 >= v[i + 1]]
    return brentq(f, xs[k[-1]], xs[k[-1] + 1]) if k else float("nan")


def in_line(s):
    return lambda x: ((0, 0, -s), (0, 0, 0), (0, 0, x), (0, 0, x + s))


def side_by_side(s):
    return lambda x: ((0, 0, 0), (s, 0, 0), (0, 0, x), (s, 0, x))


def middle(s):                                           # x: distance of the nearest places
    return lambda x: ((0, 0, -s / 2), (0, 0, s / 2), (0, 0, -x - s / 2), (0, 0, x + s / 2))


def fig_pair_energy():
    fig = plt.figure(figsize=(6.1, 2.9))
    ax = fig.add_axes([.07, .14, .44, .82])
    r = np.linspace(0, 4, 400)
    ax.plot(r, U_ball(r), color=BLUE, lw=2)
    ax.plot(r[80:], 1 / r[80:], color=INK, lw=1.3, ls=(0, (5, 2.5)))
    ax.plot([2], [.5], "o", ms=5, color=BLUE, mec="white", mew=1)
    ax.annotate("the balls stop\noverlapping", (2, .5), xytext=(2.35, .86), fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY, lw=.7))
    ax.text(.12, .62, "$U(r)$, smeared", fontsize=9)
    ax.text(.95, 1.25, "$1/r$, Newton", fontsize=9)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("distance $r$ in units of $R_0$")
    ax.set_ylabel("pair energy (units of $Gm_Am_B/R_0$)")
    sk = fig.add_axes([.55, .02, .45, .96])
    sk.axis("off")
    sk.set_xlim(0, 10)
    sk.set_ylim(0, 10)
    A = dict(marker="o", ms=7, color=BLUE, ls="none")
    B = dict(marker="s", ms=6.5, mfc="white", mec=INK, mew=1.3, ls="none")

    def gap(x1, x2, y1, y2, off=.45):
        sk.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="<->", color=GREY, lw=.7, shrinkA=4.5, shrinkB=4.5))

    for y, t in ((8.6, "in line, small steps"), (6.0, "side by side, small steps"), (3.4, "side by side, far apart steps"),
                 (.9, "small step in the middle")):
        sk.text(5.2, y, t, fontsize=8, va="center")
    sk.plot([.4, .9], [8.6] * 2, **A); sk.plot([3.6, 4.1], [8.6] * 2, **B); gap(.9, 3.6, 8.6, 8.6)
    sk.plot([1, 1], [5.72, 6.28], **A); sk.plot([3.5, 3.5], [5.72, 6.28], **B); gap(1, 3.5, 5.72, 5.72)
    sk.plot([1, 1], [2.4, 4.4], **A); sk.plot([3.5, 3.5], [2.4, 4.4], **B); gap(1, 3.5, 2.4, 2.4)
    sk.plot([2.05, 2.55], [.9] * 2, **A); sk.plot([.2, 4.4], [.9] * 2, **B); gap(.2, 2.05, .9, .9); gap(2.55, 4.4, .9, .9)
    save(fig, "pair_energy.pdf")


def fig_where():
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    s = np.concatenate([np.linspace(.02, .3, 8), np.linspace(.4, 4, 37)])
    kinds = ((in_line, "-", "in line, equal steps"), (side_by_side, (0, (5, 2.5)), "side by side, equal steps"),
             (middle, (0, (1, 1.6)), "one step in the middle of the other body's positions"))
    for P, c, lw in ((U_ball, "#9a9a9a", 1.2), (V_plain, BLUE, 1.9)):
        for sh, ls, name in kinds:
            ax.plot(s, [last_border(sh(x), U_ball, P, .03 if sh is not side_by_side else .1, 2.2) for x in s],
                    color=c, lw=lw, ls=ls, label=name if P is V_plain else None)
    for m, dx, dy in ((.1, .06, -.05), (.2, .06, -.05), (BOSE_M, -.07, -.075), (.5, .09, -.075)):
        R = R0(m)
        x, y = BOSE["step"] / R, (BOSE["centres"] - BOSE["step"]) / R
        ax.plot([x], [y], "s", ms=5.5, mfc="white" if m != BOSE_M else INK, mec=INK, mew=1.1, zorder=5)
        ax.text(x + dx, y + dy, f"{m:.2g} meV", fontsize=8, va="center", ha="left" if dx > 0 else "right", zorder=4,
                bbox=dict(fc="white", ec="none", pad=.6))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 1.05), handlelength=3.2,
              title="gravity entangles below the line", title_fontsize=8, alignment="left")
    ax.set_xlabel("step of the body (dotted line: of the one in the middle), in units of $R_0$")
    ax.set_ylabel("distance of the nearest positions, in units of $R_0$")
    save(fig, "where.pdf")


def fig_discs():
    from discs import width
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    d = np.concatenate([np.arange(1.045, 1.55, .02), [1.6, 1.8, 2, 2.5, 3, 4, 5, 6.5, 8]])
    ax.loglog(d, [width(x, V_plain, per=6 if x < 1.55 else 2.4) for x in d], color=BLUE, lw=2)
    db = np.array([.35, .45, .6, .7, .8, .9, 1, 1.1, 1.2, 1.3, 1.4, 1.6, 2])
    ax.loglog(db, [width(x, U_ball, per=4) or np.nan for x in db], color=INK, lw=1.3, ls=(0, (5, 2.5)))
    x = np.array([.9, 9])
    ax.loglog(x, DISC * x, color=GREY, lw=1, ls=(0, (1, 1.8)))
    ax.text(1.27, 1.3, "Newtonian interaction", va="top")
    ax.text(.47, 7.5, "smeared interaction", ha="left", va="top")
    ax.text(2.4, 62, f"{DISC:.1f} times the distance", ha="right", fontsize=8, color=GREY)
    ax.set_xlim(.45, 9)
    ax.set_ylim(.3, 160)
    ax.set_xticks([.5, 1, 2, 5], ["0.5", "1", "2", "5"])
    ax.set_yticks([1, 10, 100], ["1", "10", "100"])
    ax.minorticks_off()
    ax.set_xlabel("distance of the two discs, in units of $R_0$")
    ax.set_ylabel("width that is enough, in units of $R_0$")
    save(fig, "discs.pdf")


def arrow(ax, p, q, style="-|>", **k):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle=style, color=k.get("color", INK), lw=k.get("lw", 1), shrinkA=0, shrinkB=0))


def fig_place():
    """left: a spinning particle and the ball in which its centre is spread; right: the size of that ball"""
    fig = plt.figure(figsize=(6.1, 1.95))
    ax = fig.add_axes([0, 0, .33, 1])
    ax.set_aspect("equal")
    ax.axis("off")
    for k in np.linspace(1, .12, 10):
        ax.add_patch(plt.Circle((0, 0), .8 * k, color=BLUE, alpha=.075, lw=0))
    ax.add_patch(plt.Circle((0, 0), .8, fill=False, ec=BLUE, lw=1.1, ls=(0, (4, 2))))
    arrow(ax, (0, -.42), (0, .5), lw=1.6)
    arrow(ax, (0, 0), (.8, 0), style="<|-|>", color=GREY, lw=.8)
    ax.text(-.07, .42, "spin", fontsize=9, va="top", ha="right")
    ax.text(.86, 0, r"$\hbar/2mc$", fontsize=9, ha="left", va="center")
    ax.text(0, -.9, "the frame-independent centre\ncannot be sharper", fontsize=8, ha="center", va="top", color=GREY)
    ax.set_xlim(-1.3, 1.45)
    ax.set_ylim(-1.3, .85)
    b = fig.add_axes([.38, .27, .61, .6])
    b.set_xscale("log")
    b.set_xlim(1e-17, 1e-2)
    b.set_ylim(0, 1)
    b.spines["left"].set_visible(False)
    b.set_yticks([])
    b.set_xticks([1e-16, 1e-13, 1e-10, 1e-7, 1e-4])
    b.minorticks_off()
    b.axvspan(1e-17, BLUR_MIN, ymax=.42, color=LIGHT, lw=0)
    b.text(2e-17, .2, "too small to be the smearing length\n(radiation)", fontsize=7.5, va="center")
    for m, t in ((M_PROTON, "proton"), (M_ELECTRON, "electron")):
        x = HBAR / (2 * m * C)
        b.plot([x], [.62], "o", ms=6, color=INK, mec="white", mew=1)
        b.text(x, .74, t, fontsize=8.5, ha="center")
    lo, hi = R0(KATRIN_MEV), R0(.1)
    b.plot([lo, hi], [.62, .62], color=BLUE, lw=5, solid_capstyle="butt")
    b.text((lo * hi)**.5, .74, "lightest neutrino", fontsize=8.5, ha="center")
    b.text(lo, .50, "450 meV", fontsize=7.5, ha="center", va="top", color=INK)
    b.text(hi, .50, "0.1 meV", fontsize=7.5, ha="center", va="top", color=INK)
    b.set_xlabel(r"$\hbar/(2mc)$ in metres")
    save(fig, "place.pdf")


def fig_floor():
    """left: how small the spread of the three centres can be; right: the smallest spread for each orbital number"""
    from smallest_spread import lowest
    fig = plt.figure(figsize=(6.1, 2.5))
    ax = fig.add_axes([0, .02, .47, .94])
    ax.axis("off")
    ax.set_xlim(-.05, 3.1)
    ax.set_ylim(-.2, 3.5)
    ax.text(0, 3.42, "possible spread of the position operator", fontsize=8, color=GREY, va="top")
    for y, lo, name, note in ((2.55, 0, "Newton and Wigner", "no smallest spread, depends on the observer"),
                              (1.5, 0, "centre of energy", "no smallest spread, depends on the observer"),
                              (.45, 1, "frame-independent centre", "never below $\\hbar/2mc$, the same for all")):
        c = BLUE if lo else "#9a9a9a"
        ax.fill([lo, 2.7, 2.7, lo], [y - .1, y - .1, y + .1, y + .1], color=c, lw=0)
        arrow(ax, (2.68, y), (3.05, y), color=c, lw=3)
        ax.text(.05, y + .19, name, fontsize=8.5, va="bottom")
        ax.text(lo + .05, y - .16, note, fontsize=7.5, va="top", color=GREY)
    ax.plot([0, 0], [.2, 2.85], color=INK, lw=.8)
    ax.plot([1, 1], [.2, .56], color=INK, lw=.8)
    ax.text(0, .12, "0", fontsize=8, ha="center", va="top")
    ax.text(1, -.1, "$\\hbar/2mc$", fontsize=8, ha="center", va="top")
    b = fig.add_axes([.58, .19, .41, .75])
    l = np.arange(0, 31)
    v = [2 * lowest(int(k), n=20000)**.5 for k in l]
    b.axhspan(.9, 1, color=LIGHT, alpha=.8, lw=0)
    b.axhline(1, color=INK, lw=1.1, ls=(0, (6, 4)))
    b.plot(l, v, "o", ms=4, color=BLUE, mec="white", mew=.5)
    b.text(30, .95, "no state of any kind", fontsize=8, ha="right", va="center")
    b.set_xlim(-1, 31)
    b.set_ylim(.9, 1.3)
    b.set_xlabel("orbital number $l$")
    b.set_ylabel("smallest spread, in $\\hbar/(2mc)$")
    save(fig, "floor.pdf")


def fig_plates():
    """two wide thin plates in two places each, seen from the side, with interleaved places"""
    fig, ax = plt.subplots(figsize=(4.6, 1.75))
    ax.axis("off")
    d, h = .22, 1.0
    for x, t in ((0, "$a_1$"), (1, "$a_2$")):
        ax.plot([x, x], [0, h], color=BLUE, lw=4.5, solid_capstyle="butt")
        ax.text(x, h + .06, t, ha="center", va="bottom")
    for x, t in ((d, "$b_1$"), (1 + d, "$b_2$")):
        ax.fill([x - .014, x + .014, x + .014, x - .014], [0, 0, h, h], fc="white", ec=INK, lw=1.2)
        ax.text(x, h + .06, t, ha="center", va="bottom")
    arrow(ax, (0, .5), (d, .5), style="<|-|>", color=INK, lw=.8)
    ax.text(d / 2, .56, "$d$", ha="center", va="bottom", fontsize=9)
    arrow(ax, (0, -.12), (1, -.12), style="<|-|>", color=BLUE, lw=.8)
    ax.text(.5, -.16, "step", ha="center", va="top", fontsize=8.5)
    ax.text(1.32, .72, "body $A$: one plate,", fontsize=8, color=BLUE, va="center")
    ax.text(1.32, .55, "here or there", fontsize=8, color=BLUE, va="center")
    ax.text(1.32, .30, "body $B$: another plate,", fontsize=8, va="center")
    ax.text(1.32, .13, "here or there", fontsize=8, va="center")
    ax.set_xlim(-.1, 1.95)
    ax.set_ylim(-.3, 1.2)
    save(fig, "plates.pdf")


def fig_twoplaces():
    """what counts as two places: the energy of the difference against the distance, with the two blurred balls drawn"""
    fig = plt.figure(figsize=(5.6, 3.6))
    ax = fig.add_axes([.1, .13, .88, .56])
    d = np.linspace(0, 5, 300)
    ax.plot(d, 1.2 - U_ball(d), color=BLUE, lw=2)
    ax.plot(d[:88], d[:88]**2 / 2, color=INK, lw=1.1, ls=(0, (5, 2.5)))
    ax.axhline(1.2, color=GREY, lw=1.1, ls=(0, (1, 1.8)))
    ax.text(1.62, 1.03, "grows as the square\nof the distance", fontsize=8, va="center", ha="left")
    ax.text(4.95, 1.225, "far apart: 6/5", fontsize=8, color=GREY, ha="right", va="bottom")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1.4)
    ax.set_xlabel("distance $d$ of the two positions, in units of $R_0$")
    ax.set_ylabel(r"$E_G$ in units of $Gm^2/R_0$")
    for x, t in ((.35, "hardly two positions"), (1.5, "in between"), (3.4, "two positions")):
        ax.plot([x], [1.2 - U_ball(x)], "o", ms=5.5, color=BLUE, mec="white", mew=1)
        w = .27
        in_ = fig.add_axes([.1 + .88 * x / 5 - w / 2 + (.055 if x < 1 else .02 if x < 2 else 0), .72, w, .27])
        in_.set_aspect("equal")
        in_.axis("off")
        for c, col in ((-x / 2, BLUE), (x / 2, INK)):
            in_.add_patch(plt.Circle((c, 0), 1, fc=col, alpha=.16, lw=0))
            in_.add_patch(plt.Circle((c, 0), 1, fill=False, ec=col, lw=1))
            in_.plot([c], [0], ".", ms=4, color=col)
        in_.set_xlim(-2.8, 2.8)
        in_.set_ylim(-1.9, 1.1)
        in_.text(0, -1.25, t, fontsize=8, ha="center", va="top")
    save(fig, "twoplaces.pdf")


def fig_others():
    """time until a water ball settles for three choices of the blur, and what has been measured"""
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    M = np.geomspace(3e-26, 1e-6, 60)
    t = lambda R, g=False: [HBAR / water_energy(x, R, g) for x in M]
    ax.fill_between(M, t(R0(.1)), t(R0(KATRIN_MEV)), color=BLUE, alpha=.18, lw=0)
    ax.loglog(M, t(R0(5.0)), color=BLUE, lw=2)
    ax.loglog(M, t(BLUR_MIN), color=INK, lw=1.3, ls=(0, (5, 2.5)))
    ax.loglog(M, t(NUCLEON_COMPTON, True), color=INK, lw=1.3, ls=(0, (1, 1.6)))
    ax.text(2e-17, 4e17, "ours: lightest neutrino from 0.1 meV (upper edge)\nto 450 meV (lower edge), line at 5 meV", fontsize=8, va="center")
    ax.annotate("shortest length that the\nradiation searches allow", (1e-16, HBAR / water_energy(1e-16, BLUR_MIN)), xytext=(3e-11, 3e7), fontsize=8,
                va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=.7))
    ax.annotate("Compton wavelength of a nucleon\n(excluded: too much radiation)", (3e-16, HBAR / water_energy(3e-16, NUCLEON_COMPTON, True)),
                xytext=(1e-24, 1e-9), fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=.7))
    ax.text(2e-17, 1e25, "ordinary quantum mechanics: never by itself", fontsize=8, va="center")
    arrow(ax, (1.2e-17, 1e23), (1.2e-17, 3e27), color=GREY, lw=.9)
    for x, y, n, dx in ((ATOM["mass"], ATOM["time"], "caesium atom, 70 s", 2.2), (CLUSTER_AMU * AMU, CLUSTER_TIME, "largest cluster", 2.2)):
        ax.plot([x], [y], "o", ms=6, color=INK, mec="white", mew=1, zorder=5)
        ax.text(x * dx, y, n, fontsize=8, va="center" if x > 1e-23 else "bottom")
    ax.plot([BOSE["M"]], [BOSE["time"]], "s", ms=6, mfc="white", mec=INK, mew=1.2, zorder=5)
    ax.text(BOSE["M"] * 3, BOSE["time"] * 3, "proposed: crystals for 2.5 s", fontsize=8, va="center")
    ax.set_xlim(3e-26, 1e-6)
    ax.set_ylim(1e-17, 1e28)
    ax.set_xlabel("mass of the body (kg)")
    ax.set_ylabel(r"lifetime of the superposition (s)")
    save(fig, "others.pdf")


def fig_setting():
    """the places of two bodies and the distances that enter the condition"""
    fig, ax = plt.subplots(figsize=(5.4, 2.3))
    ax.set_aspect("equal")
    ax.axis("off")
    a = np.array([(0, .75), (0, -.75)])
    b = np.array([(3.4, .95), (3.4, -.55)])
    for p in a:
        for q in b:
            ax.plot(*zip(p, q), color=GREY, lw=.9, ls=(0, (4, 2.5)), zorder=1)
    for p, c in ((a, BLUE), (b, INK)):
        ax.plot(p[:, 0], p[:, 1], color=c, lw=2, zorder=2)
        for q in p:
            ax.add_patch(plt.Circle(q, .62, fc=c, alpha=.10, lw=0))
    ax.plot(a[:, 0], a[:, 1], "o", ms=8, color=BLUE, mec="white", mew=1, zorder=4)
    ax.plot(b[:, 0], b[:, 1], "s", ms=7.5, mfc="white", mec=INK, mew=1.4, zorder=4)
    for (x, y), t in ((a[0], "$a_1$"), (a[1], "$a_2$")):
        ax.text(x - .2, y, t, ha="right", va="center")
    for (x, y), t in ((b[0], "$b_1$"), (b[1], "$b_2$")):
        ax.text(x + .2, y, t, ha="left", va="center")
    ax.text(-.95, 0, "within body $A$:\nloses its coherence", ha="right", va="center", fontsize=8)
    ax.text(4.35, .2, "within body $B$:\nloses its coherence", ha="left", va="center", fontsize=8)
    ax.text(1.7, 1.5, "between the bodies:\nattraction and shared noise", ha="center", va="center", fontsize=8)
    arrow(ax, a[1], a[1] + np.array([.62 * .8, -.62 * .6]), color=INK, lw=.8)
    ax.text(.62, -1.2, "$R_0$", fontsize=9, va="center")
    ax.set_xlim(-2.9, 6.3)
    ax.set_ylim(-1.45, 1.8)
    save(fig, "setting.pdf")


def fig_sheet():
    """left: a wave of weights on two sheets; right: energy between the sheets over energy within, against the wavelength"""
    fig = plt.figure(figsize=(6.0, 2.5))
    sk = fig.add_axes([0, .02, .40, .96])
    sk.axis("off")
    y = np.linspace(-1, 1, 201)
    for x0 in (0, 1.05):
        for i in range(200):
            w = math.cos(2 * math.pi * y[i])
            sk.fill([x0, x0 + .42, x0 + .42, x0], [y[i], y[i] + .28, y[i + 1] + .28, y[i + 1]], color=BLUE if w > 0 else GREY, alpha=.75 * abs(w), lw=0)
        sk.plot([x0, x0 + .42, x0 + .42, x0, x0], [-1, -.72, 1.28, 1, -1], color=INK, lw=.8)
        for yy, t in ((0, "+"), (.5, "$-$"), (-.5, "$-$")):
            sk.text(x0 + .21, yy + .14, t, ha="center", va="center", fontsize=11, color=INK)
    arrow(sk, (.42, -.95), (1.05, -.95), style="<|-|>", color=INK, lw=.8)
    sk.text(.735, -1.02, "$D$", ha="center", va="top")
    arrow(sk, (-.12, -.5), (-.12, .5), style="<|-|>", color=INK, lw=.8)
    sk.text(-.18, 0, "wavelength", ha="right", va="center", rotation=90, fontsize=8)
    sk.set_xlim(-.4, 1.6)
    sk.set_ylim(-1.25, 1.35)
    ax = fig.add_axes([.52, .19, .46, .76])
    l = np.linspace(.5, 60, 400)
    ax.plot(l, math.sqrt(2) * np.exp(-2 * math.pi / l), color=BLUE, lw=2)
    ax.axhline(1, color=GREY, lw=1.1, ls=(0, (6, 4)))
    w = 4 * math.pi / math.log(2)
    ax.plot([w], [1], "o", ms=5.5, color=INK, mec="white", mew=1)
    ax.text(w + 1.5, .965, f"{w:.1f}", va="top")
    ax.text(58, 1.02, "above: gravity entangles", ha="right", va="bottom", fontsize=8, color=INK)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 1.5)
    ax.set_xlabel("wavelength over distance $D$")
    ax.set_ylabel("energy between over energy within", fontsize=8.5)
    save(fig, "sheet.pdf")


def fig_bose_time():
    """the lowest eigenvalue of the partial transpose for the proposal of Bose and others against time"""
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    t = np.linspace(0, 8, 161)
    ax.axhspan(-.5, 0, color=LIGHT, alpha=.55, lw=0)
    ax.axvline(BOSE["time"], color=GREY, lw=1, ls=(0, (6, 4)))
    ax.text(BOSE["time"] + .08, .262, "proposed time", fontsize=8, color=GREY, va="top")
    ax.plot(t, [lowest_pt(1e-4, rule=False, time=x) for x in t], color=INK, lw=1.4, ls=(0, (1, 1.6)))
    last = {}
    for m, ls in ((.1, "-"), (.2, (0, (7, 2))), (.3, (0, (4, 2))), (.5, (0, (5, 1.5, 1, 1.5))), (1.0, "-")):
        v = [lowest_pt(R0(m), time=x) for x in t]
        last[m] = v[-1]
        ax.plot(t, v, color=BLUE, lw=2.2 if m == .1 else 1.6, ls=ls, alpha=1)
    for m, y in last.items():
        ax.text(8.12, y + (.012 if m == .1 else 0), f"{m:g} meV", fontsize=8, va="center")
    ax.text(8.12, lowest_pt(1e-4, rule=False, time=8.0) - .012, "without the new term", fontsize=8, va="center")
    ax.text(.12, -.243, "below zero: entangled", fontsize=8, va="center")
    ax.set_xlim(0, 8)
    ax.set_ylim(-.27, .27)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(r"lowest eigenvalue of $\rho^{\Gamma}$")
    save(fig, "bose_time.pdf")


def fig_hydrogen():
    """left: the splitting of the 2p level for the charge at each of the three centres and the measured value; right: what is left, step by step"""
    from known_limits import hydrogen
    m = {r["quantity"]: r for r in measured("hydrogen")}
    a, b = m["2s1/2 to 2p3/2"], m["2p1/2 to 2s1/2 (Lamb shift)"]
    exp, err = a["value"] + b["value"], math.hypot(a["error"], b["error"])
    h = hydrogen(m["g of the electron"]["value"])
    fig = plt.figure(figsize=(6.2, 2.9))
    ax = fig.add_axes([.075, .2, .36, .74])
    ax.axhline(exp / 1e3, color=INK, lw=1.1, ls=(0, (6, 4)))
    ax.text(2.45, exp / 1e3 - .7, "measured", fontsize=8, ha="right", va="top")
    for i, (k, n) in enumerate((("energy", "centre of\nenergy $Q$"), ("wigner", "Newton,\nWigner $x$"), ("frame", "frame-indep.\n$X$"))):
        ax.plot([i], [h[k] / 1e3], "o", ms=7, color=BLUE if k == "frame" else "#9a9a9a", mec="white", mew=1, zorder=4)
        ax.text(i, h[k] / 1e3 + 1.5, f"{h[k] / 1e3:.2f}", fontsize=8, ha="center", va="bottom")
    ax.set_xticks(range(3), ["centre of\nenergy $Q$", "Newton,\nWigner $x$", "frame-\nindep. $X$"], fontsize=8)
    ax.set_xlim(-.5, 2.5)
    ax.set_ylim(0, 38)
    ax.set_ylabel("splitting of 2p (GHz)")
    ax.set_xlabel("charge of the electron sits at the")
    b_ = fig.add_axes([.57, .2, .42, .74])
    steps = (("unit", "$g=2$"), ("with_g", "measured\n$g$"), ("with_recoil", "proton\nmoves"), ("with_next", "next order\nin $\\alpha^2$"))
    y = [h[k] - exp for k, _ in steps]
    b_.axhspan(-err, err, color=LIGHT, lw=0)
    b_.axhline(0, color=INK, lw=1.1, ls=(0, (6, 4)))
    b_.plot(range(4), y, "o-", ms=6, color=BLUE, mec="white", mew=1, lw=1)
    for i, v in enumerate(y):
        b_.annotate((f"{v:+.1f}" if abs(v) > 1 else f"{v:+.2f}").replace("-", "\u2212"), (i, v), xytext=(0, 7 if v > 0 else -7), textcoords="offset points", fontsize=8,
                    ha="center", va="bottom" if v > 0 else "top")
    b_.set_yscale("symlog", linthresh=.05, linscale=.7)
    b_.set_yticks([-10, -1, -.1, 0, .1, 1, 10], ["$-10$", "$-1$", "$-0.1$", "0", "0.1", "1", "10"])
    b_.minorticks_off()
    b_.set_ylim(-200, 60)
    b_.set_xlim(-.5, 3.5)
    b_.set_xticks(range(4), [t for _, t in steps], fontsize=8)
    b_.set_xlabel("charge at $X$, corrections added one by one")
    b_.set_ylabel("calculated minus measured (MHz)")
    save(fig, "hydrogen.pdf")


def fig_neutrons():
    """left: states of a neutron above a mirror; right: measured and calculated transition frequencies, with the difference below"""
    from scipy.special import ai_zeros, airy
    from known_limits import neutron_height, neutron_level
    g = 9.80507
    fig = plt.figure(figsize=(6.2, 3.1))
    ax = fig.add_axes([.075, .15, .38, .81])
    z0 = neutron_height(1, g) * 1e6 / -ai_zeros(1)[0][0]
    z = np.linspace(0, 62, 700)
    ax.plot(z, z / z0 * neutron_level(1, g) / -ai_zeros(1)[0][0], color=INK, lw=1.1)
    for n in (1, 3, 4, 6):
        a = ai_zeros(n)[0][n - 1]
        psi = airy(z / z0 + a)[0] / abs(airy(a)[1])
        E = neutron_level(n, g)
        ax.fill_between(z, E, E + 330 * psi**2, color=BLUE, alpha=.35, lw=0)
        ax.plot([0, 62], [E, E], color=GREY, lw=.5)
        ax.text(61.5, E + 12, f"{n}", fontsize=8, ha="right", va="bottom")
    ax.annotate("potential energy $m_ngz$", (27, 27 / z0 * neutron_level(1, g) / -ai_zeros(1)[0][0]), xytext=(31, 560), fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY, lw=.7))
    ax.set_xlim(0, 62)
    ax.set_ylim(0, 1500)
    ax.set_xlabel(r"height above the mirror ($\mu$m)")
    ax.set_ylabel("energy over $h$ (Hz)")
    up, lo = fig.add_axes([.60, .47, .39, .49]), fig.add_axes([.60, .15, .39, .25])
    rows = measured("neutron_levels")
    n = np.arange(2, 8)
    up.plot(n, [neutron_level(int(k), g) - neutron_level(1, g) for k in n], "_", ms=15, mew=1.6, color=BLUE)
    for r in rows:
        nu = neutron_level(int(r["to"]), r["g_used_m_per_s2"]) - neutron_level(1, r["g_used_m_per_s2"])
        up.errorbar(r["to"], r["frequency_Hz"], r["error_Hz"], fmt="o", ms=4.5, color=INK, mec="white", mew=.8, lw=1)
        lo.errorbar(r["to"], r["frequency_Hz"] - nu, r["error_Hz"], fmt="o", ms=4.5, color=INK, mec="white", mew=.8, lw=1.1, capsize=2)
    lo.axhline(0, color=BLUE, lw=1.6)
    up.text(2.2, 960, "dashes: calculated\ndots: measured", fontsize=8, va="center")
    for x in (up, lo):
        x.set_xlim(1.5, 7.5)
        x.set_xticks(n)
    up.set_xticklabels([])
    up.set_ylim(0, 1200)
    up.set_ylabel("from level 1 (Hz)", fontsize=8.5)
    lo.set_ylim(-2, 6)
    lo.set_ylabel("difference\n(Hz)", fontsize=8.5)
    lo.set_xlabel("upper level $n$")
    save(fig, "neutrons.pdf")


def fig_heating():
    """heat per kilogram by the rule against the smearing length, measured ceilings, and the limits from radiation"""
    fig, ax = plt.subplots(figsize=(6.1, 3.9))
    R = np.geomspace(1e-14, 3e-2, 100)
    P = lambda r: 1.5 * G * HBAR / r**3
    ax.loglog(R, P(R), color=BLUE, lw=1.4, ls=(0, (5, 2.5)))
    r = np.array([R0(KATRIN_MEV), R0(.1)])
    ax.loglog(r, P(r), color=BLUE, lw=4, solid_capstyle="butt")
    ax.text(3e-6, 3e-24, r"$R_0=\hbar/(2m_\nu c)$" + "\nfor $m_\\nu$ from 450 meV\nto 0.1 meV", fontsize=8.5, va="center")
    ax.text(2.6e-12, 3e-16, r"$P/M=3G\hbar/(2R_0^3)$", fontsize=9, rotation=-38.5, ha="center", va="center", rotation_mode="anchor")
    for row, t, up in zip(measured("heating"), ("copper stage at millikelvin", "Neptune", "coldest neutron stars"), (0, 1, 1)):
        p = row["power_W_per_kg"]
        x = (1.5 * G * HBAR / p)**(1 / 3)
        ax.plot([x, 3e-2], [p, p], color=LIGHT, lw=1)
        ax.plot([x], [p], "v", ms=6.5, color=INK, mec="white", mew=.8, zorder=5)
        ax.text(x * 2.2, p * (3 if up else .33), t, fontsize=8, va="center")
    ax.axvspan(1e-14, BLUR_MIN, ymax=.20, color=LIGHT, lw=0)
    for row, y in zip([q for q in measured("smearing_limits") if q["label"].startswith("Radiation")], (3e-34, 2e-36, 1.3e-38)):
        ax.plot([row["limit_m"]], [y], ">", ms=6, color=INK, mec="white", mew=.8, zorder=5)
        ax.text(row["limit_m"] * 2, y, row["label"].split(", ")[1], fontsize=8, va="center")
    ax.text(1.6e-14, 2e-36, "excluded by the\nsearch for radiation", fontsize=8, va="center")
    ax.set_xlim(1e-14, 3e-2)
    ax.set_ylim(1e-40, 1e-1)
    ax.set_xlabel("smearing length $R_0$ (m)")
    ax.set_ylabel("heat put into matter (W/kg)")
    save(fig, "heating.pdf")


def fig_interference():
    """real interference experiments: time that the superposition was held (dots) and its lifetime by the rule and by two other lengths"""
    rows = sorted(measured("interference"), key=lambda q: q["mass_u"])
    names = ("rubidium\n87 u\n16 cm", "caesium\n133 u\n1.9 $\\mu$m", "molecule\n10 100 u\n266 nm", "molecules\n26 800 u\n266 nm", "cluster\n172 000 u\n133 nm")
    fig = plt.figure(figsize=(6.2, 4.3))
    ax = fig.add_axes([.1, .16, .89, .82])
    for i, q in enumerate(rows):
        M, d = q["mass_u"] * AMU, q["separation_m"]
        lo, mid, hi = (lifetime_small(M, d, m) for m in (KATRIN_MEV, 5.0, .1))
        ax.plot([i, i], [lo, hi], color=BLUE, lw=9, alpha=.3, solid_capstyle="butt")
        ax.plot([i - .13, i + .13], [mid, mid], color=BLUE, lw=2)
        ax.plot([i], [HBAR / energy_far(q["mass_u"], BLUR_MIN)], "D", ms=5.5, mfc="white", mec=INK, mew=1.2)
        ax.plot([i], [HBAR / energy_far(q["mass_u"], NUCLEON_COMPTON)], "x", ms=6, color=INK, mew=1.4)
        ax.plot([i], [q["time_s"]], "o", ms=7, color=INK, mec="white", mew=1, zorder=5)
    ax.axhline(4.35e17, color=GREY, lw=1, ls=(0, (6, 4)))
    ax.text(5.55, 2e17, "age of the universe", fontsize=8, color=GREY, ha="right", va="top")
    x = 4.55
    for y, mk, t in ((2e24, None, "our length: 0.1 meV (top)\nto 450 meV (bottom),\nmark at 5 meV"), (1e12, "D", "shortest length that the\nradiation searches allow"),
                     (1e7, "x", "Compton wavelength of a\nnucleon (excluded)"), (1e0, "o", "measured: held in two\npositions for this long")):
        if mk:
            ax.plot([x], [y], mk, ms=6, color=INK, mfc="white" if mk == "D" else INK, mec=INK if mk != "o" else "white", mew=1.2)
        else:
            ax.plot([x, x], [y / 1e3, y * 1e3], color=BLUE, lw=9, alpha=.3, solid_capstyle="butt")
            ax.plot([x - .1, x + .1], [y, y], color=BLUE, lw=2)
        ax.text(x + .2, y, t, fontsize=8, va="center")
    ax.set_yscale("log")
    ax.set_xlim(-.5, 6.1)
    ax.set_ylim(1e-4, 1e32)
    ax.set_xticks(range(5), names, fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("time (s)")
    save(fig, "interference.pdf")


def fig_width():
    """how wide a free packet gets before its coherence is lost, against the mass; the radius of the body; distances that have been seen"""
    fig, ax = plt.subplots(figsize=(6.1, 3.9))
    M = np.geomspace(1e-26, 1e-9, 81)
    lo, mid, hi = ([free_width(m, mev) for m in M] for mev in (KATRIN_MEV, 5.0, .1))
    ax.fill_between(M, lo, hi, color=BLUE, alpha=.18, lw=0)
    ax.loglog(M, mid, color=BLUE, lw=2)
    own = lambda m: (3 * m / (4 * math.pi * 1000))**(1 / 3)
    ax.loglog(M, own(M), color=INK, lw=1.3, ls=(0, (5, 2.5)))
    mc = (2 * HBAR * C * KG(5.0) / G)**(1 / 3)
    ax.plot([mc], [free_width(mc, 5.0)], "o", ms=6, color=BLUE, mec="white", mew=1, zorder=5)
    ax.annotate("border mass $m_*$:\nas wide as $R_0$", (mc, free_width(mc, 5.0)), xytext=(3e-16, 2e-3), fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=.7))
    for q in measured("interference"):
        ax.plot([q["mass_u"] * AMU], [q["separation_m"]], "o", ms=5.5, color=INK, mec="white", mew=1, zorder=5)
    ax.text(1.6e-26, 1.5e-12, "dots: distances at which atoms,\nmolecules and clusters interfered", fontsize=8, va="center")
    ax.text(1.2e-20, 1e7, "a free body spreads\nas quantum mechanics says", fontsize=8.5, va="center")
    ax.text(1e-15, 2e-13, "each run finds a narrow packet\nthat follows Newton's laws", fontsize=8.5, va="center", ha="center")
    ax.text(3e-12, 4e-5, "radius of the body itself", fontsize=8, rotation=11, ha="center", va="center")
    ax.text(1.2e-20, 1e-2, "5 meV", fontsize=8, color=BLUE, ha="right", va="center")
    ax.set_xlim(1e-26, 1e-9)
    ax.set_ylim(1e-14, 1e10)
    ax.set_xlabel("mass of the body (kg)")
    ax.set_ylabel("width of the free packet (m)")
    save(fig, "width.pdf")


FIGS = {"place": fig_place, "floor": fig_floor, "hydrogen": fig_hydrogen, "neutrons": fig_neutrons, "heating": fig_heating, "interference": fig_interference, "width": fig_width, "plates": fig_plates, "twoplaces": fig_twoplaces, "blur": fig_blur, "settling": fig_settling, "others": fig_others,
        "setting": fig_setting, "pair_energy": fig_pair_energy, "where": fig_where, "sheet": fig_sheet, "discs": fig_discs,
        "bose_time": fig_bose_time}
if __name__ == "__main__":
    with open(os.path.join(HERE, "output", "parts.json")) as f:      # values that paper_numbers.py has printed
        parts = json.load(f)
    DROP_UM = drop_blur() * 1e6
    BOSE_M = float(parts["E"]["vals"]["boseM:line"])
    DISC = float(parts["F"]["vals"]["disc:1"])
    for k in sys.argv[1:] or FIGS:
        FIGS[k]()
