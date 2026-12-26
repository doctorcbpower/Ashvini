"""
Patchy reionisation, without new runs: each history takes its own z_reion from a distribution, and its result from the run of
reion_range.py at the nearest z_reion (5.5, 6, 7, 8, 10).

    python -m studies.feedback.patchy

z_reion is Gaussian about a median with standard deviation SIGMA, standing for the growth of the ionised fraction with redshift.
The medians (7.0, 7.7) and width are assumptions, not a fit to data. Two limits for how z_reion goes with assembly:

    "random"      no correlation (the exact average over the distribution, no draws)
    "correlated"  within each final mass, the histories with the most massive progenitor at z = 8 reionise first
"""
from math import erf

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import photo_events as pe
from . import reion_range as rr
from .common import OUT

NODES = np.array(rr.Z_REION)
EDGES = np.concatenate(([-np.inf], 0.5 * (NODES[1:] + NODES[:-1]), [np.inf]))
MEDIANS, SIGMA = (7.0, 7.7), 1.0


def node_weights(median):
    cdf = np.array([0.5 * (1.0 + erf((e - median) / (np.sqrt(2.0) * SIGMA))) for e in EDGES])
    return np.diff(cdf)


def load():
    """(M* of each history at each node (node, history), final mass, progenitor mass at z = 8), in the runs' order."""
    stars, m0 = [], None
    for z_reion in rr.Z_REION:
        rr.select(z_reion)
        r = pe.load(*rr.CASE)
        assert m0 is None or np.array_equal(m0, r["m0"])
        m0 = r["m0"]
        stars.append(rr.SURVIVING * r["stars"])
    hm, z, final = pe.histories()
    order = np.concatenate([np.arange(len(final))[c::pe.CHUNKS] for c in range(pe.CHUNKS)])
    assert np.array_equal(final[order], m0)
    return np.array(stars), m0, hm[order, np.argmin(np.abs(z - 8.0))]


def weights(kind, median, m0, early):
    """Weight of each node for each history, (node, history)."""
    w = node_weights(median)
    if kind == "random":
        return np.repeat(w[:, None], len(m0), axis=1)
    out = np.zeros((len(NODES), len(m0)))
    for m in pe.MASSES:
        idx = np.where(m0 == m)[0]
        ranked = idx[np.argsort(early[idx], kind="stable")]              # least massive progenitor first: reionises last
        # each history holds an equal slice of the distribution, shared between nodes by overlap
        lo, hi = np.arange(len(idx)) / len(idx), (np.arange(len(idx)) + 1) / len(idx)
        cum = np.concatenate(([0.0], np.cumsum(w)))
        for k in range(len(NODES)):
            out[k, ranked] = np.clip(np.minimum(hi, cum[k + 1]) - np.maximum(lo, cum[k]), 0.0, None) * len(idx)
    return out


def quantiles(x, w, q=(0.16, 0.5, 0.84)):
    order = np.argsort(x)
    cum = (np.cumsum(w[order]) - 0.5 * w[order]) / np.sum(w)
    return np.interp(q, cum, x[order])


def summarise(stars, w, m0):
    frac, median, scatter = [], [], []
    for m in pe.MASSES:
        g = m0 == m
        x, v = stars[:, g].ravel(), w[:, g].ravel()
        lit = (x > 0.5) & (v > 0)        # one star formed, 0.56 Msun surviving
        frac.append(v[lit].sum() / v.sum())
        if v[lit].sum() >= 10.0 - 1e-6:  # the weight of ten haloes (less rounding)
            lo, med, hi = quantiles(np.log10(x[lit]), v[lit])
            median.append(10 ** med)
            scatter.append(0.5 * (hi - lo))
        else:
            median.append(np.nan)
            scatter.append(np.nan)
    frac = np.array(frac)
    return frac, np.array(median), np.array(scatter), 10 ** np.interp(0.5, frac, np.log10(pe.MASSES))


def main():
    stars, m0, early = load()
    cases = [(f"single z = {z:g}", (NODES == z).astype(float)[:, None] * np.ones((1, len(m0)))) for z in (7.0, 8.0)]
    for median in MEDIANS:
        print(f"median {median}: weights at z_reion = {NODES}: {np.round(node_weights(median), 3)}")
        cases += [(f"patchy {median:g}, {kind}", weights(kind, median, m0, early)) for kind in ("random", "correlated")]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    styles = {"single z = 7": ("0.6", "-"), "single z = 8": ("k", "-"), "patchy 7, random": ("C0", "-"), "patchy 7, correlated": ("C0", "--"),
              "patchy 7.7, random": ("C3", "-"), "patchy 7.7, correlated": ("C3", "--")}
    print(f"\nlog M_h = {np.log10(pe.MASSES)}")
    for name, w in cases:
        assert np.allclose(w.sum(axis=0), 1.0)
        frac, median, scatter, half = summarise(stars, w, m0)
        print(f"\n{name}: half occupied at {half:.2e}\n  fraction {np.round(frac, 2)}\n  median M*", ["%.1e" % m for m in median],
              f"\n  scatter {np.round(scatter, 2)}")
        colour, style = styles[name]
        for ax, y in zip(axes, (frac, median, scatter)):
            ax.plot(pe.MASSES, y, style, color=colour, marker=".", label=name)
    axes[0].axvline(8.5e7, color="0.5", ls=":", lw=1)
    for ax, title, ylabel in zip(axes, ("Occupation (dotted: Nadler+2020 limit)", "Occupied haloes: median", "Occupied haloes: scatter"),
                                 (r"fraction with stars", r"M$_*$ [M$_\odot$]", r"(84th - 16th)/2 of log M$_*$ [dex]")):
        ax.set(xscale="log", xlim=(1e7, 1.3e9), xlabel=r"M$_h$ [M$_\odot$]", ylabel=ylabel, title=title)
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "shell_patchy.png", dpi=150)
    print(f"\nsaved {OUT / 'shell_patchy.png'}")


if __name__ == "__main__":
    main()
