"""
The everything-on case of photo_events.py (sampled stars, supernova winds, 1e4 K photoionisation, UV background) for a range of
reionisation redshifts.

    python -m studies.feedback.reion_range          run what is missing, then analyse
    python -m studies.feedback.reion_range plot     analyse what has been run

z_reion sets both the suppression of accretion and the redshift below which a halo needs T_vir >= 1e4 K to form stars.
Every value uses the histories and seeds of photo_events.py. The runs also record metals and dust, so z_reion = 8 is run again.
"""
import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import lowmass as l
from . import photo_events as pe
from .common import OUT, moster

Z_REION = (5.5, 6.0, 7.0, 8.0, 10.0)
CASE = ("stochastic", "uniform", "sn", "uv")
ROOT = OUT / "photo_events_zreion_metals"
SURVIVING = 1.0 - l.base.RETURN


def select(z_reion):
    """Point photo_events at one reionisation redshift (in this process)."""
    l.Z_REION = z_reion
    pe.RUNS = ROOT / f"z{z_reion:g}"


def run(job):
    z_reion, chunk = job
    select(z_reion)
    pe.run(CASE + (chunk,))


def analyse():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    logm = np.log10(pe.MASSES)
    for z_reion, colour in zip(Z_REION, plt.cm.viridis(np.linspace(0.0, 0.85, len(Z_REION)))):
        select(z_reion)
        r = pe.load(*CASE)
        groups = [SURVIVING * r["stars"][r["m0"] == m] for m in pe.MASSES]
        print(f"\nz_reion = {z_reion:g}   log M_h = {logm}")
        for t in (1.0, 100.0, 1000.0):
            frac = np.array([np.mean(g >= t) for g in groups])
            print(f"  M* >= {t:5.0f}: fraction {np.round(frac, 2)}   half at {10 ** np.interp(0.5, frac, logm):.2e}")
            if t == 1.0:
                left.plot(pe.MASSES, frac, color=colour, marker=".", label=rf"z$_{{reion}}$ = {z_reion:g}")
        med = [np.median(g[g >= 1]) if (g >= 1).any() else np.nan for g in groups]
        print("  occupied median M*", ["%.1e" % m for m in med], " number occupied", [int((g >= 1).sum()) for g in groups])
        # medians from fewer than 10 haloes are not drawn
        right.plot(pe.MASSES, [m if (g >= 1).sum() >= 10 else np.nan for m, g in zip(med, groups)], color=colour, marker=".")

    fine = np.logspace(7, 9, 80)
    for name, relation, style in (("Moster 2013", l.moster13_mstar, "k-."), ("Moster 2018", moster, "k-"),
                                  ("Behroozi 2019", l.behroozi19, "k:")):
        right.plot(fine, [float(np.squeeze(relation(np.array([m]), 0.1))) for m in fine], style, lw=1, label=name)

    left.axvline(8.5e7, color="0.5", ls=":", lw=1)
    left.text(8.0e7, 0.45, "Nadler+2020\nupper limit", ha="right", fontsize=8, color="0.3")
    left.set(xscale="log", ylim=(-0.03, 1.03), xlabel=r"M$_h$ [M$_\odot$]", ylabel=r"fraction with M$_*$ $\geq$ 1 M$_\odot$", title="Occupation")
    left.legend(fontsize=8, loc="upper left")
    right.set(xscale="log", yscale="log", xlim=(8e6, 1.3e9), ylim=(0.5, 5e4), xlabel=r"M$_h$ [M$_\odot$]",
              ylabel=r"M$_*$ [M$_\odot$]", title="Occupied haloes (medians of 10 or more)")
    right.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "shell_reion_range.png", dpi=150)
    print(f"\nsaved {OUT / 'shell_reion_range.png'}")


def main():
    if "plot" not in sys.argv[1:]:
        todo = []
        for z_reion in Z_REION:
            select(z_reion)
            pe.RUNS.mkdir(parents=True, exist_ok=True)
            todo += [(z_reion, c) for c in range(pe.CHUNKS) if not pe.path(CASE + (c,)).is_file()]
        print(f"{len(todo)} runs to do", flush=True)
        with Pool(9, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run, todo))
    analyse()


if __name__ == "__main__":
    main()
