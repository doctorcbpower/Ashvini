"""
lowmass.py taken down to 10^6 Msun: final masses 10^6 to 10^8.5 in steps of 0.5 dex, 100 histories each.

    python -m studies.feedback.lowermass          run what is missing, then analyse
    python -m studies.feedback.lowermass plot     analyse what has been run

The settings, thresholds and reionization models are those of lowmass.py. The trees are resolved to 2e-4 of the final mass, not
1e-4: below that a 10^6 Msun tree needs sigma(M) under the range foraois has tabulated. Read with care: supernovae are continuous here, and
these haloes form too few stars for that to hold (the event integrator samples them one at a time), and the trees stop at
z = 20. Each run is kept in OUT/lowermass/.
"""
import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config
from ashvini.trees.foraois_adapter import build_forest_masses
from ashvini.processes.imf import sn_per_msun

from . import lowmass as l
from .common import FORAOIS_CONFIG, OUT

MASSES = 10.0 ** np.array([6.0, 6.5, 7.0, 7.5, 8.0, 8.5])
CHUNKS = 6
M_RES = 2e-4


def trees():
    path = OUT / "trees" / "lower_100.npz"
    if not path.is_file():
        m0 = np.repeat(MASSES, l.N_EACH)
        hm, _, z, _ = build_forest_masses(str(FORAOIS_CONFIG), m0, 0.0, 20.0, 1e-3, m_res_fraction=M_RES, seed=1, algorithm="zh",
                                          backend="numba")
        np.savez(path, hm=hm, z=z, m0=m0)
    d = np.load(path)
    return {k: d[k] for k in ("hm", "z", "m0")}


def setup():
    """Point lowmass at this mass range (in each process)."""
    l.MASSES, l.RUNS, l.CHUNKS = MASSES, OUT / "lowermass", CHUNKS
    l.trees = trees


def run(job):
    setup()
    l.run(job)


def analyse():
    sn = sn_per_msun(config.override().sn)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
    print(f"log M_h (z = 0) = {np.log10(MASSES)}; M* of haloes with stars (>= 1 Msun); SNe per Msun formed {sn:.4f}")
    for row, law in enumerate(l.LAWS):
        for col, feedback in enumerate(l.FEEDBACKS):
            ax = axes[row, col]
            for gate, colour in zip(l.GATES, ("C0", "C3")):
                for uv, style in zip(l.UV, ("-", ":", "--")):
                    jobs = [(law, feedback, uv, gate, c) for c in range(CHUNKS)]
                    if not all(l.path(j).is_file() for j in jobs):
                        print(f"missing: {law}, {feedback}, {gate}, {uv}")
                        continue
                    r = l.load(law, feedback, uv, gate)
                    groups = [r["stars"][r["m0"] == m] for m in np.unique(r["m0"])]
                    lit = [np.mean(g >= 1) for g in groups]
                    med = [np.median(g[g >= 1]) if (g >= 1).any() else np.nan for g in groups]
                    print(f"\n{law}, {feedback}, {gate}, {l.NAMES[uv]}")
                    print(f"  fraction with stars    {np.round(lit, 2)}")
                    print(f"  median M* of those     {['%.1e' % m for m in med]}")
                    print(f"  supernovae in median   {['%.1f' % (m * sn / (1 - l.base.RETURN)) for m in med]}")
                    ax.plot(MASSES, med, style, color=colour, marker=".", label=f"{gate}, {l.NAMES[uv]}")
            ax.set(xscale="log", yscale="log", title=f"{law} law, {feedback}")
    for ax in axes[1]:
        ax.set_xlabel(r"M$_h$ at z = 0 [M$_\odot$]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"median M$_*$ of haloes with stars [M$_\odot$]")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "shell_lowermass.png", dpi=150)
    print(f"\nsaved {OUT / 'shell_lowermass.png'}")


def main():
    setup()
    l.RUNS.mkdir(parents=True, exist_ok=True)
    if "plot" not in sys.argv[1:]:
        l.trees()
        jobs = [(law, fb, uv, gate, c) for law in l.LAWS for fb in l.FEEDBACKS for uv in l.UV for gate in l.GATES for c in range(CHUNKS)]
        todo = sorted((j for j in jobs if not l.path(j).is_file()), key=lambda j: j[1] == "bubble")
        print(f"{len(todo)} runs to do", flush=True)
        with Pool(9, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run, todo))
    analyse()


if __name__ == "__main__":
    main()
