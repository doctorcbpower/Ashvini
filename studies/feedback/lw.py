"""
A Lyman-Werner background, with and without baryon-dark matter streaming, in place of the fixed H2 gate (M_h >= 7e5 Msun) of
the everything-on runs of reion_range.py.

    python -m studies.feedback.lw          run what is missing, then analyse
    python -m studies.feedback.lw plot     analyse what has been run
    python -m studies.feedback.lw nolw     run the background-off cases (J21 = 0), which isolate streaming; no figure

    threshold   Kulkarni, Visbal & Bryan (2021), arXiv:2010.04169, eqs 2-4; J21 without the 4 pi. Simulated for z = 15-30,
                J21 <= 30 and used here down to z_reion: an extrapolation. Coefficients checked against the paper
    J21(z)      mean background of Incatasciato, Khochfar & Onorbe (2023), arXiv:2301.08242, 6 < z < 23 (eq. 2n, checked
                against the paper), extrapolated above z = 23
    streaming   0 to 60 km/s (at recombination), one value for every halo; streaming.py averages over its distribution

A halo at or above the atomic cooling threshold (T_vir >= 1e4 K) forms stars whatever J21 is, and below z_reion only such
haloes do, as before. Same histories and seeds as reion_range.py.
"""
import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini.constants import Msun_g
from ashvini.cosmology import PLANCK18
from ashvini.processes.cooling import cooling_halo_mass_threshold

from . import lowmass as l
from . import photo_events as pe
from . import reion_range as rr
from .common import OUT

ROOT = OUT / "photo_events_lw"
Z_REION = (6.0, 8.0)
VARIANTS = {"lw": 0.0, "lw_v15": 15.0, "lw_stream": 30.0, "lw_v45": 45.0, "lw_v60": 60.0}     # streaming velocity, km/s
NOLW = {f"nolw_v{v:g}": v for v in VARIANTS.values()}      # the same velocities with no background


def J21(z):
    x = 1.0 + z
    return 10 ** (2.119 - 0.1117 * x - 2.782e-3 * x ** 2)


def M_H2(z, J, v):
    """Minimum halo mass (Msun) for H2 cooling: Kulkarni et al. (2021) eqs 2-4."""
    M20 = 1.96e5 * (1 + J) ** 0.80 * (1 + v / 30.0) ** 1.83 * (1 + J * v / 3.0) ** -0.06
    alpha = 1.64 * (1 + J) ** 0.36 * (1 + v / 30.0) ** -0.62 * (1 + J * v / 3.0) ** 0.13
    return M20 * ((1.0 + z) / 21.0) ** -alpha


def gate(z_reion, v, background=True):
    def can_form_stars(history, t):
        M, z = history.mass_at_t(t), history.z_at_t(t)
        M_g = M * Msun_g
        atomic = cooling_halo_mass_threshold(M_g, z, PLANCK18, T_vir_K=l.T_ATOMIC)
        if z < z_reion:
            return bool(atomic > 0)
        return bool(atomic > 0 or cooling_halo_mass_threshold(M_g, z, PLANCK18, mass=M_H2(z, J21(z) if background else 0.0, v) * Msun_g) > 0)
    return can_form_stars


def select(z_reion, variant):
    l.Z_REION = z_reion
    pe.RUNS = ROOT / f"z{z_reion:g}_{variant}"
    pe.EDIT = lambda integ: setattr(integ, "can_form_stars", gate(z_reion, {**VARIANTS, **NOLW}[variant], variant not in NOLW))


def run(job):
    z_reion, variant, chunk = job
    select(z_reion, variant)
    pe.run(rr.CASE + (chunk,))


def analyse():
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey="row")
    logm = np.log10(pe.MASSES)
    for col, z_reion in enumerate(Z_REION):
        for variant, colour in (("H2 gate", "k"), ("lw", "C0"), ("lw_stream", "C3")):
            if variant == "H2 gate":
                rr.select(z_reion)
            else:
                select(z_reion, variant)
            r = pe.load(*rr.CASE)
            groups = [rr.SURVIVING * r["stars"][r["m0"] == m] for m in pe.MASSES]
            frac = np.array([np.mean(g > 0.5) for g in groups])
            med = [np.median(g[g > 0.5]) if (g > 0.5).sum() >= 10 else np.nan for g in groups]
            scat = [np.ptp(np.percentile(np.log10(g[g > 0.5]), [16, 84])) / 2 if (g > 0.5).sum() >= 10 else np.nan for g in groups]
            print(f"\nz_reion {z_reion:g}, {variant}: half occupied at {10 ** np.interp(0.5, frac, logm):.2e}")
            print(f"  fraction {np.round(frac, 2)}\n  median M*", ["%.1e" % m for m in med], f"\n  scatter {np.round(scat, 2)}")
            axes[0, col].plot(pe.MASSES, frac, color=colour, marker=".", label=variant)
            axes[1, col].plot(pe.MASSES, med, color=colour, marker=".")
        axes[0, col].set(xscale="log", xlim=(1e7, 1.3e9), title=rf"z$_{{reion}}$ = {z_reion:g}")
        axes[0, col].axvline(8.5e7, color="0.5", ls=":", lw=1)
        axes[1, col].set(yscale="log", xlabel=r"M$_h$ [M$_\odot$]")
    axes[0, 0].set_ylabel("fraction with stars")
    axes[1, 0].set_ylabel(r"median M$_*$, occupied [M$_\odot$]")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "shell_lw.png", dpi=150)
    print(f"\nsaved {OUT / 'shell_lw.png'}")


def main():
    if "plot" not in sys.argv[1:]:
        todo = []
        for z_reion in Z_REION:
            for variant in (NOLW if "nolw" in sys.argv[1:] else VARIANTS):
                select(z_reion, variant)
                pe.RUNS.mkdir(parents=True, exist_ok=True)
                todo += [(z_reion, variant, c) for c in range(pe.CHUNKS) if not pe.path(rr.CASE + (c,)).is_file()]
        print(f"{len(todo)} runs to do", flush=True)
        with Pool(9, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run, todo))
    if "nolw" not in sys.argv[1:]:
        analyse()


if __name__ == "__main__":
    main()
