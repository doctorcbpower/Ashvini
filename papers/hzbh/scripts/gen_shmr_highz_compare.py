"""
Stellar-to-halo mass relations of Moster et al. (2013) and Behroozi et al. (2013) evaluated at z = 5 to 10.

Purpose: show how far apart two published median relations are where the black-hole paper needs a host anchor, and give the
halo mass that an observed stellar mass implies in each.  Neither relation is constrained over the whole range:
Moster et al. (2013) fit stellar mass functions to z ~ 4, Behroozi et al. (2013) to z = 8.  Beyond those redshifts the
curves are extrapolations of the fitted functional forms and are drawn dashed.  Nothing here is a calibration.

Moster et al. (2013, MNRAS 428, 3121), the fit that includes observational mass errors (Table 1, Eqs 2 and 11-14).
    m/M = 2 N(z) [ (M/M1)^(-beta) + (M/M1)^(gamma) ]^(-1),   M = virial mass of the main halo,  z/(z+1) = 1 - a
    log M1 = 11.590 + 1.195 z/(z+1)     N = 0.0351 - 0.0247 z/(z+1)
    beta   = 1.376  - 0.826 z/(z+1)     gamma = 0.608 + 0.329 z/(z+1)
    Chabrier IMF; WMAP7-scaled Millennium haloes; fixed intrinsic scatter of 0.15 dex.

Behroozi et al. (2013, ApJ 770, 57), best-fitting parameters (Section 3, after Eq. 4 and Eq. 3).
    log10 M* = log10(eps M1) + f(log10(Mh/M1)) - f(0)
    f(x) = -log10(10^(alpha x) + 1) + delta [log10(1 + exp(x))]^gamma / (1 + exp(10^(-x)))
    nu = exp(-4 a^2)
    log10 eps = -1.777 + [-0.006 (a-1) - 0.000 z] nu - 0.119 (a-1)
    log10 M1  = 11.514 + [-1.793 (a-1) - 0.251 z] nu
    alpha     = -1.412 + 0.731 (a-1) nu
    delta     = 3.508 + [2.608 (a-1) - 0.043 z] nu
    gamma     = 0.316 + [1.319 (a-1) + 0.279 z] nu
    Chabrier IMF; Bolshoi haloes (Omega_m = 0.27, h = 0.7); halo mass is the Bryan and Norman (1998) virial mass; stellar masses
    are the observed, surviving masses.

Caveats carried into any use of the output
    * The median relation is not the mean halo mass at fixed stellar mass: scatter at fixed halo mass and the steep mass
      function bias the inverse (Behroozi et al. footnote 5).  The inverse is used below only to compare the two relations.
    * Halo-mass definitions (virial, Bryan and Norman) differ from the 200 rho_crit of the Ashvini trees by tens of per cent.
    * Both stellar masses are surviving masses, not mass formed.

Usage:   python gen_shmr_highz_compare.py [--outdir DIR]
Output:  DIR/shmr_highz_summary.txt, DIR/fig_shmr_highz.{pdf,png}, DIR/fig_halo_mass_from_mstar.{pdf,png}
"""
from ashvini.paths import output_dir
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

F_BARYON = 0.158            # Omega_b / Omega_m for the Planck-like values used in Ashvini; only used for the efficiency axis
MOSTER_ZMAX = 4.0           # highest redshift with a stellar mass function in the fit
BEHROOZI_ZMAX = 8.0


# ----------------------------------------------------------------------------------------------------------------
# The two relations: median stellar mass for a central galaxy in a halo of mass Mh (Msun) at redshift z
# ----------------------------------------------------------------------------------------------------------------
def moster13_mstar(mh, z):
    s = z / (z + 1.0)
    logm1 = 11.590 + 1.195 * s
    n = 0.0351 - 0.0247 * s
    beta = 1.376 - 0.826 * s
    gamma = 0.608 + 0.329 * s
    r = np.asarray(mh, dtype=float) / 10.0 ** logm1
    return mh * 2.0 * n / (r ** -beta + r ** gamma)


def behroozi13_mstar(mh, z):
    a = 1.0 / (1.0 + z)
    nu = np.exp(-4.0 * a * a)
    log_eps = -1.777 + (-0.006 * (a - 1.0) - 0.000 * z) * nu - 0.119 * (a - 1.0)
    log_m1 = 11.514 + (-1.793 * (a - 1.0) - 0.251 * z) * nu
    alpha = -1.412 + 0.731 * (a - 1.0) * nu
    delta = 3.508 + (2.608 * (a - 1.0) - 0.043 * z) * nu
    gamma = 0.316 + (1.319 * (a - 1.0) + 0.279 * z) * nu

    def f(x):
        return (-np.log10(10.0 ** (alpha * x) + 1.0)
                + delta * np.log10(1.0 + np.exp(x)) ** gamma / (1.0 + np.exp(10.0 ** (-x))))

    x = np.log10(np.asarray(mh, dtype=float)) - log_m1
    with np.errstate(over="ignore"):
        return 10.0 ** (log_eps + log_m1 + f(x) - f(0.0))


RELATIONS = {"Moster+13": (moster13_mstar, MOSTER_ZMAX, "#D55E00"),
             "Behroozi+13": (behroozi13_mstar, BEHROOZI_ZMAX, "#0072B2")}


def halo_mass_from_mstar(relation, mstar, z, lo=7.0, hi=14.5, min_slope=0.3):
    """Invert the median relation on a log grid.

    The inverse is only meaningful while M* still rises appreciably with Mh.  Where the local slope d log M* / d log Mh falls
    below `min_slope` (after it has first exceeded it) the relation has saturated, a small change in stellar mass then maps to
    an enormous change in halo mass, and the function returns nan.  The extrapolated Behroozi et al. relation saturates in
    this way at z ~ 10 above M* ~ 2e9 Msun.
    """
    logmh = np.linspace(lo, hi, 4000)
    with np.errstate(over="ignore"):
        ms = relation(10.0 ** logmh, z)
    slope = np.gradient(np.log10(ms), logmh)
    rising = np.where(slope > min_slope)[0]
    if len(rising) == 0:
        return np.nan
    start = rising[0]
    after = np.where(slope[start:] <= min_slope)[0]
    stop = start + (after[0] if len(after) else len(logmh) - start)
    logmh, ms = logmh[start:stop], ms[start:stop]
    if len(ms) < 2 or mstar < ms[0] or mstar > ms[-1]:
        return np.nan
    return 10.0 ** np.interp(np.log10(mstar), np.log10(ms), logmh)


# ----------------------------------------------------------------------------------------------------------------
# Checks and summary
# ----------------------------------------------------------------------------------------------------------------
def checks(log):
    log("Sanity values at z = 0, Mh = 1e12 Msun: Moster+13 M* = %.2e, Behroozi+13 M* = %.2e" %
        (moster13_mstar(1e12, 0.0), behroozi13_mstar(1e12, 0.0)))
    log("  (both should be a few 1e10 Msun, a stellar-to-halo ratio of a few per cent)")
    for z in (0.0, 4.0, 8.0):
        mh = np.logspace(9, 14, 2000)
        e_m = moster13_mstar(mh, z) / mh
        e_b = behroozi13_mstar(mh, z) / mh
        log("  z = %.0f peak M*/Mh: Moster %.4f at Mh = %.1e; Behroozi %.4f at Mh = %.1e" %
            (z, e_m.max(), mh[e_m.argmax()], e_b.max(), mh[e_b.argmax()]))


def summary(log):
    log("")
    log("Halo mass implied by a stellar mass, from the inverse of each median relation (see caveats in the header)")
    log("M*       z    Mh Moster+13   Mh Behroozi+13   difference [dex, B minus M]   note")
    for ms in (1e7, 1e8, 1e9, 1e10):
        for z in (5.0, 7.0, 10.0):
            mh_m = halo_mass_from_mstar(moster13_mstar, ms, z)
            mh_b = halo_mass_from_mstar(behroozi13_mstar, ms, z)
            diff = np.log10(mh_b / mh_m) if np.isfinite(mh_m) and np.isfinite(mh_b) else np.nan
            note = []
            if not np.isfinite(mh_b):
                note.append("Behroozi relation saturated: no meaningful halo mass")
            if not np.isfinite(mh_m):
                note.append("Moster out of range")
            if z > MOSTER_ZMAX:
                note.append("Moster extrapolated")
            if z > BEHROOZI_ZMAX:
                note.append("Behroozi extrapolated")
            log("%.0e  %4.0f   %.2e       %.2e         %6.2f                        %s" % (ms, z, mh_m, mh_b, diff, ", ".join(note)))
    log("")
    log("Baryon conversion efficiency M*/(f_b Mh) at the peak of each relation, with f_b = %.3f" % F_BARYON)
    mh = np.logspace(8, 13, 3000)
    for z in (5.0, 7.0, 10.0):
        for name, (rel, _, _) in RELATIONS.items():
            eff = rel(mh, z) / (F_BARYON * mh)
            log("  z = %4.1f %-11s peak %.3f at Mh = %.1e; above 1 anywhere: %s" % (z, name, eff.max(), mh[eff.argmax()], bool((eff > 1).any())))


# ----------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------
def load_style():
    style = Path(__file__).resolve().parent / "mnras_science.mplstyle"
    if style.exists():
        plt.style.use(str(style))


def fig_relations(outdir):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), sharey=True)
    mh = np.logspace(8.0, 13.0, 400)
    for ax, z in zip(axes, (5.0, 7.0, 10.0)):
        for name, (rel, zmax, col) in RELATIONS.items():
            ls = "-" if z <= zmax else "--"
            ax.loglog(mh, rel(mh, z) / mh, color=col, ls=ls, lw=1.6, label=name + ("" if z <= zmax else " (extrapolated)"))
        ax.axhline(F_BARYON, color="0.5", lw=0.8, ls=":")
        ax.text(1.2e8, F_BARYON * 1.12, "$f_{\\rm b}$", color="0.4", fontsize=8)
        ax.set_title("$z=%d$" % z, fontsize=10)
        ax.set_xlabel("$M_{\\rm halo}$ [$M_\\odot$]")
        ax.set_ylim(1e-5, 0.3)
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("$M_\\star / M_{\\rm halo}$")
    fig.suptitle("Median stellar-to-halo mass ratio. Solid: within the redshift range of the fit; dashed: extrapolated", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("pdf", "png"):
        fig.savefig(outdir / ("fig_shmr_highz." + ext), dpi=200)
    plt.close(fig)


def fig_inverse(outdir):
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    zs = np.arange(4.0, 10.01, 0.5)
    for ms, ls in ((1e8, ":"), (1e9, "--"), (1e10, "-")):
        for name, (rel, zmax, col) in RELATIONS.items():
            mh = np.array([halo_mass_from_mstar(rel, ms, z) for z in zs])
            ax.semilogy(zs, mh, color=col, ls=ls, lw=1.5,
                        label=("$M_\\star=10^{%d}\\,M_\\odot$" % round(np.log10(ms))) if name == "Moster+13" else None)
    ax.axvline(MOSTER_ZMAX, color="#D55E00", lw=0.6, alpha=0.6)
    ax.axvline(BEHROOZI_ZMAX, color="#0072B2", lw=0.6, alpha=0.6)
    ax.text(MOSTER_ZMAX + 0.05, 0.03, "Moster fit limit", color="#D55E00", fontsize=7, transform=ax.get_xaxis_transform())
    ax.text(BEHROOZI_ZMAX + 0.05, 0.03, "Behroozi fit limit", color="#0072B2", fontsize=7, transform=ax.get_xaxis_transform())
    ax.text(7.05, 5.2e11, "Behroozi $10^{10}$: curve ends\nwhere the relation saturates", color="#0072B2", fontsize=7)
    ax.plot([], [], color="#D55E00", label="Moster+13")
    ax.plot([], [], color="#0072B2", label="Behroozi+13")
    ax.set_xlabel("redshift")
    ax.set_ylabel("halo mass implied by $M_\\star$ [$M_\\odot$]")
    ax.set_xlim(4, 10)
    ax.set_ylim(8e9, 6e12)
    ax.legend(fontsize=7, loc="upper center", ncol=2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(outdir / ("fig_halo_mass_from_mstar." + ext), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--outdir", default=str(output_dir("paper_figures", "shmr_highz")))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    load_style()
    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    checks(log)
    summary(log)
    fig_relations(outdir)
    fig_inverse(outdir)
    (outdir / "shmr_highz_summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
