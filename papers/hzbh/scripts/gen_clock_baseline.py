"""
Clock-only baseline: how many e-folds of black-hole growth does cosmic time allow, and how many does a given
observed black hole need from a given seed?

Nothing here involves gas supply, star formation or the host galaxy.  It isolates the first of the three limits
(time) so that its room for manoeuvre is visible before any supply physics is added.

Physics, in order
-----------------
1.  Growth at a constant accretion rate relative to Eddington:
        d ln M / dt = 1 / t_efold,        t_efold = [eps / (1 - eps)] * t_Edd / g
    where t_Edd = sigma_T c / (4 pi G m_p) (about 0.45 Gyr), eps is the radiative efficiency and g is the mass accretion
    rate in units of the Eddington rate at the same eps (g = 1 is Eddington-limited growth; g > 1 is super-Eddington
    in mass, with the luminosity left unspecified).
2.  The black hole accretes for a fraction `duty` of the time between the start of sustained growth, z_start, and
    the observation, z_obs.  Both enter only through the product duty * g, so they are degenerate: the script
    reports the product, never the two separately.
3.  Available e-folds:   N_avail = duty * (t(z_obs) - t(z_start)) / t_efold(eps, g=1)  * g
    Required e-folds:    N_req   = ln(M_BH_obs / M_seed)
    Slack:               N_avail - N_req        (negative means the seed is excluded)
    Smallest allowed seed:  M_seed_min = M_BH_obs * exp(-N_avail)
4.  The observed black hole mass is M_BH_obs = R * M_star.  An uncertainty of 0.4 dex in R M_star is
    0.4 * ln(10) = 0.92 e-folds, which is used below as the margin on every verdict.

Cosmology: flat Lambda-CDM, H0 = 67.8 km/s/Mpc, Omega_m = 0.308, no radiation, with the closed-form cosmic time of
`MENON_POWER_2024` in ashvini/cosmology.py, so that this clock is the one the reservoir model uses.  The closed form is checked against
astropy (needs astropy; the check is skipped with a message if it is missing) and against MENON_POWER_2024 itself if
the Ashvini package can be imported.

Usage:   python gen_clock_baseline.py [--outdir DIR]
Output:  DIR/clock_efolds_grid.txt       N_avail on the (z_start, z_obs, eps) grid at duty*g = 1
         DIR/clock_verdicts.csv          every (M_star, R, seed, z_obs, z_start, eps, duty*g) combination
         DIR/clock_summary.txt           the checks, and the cases where one e-fold of margin changes the verdict
         DIR/fig_clock_baseline.{pdf,png}, fig_clock_all_targets.{pdf,png}, fig_clock_duty_g.{pdf,png}
"""
from ashvini.paths import output_dir
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------------------------------------------
# Constants (cgs) and cosmology
# ----------------------------------------------------------------------------------------------------------------
SIGMA_T = 6.6524587321e-25     # cm^2
C_LIGHT = 2.99792458e10        # cm / s
G_GRAV = 6.67430e-8            # cm^3 / g / s^2
M_PROTON = 1.67262192369e-24   # g
GYR_S = 3.15576e16             # s in a Julian Gyr
MPC_CM = 3.0856775814913673e24

H0_KMS_MPC = 67.8
OMEGA_M = 0.308
OMEGA_L = 1.0 - OMEGA_M

T_EDD_GYR = SIGMA_T * C_LIGHT / (4.0 * np.pi * G_GRAV * M_PROTON) / GYR_S      # about 0.45 Gyr
EFOLD_PER_DEX = np.log(10.0)                                                    # 1 dex = 2.303 e-folds


def time_at_z(z):
    """Cosmic time in Gyr, flat matter + Lambda, closed form (identical to MENON_POWER_2024.time_at_z)."""
    h0_per_gyr = H0_KMS_MPC * 1.0e5 / MPC_CM * GYR_S
    x = np.sqrt(OMEGA_L / OMEGA_M) * (1.0 + np.asarray(z, dtype=float)) ** -1.5
    return 2.0 / (3.0 * h0_per_gyr * np.sqrt(OMEGA_L)) * np.arcsinh(x)


def t_efold_gyr(eps):
    """e-folding time in Gyr for Eddington-limited growth (g = 1) at radiative efficiency eps."""
    return eps / (1.0 - eps) * T_EDD_GYR


def n_avail(z_start, z_obs, eps, duty_g=1.0):
    """E-folds available between z_start and z_obs.  duty_g is the product of duty cycle and the mass accretion
    rate in Eddington units."""
    return duty_g * (time_at_z(z_obs) - time_at_z(z_start)) / t_efold_gyr(eps)


def n_required(m_bh, m_seed):
    return np.log(m_bh / m_seed)


# ----------------------------------------------------------------------------------------------------------------
# Grids requested in the specification
# ----------------------------------------------------------------------------------------------------------------
Z_OBS = np.arange(5.0, 10.01, 0.5)
Z_START = np.array([8, 10, 12, 15, 20, 25, 30, 35], dtype=float)
EPSILONS = [0.06, 0.1, 0.2, 0.3]
DUTY_G = [1.0, 0.5, 0.2, 2.0, 5.0]        # first entry is the reference; products of duty cycle and g
SEEDS = [1e2, 1e3, 1e5, 1e6]
M_STAR = [1e8, 1e9, 1e10]
RATIOS = [0.01, 0.1, 0.5]
MARGIN = 0.4 * EFOLD_PER_DEX              # one-sigma systematic of 0.4 dex, in e-folds (0.92)

EPS_COLOURS = {0.06: "#0072B2", 0.1: "#000000", 0.2: "#D55E00", 0.3: "#CC79A7"}
START_COLOURS = plt.cm.viridis(np.linspace(0.05, 0.9, len(Z_START)))


# ----------------------------------------------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------------------------------------------
def run_checks(log):
    ok = True

    log("Cosmology: flat LCDM, H0 = %.1f, Omega_m = %.3f; t_Edd = %.4f Gyr" % (H0_KMS_MPC, OMEGA_M, T_EDD_GYR))
    for z in (25, 15, 10, 7, 5):
        log("  t(z=%2d) = %.4f Gyr" % (z, time_at_z(z)))

    try:
        from astropy.cosmology import FlatLambdaCDM
        cos = FlatLambdaCDM(H0=H0_KMS_MPC, Om0=OMEGA_M, Tcmb0=0.0)
        zz = np.array([5, 7, 10, 15, 25, 35], dtype=float)
        rel = np.max(np.abs(cos.age(zz).value / time_at_z(zz) - 1.0))
        log("Check against astropy FlatLambdaCDM(Tcmb0=0): max relative difference %.2e" % rel)
        ok &= rel < 1e-6
    except ImportError:
        log("Check against astropy skipped (astropy not installed)")

    try:                                    # the reservoir model's own clock, if the package is importable
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from ashvini.cosmology import MENON_POWER_2024
        pc = MENON_POWER_2024
        rel = np.max(np.abs(pc.time_at_z(Z_OBS) / time_at_z(Z_OBS) - 1.0))
        log("Check against ashvini MENON_POWER_2024: max relative difference %.2e" % rel)
        ok &= rel < 1e-10
    except Exception as exc:                # import errors of any kind: this check is a convenience
        log("Check against ashvini MENON_POWER_2024 skipped (%s)" % type(exc).__name__)

    n = float(n_avail(25.0, 5.0, 0.1))
    log("z_start = 25 to z_obs = 5 at eps = 0.1: %.2f e-folds (crib sheet: about 20.8)" % n)
    ok &= 20.5 < n < 21.2

    nreq = float(n_required(1e8, 1e3))
    log("Seed 1e3 to M_BH = 1e8 needs %.2f e-folds (11.51 expected)" % nreq)
    ok &= abs(nreq - 11.513) < 0.01

    n2 = float(n_avail(15.0, 7.0, 0.1))
    log("z_start = 15 to z_obs = 7 at eps = 0.1: %.2f e-folds available; slack for the 1e3 seed to 1e8: %.2f" % (n2, n2 - nreq))
    ok &= abs(n2 - 9.9) < 0.3

    log("Factor of 100 in seed mass = %.3f e-folds = %.0f Myr at eps = 0.1" % (np.log(100.0), np.log(100.0) * t_efold_gyr(0.1) * 1e3))
    for eps in EPSILONS:
        log("  eps = %.2f: t_efold = %.1f Myr" % (eps, t_efold_gyr(eps) * 1e3))
    log("Checks %s" % ("passed" if ok else "FAILED"))
    return ok


# ----------------------------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------------------------
def write_grid(path):
    """N_avail on the (z_start, z_obs) grid for each eps, duty*g = 1."""
    with open(path, "w") as f:
        f.write("# Available e-folds for duty*g = 1 (Eddington-limited, accreting all the time)\n")
        f.write("# flat LCDM H0=%.1f Om=%.3f; t_Edd=%.4f Gyr\n" % (H0_KMS_MPC, OMEGA_M, T_EDD_GYR))
        for eps in EPSILONS:
            f.write("\n# eps = %.2f, t_efold = %.1f Myr\n" % (eps, t_efold_gyr(eps) * 1e3))
            f.write("z_start\\z_obs " + " ".join("%6.1f" % z for z in Z_OBS) + "\n")
            for zs in Z_START:
                row = [("%6.2f" % n_avail(zs, zo, eps)) if zo < zs else "     -" for zo in Z_OBS]
                f.write("%13.0f " % zs + " ".join(row) + "\n")


def build_verdicts():
    """One row per combination; verdict 'excluded' means slack < 0, 'marginal' means the verdict flips within one
    systematic (0.92 e-folds)."""
    rows = []
    for ms in M_STAR:
        for r in RATIOS:
            m_bh = r * ms
            for seed in SEEDS:
                if seed >= m_bh:
                    continue                   # seed already as massive as the target: no growth needed
                nreq = float(n_required(m_bh, seed))
                for zo in Z_OBS:
                    for zs in Z_START:
                        if zs <= zo:
                            continue
                        for eps in EPSILONS:
                            for dg in DUTY_G:
                                na = float(n_avail(zs, zo, eps, dg))
                                slack = na - nreq
                                verdict = "excluded" if slack < 0 else "allowed"
                                marginal = abs(slack) < MARGIN
                                rows.append((ms, r, m_bh, seed, zo, zs, eps, dg, na, nreq, slack, verdict, marginal))
    return rows


def write_verdicts(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["M_star", "R", "M_BH_obs", "M_seed", "z_obs", "z_start", "eps", "duty_times_g",
                    "N_avail", "N_req", "slack", "verdict", "within_one_systematic"])
        for r in rows:
            w.writerow(["%.3g" % r[0], r[1], "%.3g" % r[2], "%.3g" % r[3], r[4], r[5], r[6], r[7],
                        "%.3f" % r[8], "%.3f" % r[9], "%.3f" % r[10], r[11], int(r[12])])


def summarise(rows, log):
    """Reference case (duty*g = 1, eps = 0.1) at z_obs = 7, z_start = 15 and 20: which seeds are excluded, and
    which verdicts sit within one systematic of flipping."""
    log("")
    log("Reference case duty*g = 1, eps = 0.1, z_obs = 7.  '-' allowed, 'X' excluded, '?' within 0.92 e-folds of the boundary")
    for zs in (15.0, 20.0):
        log("  z_start = %.0f (N_avail = %.2f)" % (zs, n_avail(zs, 7.0, 0.1)))
        log("    M_star    R      M_BH      " + "  ".join("seed %.0e" % s for s in SEEDS))
        for ms in M_STAR:
            for r in RATIOS:
                cells = []
                for seed in SEEDS:
                    sel = [x for x in rows if x[0] == ms and x[1] == r and x[3] == seed and x[4] == 7.0
                           and x[5] == zs and x[6] == 0.1 and x[7] == 1.0]
                    if not sel:
                        cells.append("   n/a   ")     # seed at or above the target mass
                        continue
                    x = sel[0]
                    cells.append("    %s    " % ("?" if x[12] else ("X" if x[11] == "excluded" else "-")))
                log("    %.0e  %.2f  %.1e   %s" % (ms, r, r * ms, " ".join(cells)))
    ref = [x for x in rows if x[7] == 1.0 and x[6] == 0.1]
    log("")
    log("Of %d reference-case combinations (eps = 0.1, duty*g = 1): %d excluded, %d within one systematic of the boundary"
        % (len(ref), sum(x[11] == "excluded" for x in ref), sum(x[12] for x in ref)))
    flip = [x for x in ref if x[12]]
    log("A 0.4 dex change in R M_star (or in any of the clock ingredients totalling 0.92 e-folds) flips the verdict in %.0f%% of them"
        % (100.0 * len(flip) / max(len(ref), 1)))


# ----------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------
def load_style():
    style = Path(__file__).resolve().parent / "mnras_science.mplstyle"
    if style.exists():
        plt.style.use(str(style))


def fig_baseline(outdir):
    """Figure 1: left, e-folds available against z_obs for each z_start (eps = 0.1) with the e-folds required by each
    seed for the reference target (R = 0.1, M_star = 1e9, M_BH = 1e8); right, the smallest allowed seed."""
    m_bh = 1e8
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))

    for zs, col in zip(Z_START, START_COLOURS):
        zo = Z_OBS[Z_OBS < zs]
        ax1.plot(zo, n_avail(zs, zo, 0.1), color=col, label="$z_{\\rm start}=%d$" % zs)
    for seed, ls in zip(SEEDS, (":", "--", "-.", (0, (1, 3)))):
        ax1.axhline(n_required(m_bh, seed), color="0.4", ls=ls, lw=1.0)
        ax1.text(10.02, n_required(m_bh, seed), "$10^{%d}\\,M_\\odot$" % round(np.log10(seed)), va="center", fontsize=8, color="0.3")
    ax1.set_xlabel("observation redshift $z_{\\rm obs}$")
    ax1.set_ylabel("e-folds")
    ax1.set_xlim(5, 10)
    ax1.set_title("available (curves) and required (grey) for $M_{\\rm BH}=10^8\\,M_\\odot$,\n$\\epsilon=0.1$, Eddington-limited, full duty cycle", fontsize=9)
    ax1.legend(fontsize=7, ncol=2, loc="upper right")

    zs_pair = {15.0: "-", 20.0: "--"}
    for eps in EPSILONS:
        for zs, ls in zs_pair.items():
            zo = Z_OBS[Z_OBS < zs]
            ax2.semilogy(zo, m_bh * np.exp(-n_avail(zs, zo, eps)), color=EPS_COLOURS[eps], ls=ls, lw=1.4,
                         label=("$\\epsilon=%.2f$" % eps) if zs == 15.0 else None)
    zo = Z_OBS[Z_OBS < 15.0]
    centre = m_bh * np.exp(-n_avail(15.0, zo, 0.1))
    ax2.fill_between(zo, centre * np.exp(-MARGIN), centre * np.exp(MARGIN), color="0.8", alpha=0.6, lw=0,
                     label="$\\pm0.4$ dex in $M_{\\rm BH}$ ($\\epsilon=0.1$, $z_{\\rm start}=15$)")
    for seed in SEEDS:
        ax2.axhline(seed, color="0.6", lw=0.7, ls=":")
    ax2.set_xlabel("observation redshift $z_{\\rm obs}$")
    ax2.set_ylabel("smallest allowed seed mass [$M_\\odot$]")
    ax2.set_ylim(1e-1, 1e8)
    ax2.set_xlim(5, 10)
    ax2.set_title("solid: $z_{\\rm start}=15$, dashed: $z_{\\rm start}=20$", fontsize=9)
    ax2.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(outdir / ("fig_clock_baseline." + ext), dpi=200)
    plt.close(fig)


def fig_all_targets(outdir):
    """The smallest allowed seed for every (M_star, R) in the specification (eps = 0.1, full duty cycle)."""
    fig, axes = plt.subplots(len(M_STAR), len(RATIOS), figsize=(10.5, 8.0), sharex=True, sharey=True)
    for i, ms in enumerate(M_STAR):
        for j, r in enumerate(RATIOS):
            ax = axes[i, j]
            m_bh = r * ms
            for zs, ls in ((15.0, "-"), (20.0, "--"), (25.0, ":")):
                zo = Z_OBS[Z_OBS < zs]
                ax.semilogy(zo, m_bh * np.exp(-n_avail(zs, zo, 0.1)), color="k", ls=ls, lw=1.3,
                            label="$z_{\\rm start}=%d$" % zs if (i, j) == (0, 0) else None)
            zo = Z_OBS[Z_OBS < 15.0]
            centre = m_bh * np.exp(-n_avail(15.0, zo, 0.1))
            ax.fill_between(zo, centre * np.exp(-MARGIN), centre * np.exp(MARGIN), color="0.8", alpha=0.6, lw=0)
            for seed in SEEDS:
                ax.axhline(seed, color="0.6", lw=0.7, ls=":")
            ax.axhline(m_bh, color="C3", lw=0.9)          # a seed above the target needs no growth
            ax.set_title("$M_\\star=10^{%d}\\,M_\\odot$, $R=%.2f$" % (round(np.log10(ms)), r), fontsize=9)
            ax.set_ylim(1e-2, 1e10)
            ax.set_xlim(5, 10)
            if i == len(M_STAR) - 1:
                ax.set_xlabel("$z_{\\rm obs}$")
            if j == 0:
                ax.set_ylabel("smallest allowed seed [$M_\\odot$]")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Clock only: $\\epsilon=0.1$, Eddington-limited, full duty cycle. Grey band: $\\pm0.4$ dex in $M_{\\rm BH}$ ($z_{\\rm start}=15$). Red line: the target mass.", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("pdf", "png"):
        fig.savefig(outdir / ("fig_clock_all_targets." + ext), dpi=200)
    plt.close(fig)


def fig_duty_g(outdir):
    """How duty cycle and super-Eddington mass accretion trade: only their product enters."""
    m_bh = 1e8
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    for dg, col in zip(DUTY_G, ("k", "C0", "C1", "C2", "C3")):
        zo = Z_OBS[Z_OBS < 15.0]
        ax.semilogy(zo, m_bh * np.exp(-n_avail(15.0, zo, 0.1, dg)), color=col, lw=1.4,
                    label="duty$\\times g=%.1f$" % dg)
    for seed in SEEDS:
        ax.axhline(seed, color="0.6", lw=0.7, ls=":")
    ax.set_xlabel("observation redshift $z_{\\rm obs}$")
    ax.set_ylabel("smallest allowed seed mass [$M_\\odot$]")
    ax.set_title("$M_{\\rm BH}=10^8\\,M_\\odot$, $\\epsilon=0.1$, $z_{\\rm start}=15$", fontsize=9)
    ax.set_ylim(1e-3, 1e8)
    ax.set_xlim(5, 10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(outdir / ("fig_clock_duty_g." + ext), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--outdir", default=str(output_dir("paper_figures", "clock_baseline")))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    load_style()

    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    ok = run_checks(log)
    write_grid(outdir / "clock_efolds_grid.txt")
    rows = build_verdicts()
    write_verdicts(rows, outdir / "clock_verdicts.csv")
    summarise(rows, log)
    fig_baseline(outdir)
    fig_all_targets(outdir)
    fig_duty_g(outdir)
    (outdir / "clock_summary.txt").write_text("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
