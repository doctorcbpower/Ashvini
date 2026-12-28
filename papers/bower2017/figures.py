"""
The analytic curves of Figures 2 to 5 of Bower et al. (2017, MNRAS 465, 32), "The dark nemesis of galaxy formation".

    python -m papers.bower2017.figures

Writes fig2.png to fig5.png under $ASHVINI_OUTPUT_DIR/bower2017 and prints the checks against numbers read off the paper.
The EAGLE simulation results and the observed black hole masses in those figures are not reproduced.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from ashvini.constants import m_p
from ashvini.cosmology import FlatLCDM
from ashvini.paths import output_dir
from ashvini.processes import buoyancy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hzbh" / "scripts"))
from gen_shmr_highz_compare import moster13_mstar  # noqa: E402

COSMOLOGY = FlatLCDM(0.307, 0.693, 67.77)          # Section 3.1
h, OMEGA_B, X_H = 0.6777, 0.04825, 0.75
M_SEED, M_HALO_SEED, T_INF_GYR = buoyancy.M_SEED, buoyancy.M_HALO_SEED, buoyancy.T_INF_GYR


def delta(z):
    return buoyancy.delta(z, COSMOLOGY.omega_m, COSMOLOGY.omega_lambda)


def halo_growth(M, z):
    """Eq. 11, Msun per Gyr."""
    return 7.0e10 * (M / 1.0e12) * (0.51 + 0.75 * z) * delta(z) ** 1.5


def n_bh(M, z):
    return buoyancy.central_density(M, delta(z))


def cap(M, z, x0):
    return float(buoyancy.binding_energy_limit(M, z, COSMOLOGY, h=h, x0=x0))


def trajectory(t_seed, x0, steps=600):
    """Halo and black hole mass from seeding at age t_seed (Gyr) to z = 0."""
    t = np.linspace(t_seed, float(COSMOLOGY.time_at_z(0.0)), steps)
    z = np.maximum(COSMOLOGY.z_at_time(t), 0.0)
    halo, bh = np.full(steps, M_HALO_SEED), np.full(steps, M_SEED)
    for i in range(1, steps):
        dt = t[i] - t[i - 1]
        mid = halo[i - 1] + 0.5 * dt * halo_growth(halo[i - 1], z[i - 1])
        z_mid = 0.5 * (z[i - 1] + z[i])
        halo[i] = halo[i - 1] + dt * halo_growth(mid, z_mid)
        limit = cap(halo[i], z[i], x0)
        bondi = float(buoyancy.bondi_growth(bh[i - 1], n_bh(mid, z_mid), dt))
        bh[i] = max(bh[i - 1], min(bondi, limit))
    return halo, bh


def figure2(x0, out):
    t0 = float(COSMOLOGY.time_at_z(0.0))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ages = (0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0)
    for age, colour in zip(ages, ("m", "b", "g", "r", "y", "c", "k")):
        halo, bh = trajectory(age, x0)
        ax.plot(np.log10(halo), np.log10(bh), color=colour, label=f"seeded at {age} Gyr")
    final = np.array([[x[-1] for x in trajectory(age, x0)] for age in np.concatenate([np.linspace(0.4, 3, 60), np.linspace(3.1, t0 - 0.05, 40)])])
    order = np.argsort(final[:, 0])
    Mh, Mbh = final[order, 0], final[order, 1]
    ax.plot(np.log10(Mh), np.log10(Mbh), "k--", lw=2.5, label="z = 0")
    ax.set(xlim=(10.5, 13.4), ylim=(5, 10.4), xlabel=r"log(halo mass / M$_\odot$)", ylabel=r"log(M$_{BH}$ / M$_\odot$)")
    ax.legend(fontsize=7, loc="lower right")
    inset = ax.inset_axes([0.14, 0.63, 0.32, 0.33])
    t = np.linspace(0.0, 0.9999 * T_INF_GYR, 2000)
    inset.plot(t, np.log10(M_SEED / (1.0 - t / T_INF_GYR)), "g")
    inset.axvline(T_INF_GYR, color="k", ls=":")
    inset.set(xlim=(0, 20), ylim=(5.1, 10), xlabel="time / Gyr")
    fig.tight_layout()
    fig.savefig(out / "fig2.png", dpi=150)
    return Mh, Mbh


def figure3(out, z=1.0):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True)
    n_c = 30 * 200 * float(COSMOLOGY.rho_crit_cgs(z)) * OMEGA_B * X_H / m_p
    for ax, M in zip(axes, (1e11, 1e12, 1e13)):
        T_c = 1.4e6 * (M / 1e12) ** (2.0 / 3.0) * delta(z)
        n_out = 0.1 * (M / 1e12) ** (1.0 / 3.0) * delta(z) ** 2
        n_end = (n_c * T_c * n_out ** (2.0 / 3.0) / 3.0e7) ** 0.6           # adiabatic, to the corona's pressure
        ax.annotate("", (np.log10(n_end), np.log10(3e7 * (n_end / n_out) ** (2.0 / 3.0))), (np.log10(n_out), np.log10(3e7)),
                    arrowprops=dict(arrowstyle="-|>", color="k"))
        ax.plot(np.log10(n_c), np.log10(T_c), "k+", ms=30, mew=2)
        ax.set(xlim=(-4.5, 2), ylim=(3.5, 8), title=f"z = {z:g}, M = {M:.0e}", xlabel=r"log$_{10}$(n$_H$ / cm$^{-3}$)")
    axes[0].set_ylabel(r"log$_{10}$(T / K)")
    fig.tight_layout()
    fig.savefig(out / "fig3.png", dpi=150)


def figure4(Mh, Mbh, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.plot(np.log10(moster13_mstar(Mh, 0.0)), np.log10(Mbh), "k--", lw=2.5)
    ax.set(xlim=(9, 12.5), ylim=(5, 10.5), xlabel=r"log$_{10}$(M$_*$ / M$_\odot$)", ylabel=r"log$_{10}$(M$_{BH}$ / M$_\odot$)")
    fig.tight_layout()
    fig.savefig(out / "fig4.png", dpi=150)


def figure5(out):
    M = np.logspace(10, 13.5, 100)
    fig, ax = plt.subplots(figsize=(5, 4))
    for z, colour in zip((0.0, 1.0, 2.0, 3.5), ("c", "b", "g", "r")):
        ax.plot(np.log10(M), np.log10(n_bh(M, z)), "--", color=colour, label=f"z = {z:g}")
    ax.set(xlim=(10, 13.5), ylim=(-2.5, 3), xlabel=r"log$_{10}$(M$_{200}$ / M$_\odot$)", ylabel=r"log$_{10}$(n$_H$ / cm$^{-3}$)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig5.png", dpi=150)


def main():
    out = output_dir("bower2017")
    # x0, the one number the paper does not give: set so that the z = 0 capped relation passes through the end of the dashed
    # line in Figure 2, (log M_h, log M_BH) = (13.33, 8.92) as read off the plot.
    x0 = brentq(lambda x: np.log10(cap(10 ** 13.33, 0.0, x)) - 8.92, 0.01, 1.0)
    Mh, Mbh = figure2(x0, out)
    figure3(out)
    figure4(Mh, Mbh, out)
    figure5(out)
    print(f"x0 = {x0:.3f} (fitted)")
    print("check                                                  here    paper (read off the figures)")
    for age, paper in ((0.4, 13.33), (2.0, 11.43)):
        print(f"log M_h today, seeded at {age} Gyr{'':20s}{np.log10(trajectory(age, x0)[0][-1]):6.2f}    {paper}")
    print(f"log M_h where M_BH = 1e7 on the z = 0 relation{'':8s}{np.interp(7.0, np.log10(Mbh), np.log10(Mh)):6.2f}    11.95")
    print(f"log M_BH at log M_h = 12.6 on the z = 0 relation{'':6s}{np.interp(12.6, np.log10(Mh), np.log10(Mbh)):6.2f}    8.2")
    print(f"log M_h where K_outflow = K_halo at z = 0 (eqs 3, 4){'':2s}{np.log10(1e12 * (8 / 7) ** (9 / 8)):6.2f}    12.0 (eq. 5)")
    print(f"saved fig2.png to fig5.png in {out}")


if __name__ == "__main__":
    main()
