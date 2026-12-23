"""Figures 2-4, 6-13, 16 and 17 of Kravtsov & Manwadkar (2022) from the output of run.py. Model only: no observational data."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import utils
from ashvini.constants import Z_SUN
from papers.kravtsov2022.run import OUT, WINDS

TITLES = {"fiducial": r"$\eta_{norm}=3.6,\ \eta_p=0.35$", "etap0.4": r"$\eta_{norm}=3.6,\ \eta_p=0.4$", "etap0": r"$\eta_{norm}=3.6,\ \eta_p=0$",
          "norm1.8": r"$\eta_{norm}=1.8,\ \eta_p=0.4$", "norm7.2": r"$\eta_{norm}=7.2,\ \eta_p=0.4$",
          "preventive": r"$\eta_{norm}=2.7,\ \epsilon_{pr}=0.6,\ \zeta_w=1.35$"}


def abundance_matching(halo_mass):
    """The paper's line in Figures 3-5: Behroozi et al. (2013) form, log M1 = 11.39, log eps = -1.69, alpha = -2, delta = 4.34, gamma = 0.53."""
    def f(x):
        return -np.log10(10 ** (-2.0 * x) + 1) + 4.34 * np.log10(1 + np.exp(x)) ** 0.53 / (1 + np.exp(10 ** -x))
    return 10 ** (-1.69 + 11.39 + f(np.log10(halo_mass) - 11.39) - f(0.0))


def magnitude(stars):
    """M_V from the paper's fit to its own model, M*/L_V = 2.85 + 0.1 M_V (eq. 38); NaN without stars."""
    grid = np.linspace(-23.0, 8.0, 3000)
    m = (2.85 + 0.1 * grid) * 10 ** (-0.4 * (grid - 4.83))
    return np.where(stars > m[-1], np.interp(np.log(np.maximum(stars, m[-1])), np.log(m[::-1]), grid[::-1]), np.nan)


def binned(x, y, q=(2.5, 50, 97.5), width=0.3, floor=1e-30):
    lx = np.log10(x)
    edges = np.arange(lx.min(), lx.max() + width, width)
    centre, out = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (lx >= a) & (lx < b) & np.isfinite(y)
        if s.sum() >= 10:
            centre.append(10 ** (0.5 * (a + b)))
            out.append(np.percentile(np.maximum(y[s], floor), q))
    return np.array(centre), np.array(out).T


def tau(z, stars, fraction):
    """Lookback time (Gyr) at which each galaxy had formed the given fraction of its final stellar mass."""
    t = utils.time_at_z(z)
    grown = np.maximum.accumulate(stars, axis=1) / np.maximum(stars.max(axis=1, keepdims=True), 1e-30)
    return t[-1] - t[np.argmax(grown >= fraction, axis=1)]


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=120)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    out = p.parse_args(argv).out
    load = lambda n: np.load(out / f"{n}.npz")
    fid = load("fiducial")
    z, m0 = fid["z"], fid["m0"]
    t = utils.time_at_z(z)

    fig, axes = plt.subplots(2, 2, figsize=(9, 8), sharex=True)
    for ax, target in zip(axes.flat, (6e7, 9e8, 4e9, 4e10)):       # the masses of the paper's four examples
        i = np.argmin(abs(np.log(m0 / target)))
        for key, label, c, ls in (("mass_history", r"$M_h$", "#5dade2", "-"), ("gas_history", r"$M_g$", "green", "-"), ("stars_history", r"$M_\star$", "orangered", "--"),
                                  ("gas_metals_history", r"$M_{Z,g}$", "royalblue", "-."), ("stars_metals_history", r"$M_{Z,\star}$", "indigo", ":")):
            y = fid[key][i]
            ax.plot(t[y > 0], y[y > 0], color=c, ls=ls, lw=2, label=label)
        ax.set(xscale="log", yscale="log", ylim=(1e-2, 1e12), xlabel="t (Gyr)", ylabel=r"$M\ (M_\odot)$")
    axes[0, 0].legend(fontsize=8)
    save(fig, out, "fig02_histories")

    def smhm(ax, data):
        s = data["stars"] > 0
        x, q = binned(data["m0"][s], data["stars"][s])
        ax.plot(data["m0"], data["stars"], ".", color="#1b1464", ms=2, alpha=0.4)
        ax.plot(x, q[1], color="#1b1464", lw=2, label="median")
        ax.plot(x, q[0], "--", color="#1b1464", lw=1)
        ax.plot(x, q[2], "--", color="#1b1464", lw=1)
        mm = np.logspace(7, 12, 200)
        ax.plot(mm, abundance_matching(mm), color="0.4", lw=2, label="paper's abundance matching line")
        ax.set(xscale="log", yscale="log", xlim=(3e7, 6e11), ylim=(1e1, 3e10), xlabel=r"$M_{h,peak}\ (M_\odot)$", ylabel=r"$M_\star\ (M_\odot)$")

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, name in zip(axes.flat, WINDS):
        smhm(ax, load(name))
        ax.set_title(TITLES[name], fontsize=10)
    axes[0, 0].legend(fontsize=8)
    save(fig, out, "fig03_stellar_halo_mass")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, zr) in zip(axes, (("fiducial", 6), ("zrei7", 7), ("zrei9", 9))):
        smhm(ax, load(name))
        ax.set_title(rf"$z_{{rei}}={zr}$")
    save(fig, out, "fig04_reionisation")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k, zz in enumerate(fid["z_save"]):
        h, s = fid["mass_at"][:, k], fid["stars_at"][:, k]
        ok = (h > 0) & (s > 0)
        x, q = binned(h[ok], s[ok])
        ax.plot(x, q[1], lw=2, label=f"z = {zz:.0f}")
    ax.set(xscale="log", yscale="log", xlabel=r"$M_h\ (M_\odot)$", ylabel=r"$M_\star\ (M_\odot)$")
    ax.legend()
    save(fig, out, "fig06_evolution")

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, name in zip(axes.flat, WINDS):
        d = load(name)
        ok = (d["stars"] > 1) & (d["gas"] > 0)
        for y, c, label in ((d["gas_metals"] / np.maximum(d["gas"], 1e-30) / Z_SUN, "royalblue", r"$Z_g$"),
                            (d["stars_metals"] / np.maximum(d["stars"], 1e-30) / Z_SUN, "indigo", r"$Z_\star$")):
            x, q = binned(d["stars"][ok], y[ok], width=0.5)
            ax.plot(d["stars"][ok], y[ok], ".", color=c, ms=2, alpha=0.3)
            ax.plot(x, q[1], color=c, lw=2, label=label)
        ax.set(xscale="log", yscale="log", xlim=(1e2, 3e10), ylim=(1e-3, 10), xlabel=r"$M_\star\ (M_\odot)$", ylabel=r"$Z/Z_\odot$")
        ax.set_title(TITLES[name], fontsize=10)
    axes[0, 0].legend()
    save(fig, out, "fig07_metallicity")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, label, ls in (("fiducial", r"$z_{rei}=6,\ Z_{IGM}=10^{-3}$", "-"), ("ZIGM-5", r"$z_{rei}=6,\ Z_{IGM}=10^{-5}$", "--"),
                            ("ZIGM-5_noUV", r"no reionisation, $10^{-5}$", ":")):
        d = load(name)
        ok = d["stars"] > 1
        x, q = binned(d["stars"][ok], d["stars_metals"][ok] / d["stars"][ok] / Z_SUN, width=0.4)
        ax.plot(x, q[1], ls, lw=2.5, label=label)
    ax.set(xscale="log", yscale="log", xlabel=r"$M_\star\ (M_\odot)$", ylabel=r"$Z_\star/Z_\odot$")
    ax.legend(fontsize=8)
    save(fig, out, "fig08_metallicity_floor")

    stars, gas, sfr = fid["stars"], fid["gas"], fid["sfr"] * 1e-9
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ok = fid["r_half"] > 0
    ax.plot(stars[ok], fid["r_half"][ok], ".", color="orangered", ms=3)
    ax.set(xscale="log", yscale="log", xlim=(1e2, 1e10), ylim=(5e-3, 30), xlabel=r"$M_\star\ (M_\odot)$", ylabel=r"$r_{1/2}$ (kpc)")
    save(fig, out, "fig09_sizes")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(stars, gas, ".", color="orangered", ms=3)
    ax.set(xscale="log", yscale="log", xlim=(1e4, 3e10), ylim=(1e5, 1e10), xlabel=r"$M_\star\ (M_\odot)$", ylabel=r"$M_g\ (M_\odot)$")
    save(fig, out, "fig10_gas")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, x, label, lim in zip(axes, (stars, gas), (r"$M_\star$", r"$M_g$"), ((1e5, 1e11), (1e5, 1e11))):
        ax.plot(x, sfr, ".", color="orangered", ms=3)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=(1e-5, 1), xlabel=label + r" $(M_\odot)$")
    axes[0].set_ylabel(r"SFR $(M_\odot\,yr^{-1})$")
    save(fig, out, "fig11_star_formation_rates")

    history = fid["stars_history"]
    rng = np.random.default_rng(3)
    pool = np.flatnonzero((stars > 1e4) & (stars < 1e9))
    pick = rng.choice(pool, min(40, len(pool)), replace=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    for i in pick:
        ax.plot(t[-1] - t, np.maximum.accumulate(history[i]) / history[i].max(), color="orangered", lw=1)
    ax.set(xlim=(13, 0), ylim=(0, 1.02), xlabel="lookback time (Gyr)", ylabel=r"$f_\star(<t)$")
    save(fig, out, "fig12_cumulative_histories")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True, sharey=True)
    for ax, (name, label) in zip(axes, (("zrei9", r"$z_{rei}=9$"), ("fiducial", r"$z_{rei}=6$"), ("noUV", "no reionisation"))):
        d = load(name)
        ok = d["stars"] > 7e3
        h = d["stars_history"][ok]
        sc = ax.scatter(tau(z, h, 0.5), tau(z, h, 0.9), c=np.log10(d["stars"][ok]), s=6, cmap="cool", vmin=4, vmax=9)
        ax.set(xlim=(13.5, 0), ylim=(13.5, 0), title=label, xlabel=r"$\tau_{50}$ (Gyr ago)")
    axes[0].set_ylabel(r"$\tau_{90}$ (Gyr ago)")
    fig.tight_layout()
    fig.colorbar(sc, ax=axes, label=r"$\log M_\star$", shrink=0.8)
    fig.savefig(out / "fig13_formation_times.png", dpi=120)
    plt.close(fig)

    runs = (("zrei9", r"$z_{rei}=9$", "--"), ("fiducial", r"$z_{rei}=6$", "-"), ("noUV", "no reionisation", ":"))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    edges = np.logspace(7.5, 10, 18)
    mid = np.sqrt(edges[1:] * edges[:-1])
    for name, label, ls in runs:
        d = load(name)
        lit = np.nan_to_num(magnitude(d["stars"]), nan=99.0) < 0
        ax.plot(mid, [lit[(d["m0"] >= a) & (d["m0"] < b)].mean() for a, b in zip(edges[:-1], edges[1:])], ls, color="#3b2f8c", lw=2, label=label)
    ax.set(xscale="log", xlabel=r"$M_{h,peak}\ (M_\odot)$", ylabel=r"$f(M_V<0)$")
    ax.legend()
    save(fig, out, "fig16_occupation")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, label, ls in runs:
        d = load(name)
        mv = np.nan_to_num(magnitude(d["stars"]), nan=8.0)
        x, q = binned(d["m0"], mv + 100.0, width=0.25)
        ax.plot(x, q[1] - 100.0, ls, color="#3b2f8c", lw=2, label=label)
        if name != "noUV":
            ax.fill_between(x, q[0] - 100.0, q[2] - 100.0, alpha=0.2)
    ax.set(xscale="log", xlim=(3e7, 2e11), ylim=(5, -18), xlabel=r"$M_{h,peak}\ (M_\odot)$", ylabel=r"$M_V$")
    ax.legend()
    save(fig, out, "fig17_magnitude")


if __name__ == "__main__":
    main()
