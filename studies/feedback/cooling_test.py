"""
Would supernova-heated gas cool before it leaves the disc? A record only: Ashvini runs with its own feedback along each
history (baseline settings) and nothing here feeds back into it.

    python -m studies.feedback.cooling_test [CPUS]      after `dorcha_sweep export`; writes OUT/cooling_test.npz and .png

At each output time with new stars, the young stars are those of the last T_FB = 30 Myr (mean rate over the interval) and all
the reservoir gas sits in a uniform disc: half-mass radius and half-height H as in processes.escape.disc_gas_state (spin of
cfg.disc, turbulence SIGMA). Three tests, all with processes.hot_halo_correa18.cooling_function_cie (approximate):

    single    one remnant: does it form its shell inside H? (processes.escape.cooling_radius_cm, not checked against its paper)
    ejecta    King's test: the shocked supernova ejecta alone, in a bubble of radius H driven by all the young stars
    mixed     the smallest fraction f of the swept-up disc gas that must be mixed into that hot interior for it to cool
              before the bubble reaches H

The bubble radius is R = 0.763 (L t^3 / rho)^(1/5) with thermal energy 5/11 L t (Weaver et al. 1977, from memory). Episodes with
fewer than one supernova, or whose bubble does not reach H within T_FB, are counted separately. Fractions are weighted by the
young stellar mass. SIZES multiplies the disc radius, to stand in for a spread of spins and more compact star-forming gas.
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config, utils
from ashvini.components.disc import scale_length_kpc
from ashvini.components.escape import HALF_MASS_IN_SCALE_LENGTHS
from ashvini.components.gates import GatedStarFormation
from ashvini.constants import Msun_g, Z_SUN, k_B, kpc_cm, m_H, m_p
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes import escape, halo
from ashvini.processes.hot_halo_correa18 import X_H, cooling_function_cie
from ashvini.processes.imf import sn_per_msun

from . import dorcha as d
from . import dorcha_sweep as ds
from .baseline import SETTINGS
from .common import OUT

T_FB, MYR, E_SN, M_EJ, MU = 30.0, 3.1557e13, 1e51, 10.0, 0.6
SIGMA = 1.0e6                            # turbulent velocity of the disc, cm/s
SIZES = (1.0 / 3.0, 1.0, 3.0)
MIX = np.concatenate([[0.0], np.logspace(-5, 0, 101)])
N_PER_BIN = 60                           # satellites per bin of peak mass
EDGES = (7.0, 8.0, 8.5, 9.0, 10.0)


def cooling_time(n_H_hot, rho_hot, T, Z_rel):
    return 1.5 * rho_hot / (MU * m_p) * k_B * T / (n_H_hot ** 2 * cooling_function_cie(T, Z_rel))


def episode(M_h, z, gas, metals, m_young, nu_SN, cfg, size):
    """(category, single cools, ejecta cools, f needed, n_H, t_break Myr); category 0 tested, 1 under one SN, 2 no breakout."""
    R = HALF_MASS_IN_SCALE_LENGTHS * float(scale_length_kpc(M_h, z, cfg)) * size * kpc_cm
    H, _, n_H = escape.disc_gas_state(gas * Msun_g, R, halo.v_circ_cms(M_h, z), SIGMA)
    H, n_H = float(H), float(n_H)
    Z_rel = max(metals / gas / Z_SUN, 0.01)
    single = float(escape.cooling_radius_cm(n_H, Z_rel)) < H
    n_sn = nu_SN * m_young
    if n_sn < 1:
        return 1, single, False, np.nan, n_H, np.nan
    rho = n_H * m_H / X_H
    L = n_sn * E_SN / (T_FB * MYR)
    t = (H / 0.763) ** (5.0 / 3.0) * (rho / L) ** (1.0 / 3.0)
    if t > T_FB * MYR:
        return 2, single, False, np.nan, n_H, t / MYR
    volume = 4.0 / 3.0 * np.pi * H ** 3
    mass = n_sn * M_EJ * Msun_g * t / (T_FB * MYR) + MIX * rho * volume
    rho_hot = mass / volume
    T = 2.0 / 3.0 * (5.0 / 11.0 * L * t) * MU * m_p / (k_B * mass)
    cools = cooling_time(X_H * rho_hot / m_p, rho_hot, T, Z_rel) < t
    f = MIX[np.argmax(cools)] if cools.any() else np.inf
    return 0, single, bool(cools[0]), f, n_H, t / MYR


def episodes(M_h, z, gas, stars, metals, cfg, nu_SN):
    """One row per (output time with new stars, disc size) along one history."""
    t = utils.time_at_z(z) * 1000.0                                  # Myr
    rows = []
    for j in range(1, len(z)):
        formed = (stars[j] - stars[j - 1]) / (1.0 - SETTINGS["sf.return_fraction"])
        g, Z = 0.5 * (gas[j - 1] + gas[j]), 0.5 * (metals[j - 1] + metals[j])
        if not (formed > 0 and g > 0 and M_h[j] > 0):
            continue
        m_young = formed * min(1.0, T_FB / (t[j] - t[j - 1]))
        for size in SIZES:
            weight = formed
            rows.append((M_h[j], z[j], size, weight, *episode(M_h[j], z[j], g, Z, m_young, nu_SN, cfg, size)))
    return rows


def satellite(i):
    warnings.filterwarnings("ignore")
    cfg = config.override(**SETTINGS)
    a = ds.inputs()
    s = d.integrate(a["z"], a["hm"], i, 7.0, "fixed")
    return episodes(a["hm"][i], a["z"], s.gas_mass[0], s.stars_mass[0], s.gas_metals[0], cfg, sn_per_msun(cfg.sn))


def central_episodes():
    cfg = config.override(**SETTINGS)
    nu_SN, a, rows = sn_per_msun(cfg.sn), ds.inputs(), []
    for k in (0, 1):
        z, mass = a[f"c_z{k}"], a[f"c_mass{k}"]
        if not len(mass):
            continue
        it = GridIntegrator(cfg)
        it.star_formation = GatedStarFormation(it.star_formation, cfg)
        s, _ = it.run(mass, a[f"c_rate{k}"], z)
        nodes = np.unique(np.linspace(0, len(z) - 1, 150).astype(int))
        for i in range(len(mass)):
            rows += episodes(mass[i, nodes], z[nodes], s.gas_mass[i, nodes], s.stars_mass[i, nodes], s.gas_metals[i, nodes], cfg, nu_SN)
    return rows


COLUMNS = ("M_h", "z", "size", "weight", "category", "single", "ejecta", "f_mix", "n_H", "t_break")


def table(name, x, edges):
    print(f"\n{name}\n  halo mass then   size   stars with: <1 SN  no breakout  tested | of tested: ejecta cool  cool with f<=0.01  f<=0.1"
          "   median n_H   single remnant cools")
    for lo, hi in zip(edges[:-1], edges[1:]):
        for size in SIZES:
            k = (x["M_h"] >= 10 ** lo) & (x["M_h"] < 10 ** hi) & (x["size"] == size)
            if not k.any():
                continue
            w = x["weight"][k]
            share = lambda b: np.sum(w[b]) / w.sum()
            tested = x["category"][k] == 0
            of = lambda b: np.sum(w[tested & b]) / w[tested].sum() if tested.any() else np.nan
            order = np.argsort(x["n_H"][k])
            median = x["n_H"][k][order][np.searchsorted(np.cumsum(w[order]), 0.5 * w.sum())]
            print(f"  {lo:4.1f}-{hi:4.1f}  {size:8.2f}  {share(x['category'][k] == 1):16.2f} {share(x['category'][k] == 2):12.2f} "
                  f"{share(tested):7.2f} | {of(x['ejecta'][k] > 0):20.2f} {of(x['f_mix'][k] <= 0.01):18.2f} {of(x['f_mix'][k] <= 0.1):7.2f}"
                  f" {median:12.2g} {share(x['single'][k] > 0):22.2f}")


def main():
    cpus = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    a = ds.inputs()
    rng = np.random.default_rng(3)
    pick = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        group = np.flatnonzero((a["peak"] >= 10 ** lo) & (a["peak"] < 10 ** hi))
        pick += list(rng.permutation(group)[:N_PER_BIN])
    with ProcessPoolExecutor(cpus) as pool:
        sats = [r for rows in pool.map(satellite, [int(i) for i in pick], chunksize=2) for r in rows]
    out = {}
    for name, rows, edges in (("satellites", sats, EDGES), ("centrals", central_episodes(), (8.0, 9.0, 10.0, 11.0, 12.0, 13.0))):
        x = dict(zip(COLUMNS, np.array(rows, dtype=float).T))
        out.update({f"{name}_{k}": v for k, v in x.items()})
        table(name, x, edges)
    np.savez(OUT / "cooling_test.npz", **out)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, name in zip(axes, ("satellites", "centrals")):
        x = {k: out[f"{name}_{k}"] for k in COLUMNS}
        bins = np.arange(np.log10(x["M_h"].min()), np.log10(x["M_h"].max()) + 0.4, 0.4)
        for size, colour in zip(SIZES, ("C3", "k", "C0")):
            y = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                k = (x["M_h"] >= 10 ** lo) & (x["M_h"] < 10 ** hi) & (x["size"] == size) & (x["category"] == 0)
                y.append(np.sum(x["weight"][k & (x["f_mix"] <= 0.1)]) / x["weight"][k].sum() if k.sum() >= 20 else np.nan)
            ax.plot(10 ** (0.5 * (bins[:-1] + bins[1:])), y, "o-", color=colour, label=f"disc radius x {size:.2g}")
        ax.set(xscale="log", xlabel=r"halo mass at the time [M$_\odot$]", title=name, ylim=(0, 1.02))
    axes[0].set_ylabel("stars whose bubble cools with f < 0.1")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "cooling_test.png", dpi=150)
    print(f"\nsaved cooling_test.npz and .png in {OUT}")


if __name__ == "__main__":
    main()
