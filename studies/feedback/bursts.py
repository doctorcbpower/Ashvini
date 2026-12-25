"""
histories.py with burstier star formation. A record only: Ashvini runs unchanged.

    python -m studies.feedback.bursts

A burst factor b gathers the stars of b x T_FB of the model's star formation into one T_FB episode, so bursts recur every
b x T_FB and the time-averaged rate is unchanged. The gas mass is the model's at that moment. An episode is left out where
b x T_FB exceeds the age of the universe, and the burst never exceeds the gas mass. Writes OUT/shell_bursts.npz and .png.
"""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ashvini import config, utils
from ashvini.constants import Z_SUN
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes.imf import sn_per_msun

from .common import OUT
from .histories import T_FB_GYR
from .shell import Shell
from .spread import solve

REDSHIFTS = (10, 8, 6, 4, 3, 2, 1, 0.4, 0)
BOOSTS = (1, 3, 10, 30, 100)
N_EACH = 10
COLUMNS = ("m0", "z", "boost", "pressure", "eps", "hot", "reach")


def main():
    warnings.filterwarnings("ignore")
    cfg = config.override(**{"reion.form": "equilibrium"})
    nu_SN = sn_per_msun(cfg.sn)
    d = np.load(OUT / "trees" / "narrow_40.npz")
    pick = np.concatenate([np.flatnonzero(d["m0"] == m)[:N_EACH] for m in np.unique(d["m0"])])
    hm, z, m0 = d["hm"][pick], d["z"], d["m0"][pick]
    t = utils.time_at_z(z)
    state, _ = GridIntegrator(cfg).run(hm, np.maximum(np.gradient(hm, t, axis=1), 0.0), z)

    rows, failed, capped = [], 0, 0
    for z_s in REDSHIFTS:
        j = int(np.argmin(np.abs(z - z_s)))
        for i in range(len(hm)):
            gas, M_h = state.gas_mass[i, j], hm[i, j]
            stars = state.stars_mass[i, j] - np.interp(t[j] - T_FB_GYR, t, state.stars_mass[i])
            if not (gas > 0 and stars > 0):
                continue
            Z_rel = state.gas_metals[i, j] / gas / Z_SUN
            for boost in BOOSTS:
                if boost * T_FB_GYR > t[j]:
                    continue
                burst = min(boost * stars, gas)
                capped += burst < boost * stars
                shell = Shell(z[j], np.log10(M_h), gas / M_h, burst, nu_SN)
                for pressure in (False, True):
                    try:
                        out = solve(shell, Z_rel, pressure)
                    except (RuntimeError, ValueError) as error:
                        failed += 1
                        print(f"  failed: z={z_s} history {i} boost {boost} pressure={pressure}: {error}")
                        continue
                    hot = out is not None and out["t_hot"] is not None
                    reach = 0.0 if out is None else out["R"].max() / shell.R_vir
                    rows.append((m0[i], z_s, boost, pressure, burst / gas, hot, reach))
        print(f"z = {z_s} done", flush=True)

    data = dict(zip(COLUMNS, np.array(rows, dtype=float).T))
    np.savez(OUT / "shell_bursts.npz", **data)
    masses = np.unique(m0)
    print(f"\n{len(rows) // 2} bursts; {capped} capped at the gas mass; {failed} failed solves")
    for pressure, name in ((0, "no internal pressure"), (1, "internal pressure")):
        for key, label, test in (("reach", "fraction passing R_vir", lambda x: x >= 1), ("hot", "fraction staying hot", lambda x: x > 0)):
            print(f"\n{name}: {label}\n final log M   z    " + "".join(f"b={b:<6}" for b in BOOSTS))
            for m in masses:
                for z_s in (8, 4, 2, 1, 0):
                    cells = []
                    for b in BOOSTS:
                        k = (data["m0"] == m) & (data["z"] == z_s) & (data["pressure"] == pressure) & (data["boost"] == b)
                        cells.append(f"{np.mean(test(data[key][k])):<8.2f}" if k.any() else "-       ")
                    print(f"   {np.log10(m):5.2f}    {z_s:3}    " + "".join(cells))

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, masses):
        for colour, b in zip(plt.cm.plasma(np.linspace(0, 0.85, len(BOOSTS))), BOOSTS):
            for pressure, style in ((1, "--"), (0, "-")):
                zs, frac = [], []
                for z_s in REDSHIFTS:
                    k = (data["m0"] == m) & (data["z"] == z_s) & (data["pressure"] == pressure) & (data["boost"] == b)
                    if k.any():
                        zs.append(1 + z_s)
                        frac.append(np.mean(data["reach"][k] >= 1))
                ax.plot(zs, frac, style, color=colour, label=f"b = {b}" if pressure == 0 else None)
        ax.set_title(f"final log M_h = {np.log10(m):.1f}", fontsize=10)
        ax.set_xscale("log")
    for ax in axes[1]:
        ax.set_xlabel("1 + z")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"fraction passing R$_{vir}$")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Bursts every b x 30 Myr, same mean star formation rate; solid no internal pressure, dashed with", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "shell_bursts.png", dpi=150)
    print(f"saved {OUT / 'shell_bursts.png'}")


if __name__ == "__main__":
    main()
