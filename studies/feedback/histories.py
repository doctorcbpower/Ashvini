"""
What the shell of spread.py would do at points along halo assembly histories. A record only: Ashvini runs with its own
feedback and nothing here feeds back into it.

    python -m studies.feedback.histories

At each sampled (history, redshift) the episode is the stars the model formed in the preceding T_FB, its gas mass spread as
f_g = M_gas / M_h in the isothermal halo of that moment, at the model's gas metallicity. Episodes are independent and the
halo does not grow while the shell moves. Gas counts as ejected if the shell passes R_vir (within spread.T_END = 1 Gyr).
Because the gas and stars come from the model's run, they already carry its own wind.
Writes OUT/shell_histories.npz and .png.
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
from .shell import KMS, MYR, T_FB, Shell
from .spread import solve

REDSHIFTS = (12, 10, 9, 8, 7, 6, 5, 4, 3, 2.5, 2, 1.5, 1, 0.7, 0.4, 0.2, 0)
N_EACH = 20            # histories sampled per final mass
T_FB_GYR = T_FB / MYR / 1000
COLUMNS = ("m0", "z", "M_h", "f_gas", "eps", "pressure", "hot", "reach", "t_cross", "v0_over_sigma")


def main():
    warnings.filterwarnings("ignore")
    cfg = config.override(**{"reion.form": "equilibrium"})
    nu_SN = sn_per_msun(cfg.sn)
    d = np.load(OUT / "trees" / "narrow_40.npz")
    pick = np.concatenate([np.flatnonzero(d["m0"] == m)[:N_EACH] for m in np.unique(d["m0"])])
    hm, z, m0 = d["hm"][pick], d["z"], d["m0"][pick]
    t = utils.time_at_z(z)
    state, _ = GridIntegrator(cfg).run(hm, np.maximum(np.gradient(hm, t, axis=1), 0.0), z)

    rows, failed, empty = [], 0, 0
    for z_s in REDSHIFTS:
        j = int(np.argmin(np.abs(z - z_s)))
        for i in range(len(hm)):
            gas, M_h = state.gas_mass[i, j], hm[i, j]
            stars = state.stars_mass[i, j] - np.interp(t[j] - T_FB_GYR, t, state.stars_mass[i])
            if not (gas > 0 and stars > 0 and M_h > 0):
                empty += 1
                continue
            shell = Shell(z[j], np.log10(M_h), gas / M_h, stars, nu_SN)
            Z_rel = state.gas_metals[i, j] / gas / Z_SUN
            for pressure in (False, True):
                try:
                    out = solve(shell, Z_rel, pressure)
                except (RuntimeError, ValueError) as error:
                    failed += 1
                    print(f"  failed: z={z_s} history {i} pressure={pressure}: {error}")
                    continue
                v0 = shell.start_velocity("energy", k=0) if pressure else shell.start_velocity("momentum")
                hot, reach, t_cross = False, 0.0, np.nan
                if out is not None:
                    R = out["R"] / shell.R_vir
                    hot, reach = out["t_hot"] is not None, R.max()
                    if reach >= 1:
                        t_cross = out["t"][np.argmax(R >= 1)] / MYR
                rows.append((m0[i], z_s, M_h, gas / M_h, stars / gas, pressure, hot, reach, t_cross, v0 / shell.sigma))
        print(f"z = {z_s} done", flush=True)

    data = dict(zip(COLUMNS, np.array(rows, dtype=float).T))
    np.savez(OUT / "shell_histories.npz", **data)
    masses = np.unique(m0)
    print(f"\n{len(rows) // 2} episodes; {empty} samples without gas or new stars; {failed} failed solves")
    print("\nfinal log M  z     f_g      M*new/M_gas   ejected: no pressure, pressure    stays hot: no p., p.    episodes")
    for m in masses:
        for z_s in (8, 4, 2, 1, 0):
            a = (data["m0"] == m) & (data["z"] == z_s) & (data["pressure"] == 0)
            b = (data["m0"] == m) & (data["z"] == z_s) & (data["pressure"] == 1)
            if not a.any():
                print(f"  {np.log10(m):5.2f}    {z_s:3}   no episodes")
                continue
            print(f"  {np.log10(m):5.2f}    {z_s:3}  {np.median(data['f_gas'][a]):7.3f}   {np.median(data['eps'][a]):9.3f}"
                  f"      {np.mean(data['reach'][a] >= 1):8.2f} {np.mean(data['reach'][b] >= 1):8.2f}"
                  f"          {np.mean(data['hot'][a]):8.2f} {np.mean(data['hot'][b]):6.2f}      {a.sum():4d}")
    for p, name in ((0, "no pressure"), (1, "pressure")):
        k = (data["pressure"] == p) & np.isfinite(data["t_cross"])
        if not k.any():
            print(f"time to pass R_vir, {name}: no episode passes it")
            continue
        print(f"time to pass R_vir, {name}: median {np.median(data['t_cross'][k]):.0f} Myr (16-84%: "
              f"{np.percentile(data['t_cross'][k], 16):.0f}-{np.percentile(data['t_cross'][k], 84):.0f})")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for colour, m in zip(plt.cm.viridis(np.linspace(0, 0.9, len(masses))), masses):
        for row, p in enumerate((0, 1)):
            zs, ejected, reach = [], [], []
            for z_s in REDSHIFTS:
                k = (data["m0"] == m) & (data["z"] == z_s) & (data["pressure"] == p)
                if k.sum() >= 5:
                    zs.append(1 + z_s)
                    ejected.append(np.mean(data["reach"][k] >= 1))
                    reach.append(np.median(data["reach"][k]))
            axes[row, 0].plot(zs, ejected, color=colour, label=f"{np.log10(m):.1f}")
            axes[row, 1].semilogy(zs, reach, color=colour)
    for row, name in enumerate(("no internal pressure", "internal pressure")):
        axes[row, 0].set_ylabel(f"{name}\nfraction ejecting")
        axes[row, 1].set_ylabel(r"median R$_{max}$ / R$_{vir}$")
        axes[row, 1].axhline(1, color="0.6", lw=0.8)
    if not (data["reach"][data["pressure"] == 0] > 0).any():
        axes[0, 1].text(0.5, 0.5, "the shell never moves out\nin any episode", ha="center", va="center",
                        transform=axes[0, 1].transAxes)
    for ax in axes[1]:
        ax.set_xlabel("1 + z")
        ax.set_xscale("log")
    axes[0, 0].legend(title="final log M_h", fontsize=8)
    fig.suptitle("The shell along assembly histories (recorded only; 30 Myr episodes)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "shell_histories.png", dpi=150)
    print(f"saved {OUT / 'shell_histories.png'}")


if __name__ == "__main__":
    main()
