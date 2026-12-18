"""
CONTROL run of the representative-trajectories figure (paper Figure 1).

Identical to gen_fig3_trajectories.py + plot_fig3_trajectories.py (paper
model as published: nuclear-only star formation, AGN wind only) except:
  * trees use CosmoData(redshift=[PK_Z]); PK_Z=5.0 (the default) is the anchor
    redshift; with the fixed foraois barrier PK_Z=0.0 gives the same trees;
  * stellar winds are switched OFF.
PAIRED: trees are built once per mass and run with winds off (control) and on (nuclear-driven, extranuclear sink).
Nothing here is written to the paper directory.
"""
from ashvini.paths import output_dir, foraois_root, foraois_config
import sys
import json
from pathlib import Path

PK_Z = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0

FORAOIS_SRC = str(foraois_root() / "src")
FORAOIS_CONFIG = foraois_config("menon_power_2024.yml")
sys.path.insert(0, FORAOIS_SRC)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from foraois import cosmo_utils, ZhangHuiMergerTree
from foraois.utils import io as pymctrees_io
from ashvini import pymctrees_adapter
from ashvini.paper_reservoir import (
    interpolate_tree_onto_grid, grumpy_halo_growth_rate,
    critical_seed_paper, run_reservoir_paper, M_HOT_FIDUCIAL,
)
from ashvini.paper_reservoir_params import PAPER_PARAMS
from ashvini.utils import time_at_z, z_at_time

HERE = Path(__file__).parent
OUTDIR = output_dir("paper_figures")
tag = f"paired_pk{PK_Z:g}"

run_params = pymctrees_io.get_params(FORAOIS_CONFIG)
h = run_params["Cosmology"]["h"]
cosmo_data = cosmo_utils.CosmoData(run_params, redshift=[PK_Z])
tree_gen = ZhangHuiMergerTree(cosmo_data, run_params, model="cdm")

N_TREES, DZ, M_RES = 200, 0.05, 1e4
MASSES = [3.0e10, 3.0e11, 3.0e13]
FIDUCIAL = dict(eta_acc=PAPER_PARAMS.eta_acc, epsilon_sf=PAPER_PARAMS.epsilon_sf,
                sigma_lnj=PAPER_PARAMS.sigma_lnj)

t_seed = float(time_at_z(np.array([25.0]))[0])
t_anchor = float(time_at_z(np.array([5.0]))[0])
target_z = z_at_time(np.linspace(t_seed, t_anchor, 401))

data = {}
for i, M0 in enumerate(MASSES):
    hm, zz, *_ = pymctrees_adapter.build_forest_for_bin(
        tree_gen, M0, h, N_TREES, z0=5.0, z_max=25.0, m_res_msun=M_RES, dz=DZ, backend="numba", rng_seed=11 + i)
    Mh = interpolate_tree_onto_grid(hm, zz, target_z)
    rate = grumpy_halo_growth_rate(hm, zz, target_z)
    res = {}
    for name, on in (("off", False), ("on", True)):
        Mc, *_ = critical_seed_paper(Mh, target_z, f_bh=PAPER_PARAMS.f_bh, seed_mass_lo=1e-2, seed_mass_hi=1e9,
                                     n_iter=50, halo_growth_rate=rate, stellar_winds=on, **FIDUCIAL)
        idx = int(np.nanargmin(np.abs(Mc - np.nanmedian(Mc))))
        res[name] = (Mc, idx)
    Mc, idx = res["on"]
    seed = float(Mc[idx])
    o_off = run_reservoir_paper(Mh, target_z, 1e5, halo_growth_rate=rate, stellar_winds=False, **FIDUCIAL)
    o_on = run_reservoir_paper(Mh, target_z, 1e5, halo_growth_rate=rate, stellar_winds=True, **FIDUCIAL)
    dt = np.diff(o_on["cosmic_time"])
    ej = (o_on["mdot_out_sn"][:, 1:] * dt).sum(axis=1); infl = (o_on["mdot_in"][:, 1:] * dt).sum(axis=1)
    print(f"M0={M0:.0e}: median M_seed,crit off={np.nanmedian(res['off'][0]):.3e} on={np.nanmedian(Mc):.3e} "
          f"({np.nanmedian(Mc)/np.nanmedian(res['off'][0]):.3f}x) | at seed=1e5, median z=5: M*/Mh off={np.median(o_off['stars_mass'][:,-1])/M0:.2e} "
          f"on={np.median(o_on['stars_mass'][:,-1])/M0:.2e}; wind-ejected/inflowed gas={np.median(ej/infl):.2e}", flush=True)
    out = run_reservoir_paper(Mh[idx:idx + 1], target_z, seed, chi_crit=PAPER_PARAMS.chi_crit,
                              halo_growth_rate=rate[idx:idx + 1], stellar_winds=True, **FIDUCIAL)
    kappa = float(out["kappa_edd"]); A = out["A_bh"][0]; bh = out["bh_mass"][0]
    with np.errstate(divide="ignore", invalid="ignore"):
        M1 = A / (kappa * PAPER_PARAMS.chi_crit); M2 = A / kappa
    reg = np.full(len(bh), "S", dtype="<U1")
    reg[(bh >= M1) & (bh < M2)] = "E"; reg[bh >= M2] = "G"; reg[A <= 0] = "S"
    data[M0] = dict(seed=seed, z=target_z, halo=out["halo_mass"][0], gas=out["gas_mass"][0],
                    stars=out["stars_mass"][0], bh=bh, regime=reg, median_seed=float(np.nanmedian(Mc)))
    print(f"M0={M0:.1e} median M_seed,crit={np.nanmedian(Mc):.3e}  rep. seed={seed:.3e}  "
          f"z=5: Mstar={out['stars_mass'][0,-1]:.2e} Mgas={out['gas_mass'][0,-1]:.2e} MBH={bh[-1]:.2e}", flush=True)

json.dump({str(k): {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in v.items()} for k, v in data.items()},
          open(OUTDIR / f"{tag}.json", "w"))

plt.style.use(str(HERE / "mnras_science.mplstyle")); plt.rcParams["axes.grid"] = False
titles = {3.0e10: r"$M_{\rm halo}(z=5)=3\times10^{10}\,M_\odot$", 3.0e11: r"$M_{\rm halo}(z=5)=3\times10^{11}\,M_\odot$",
          3.0e13: r"$M_{\rm halo}(z=5)=3\times10^{13}\,M_\odot$"}
rc = {"S": "#fde0dd", "E": "#deebf7", "G": "#e5f5e0"}
rl = {"S": "S: supply-rich/throttled", "E": "E: Eddington-limited", "G": "G: gas-supply-limited"}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
for ax, M0 in zip(axes, MASSES):
    d = data[M0]; z = d["z"]; m = z <= 25.0
    z, halo, gas, st, bh, reg = z[m], d["halo"][m], d["gas"][m], d["stars"][m], d["bh"][m], d["regime"][m]
    ch = np.where(reg[1:] != reg[:-1])[0] + 1; ed = np.concatenate(([0], ch, [len(reg) - 1]))
    for a, b in zip(ed[:-1], ed[1:]):
        ax.axvspan(z[a], z[b], color=rc[reg[a]], lw=0, zorder=0)
    ax.plot(z, halo, color="0.2", lw=1.3, label=r"$M_{\rm halo}$"); ax.plot(z, gas, color="C0", lw=1.2, label=r"$M_{\rm gas}$")
    ax.plot(z, st, color="C2", lw=1.2, label=r"$M_\star$"); ax.plot(z, bh, color="C3", lw=1.4, label=r"$M_{\rm BH}$")
    if M0 > M_HOT_FIDUCIAL and (halo >= M_HOT_FIDUCIAL).any():
        ax.axvline(z[halo >= M_HOT_FIDUCIAL][0], color="0.35", lw=0.7, ls="--", zorder=1)
    pos = np.concatenate([gas[gas > 0], st[st > 0], bh[bh > 0]])
    ax.set_yscale("log"); ax.set_xlim(25, 5); ax.set_ylim(pos.min() * 0.3, max(halo.max(), bh.max()) * 3.0)
    ax.set_xlabel(r"$z$"); ax.set_title(titles[M0], fontsize=8.0); ax.set_ylabel(r"Mass $[M_\odot]$")
lh, ll = axes[0].get_legend_handles_labels()
rh = [Patch(facecolor=rc[k], edgecolor="none", label=rl[k]) for k in "SEG"]
fig.legend(lh + rh, ll + [p.get_label() for p in rh], loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=4, fontsize=7.0, frameon=False)
fig.tight_layout()
fig.savefig(OUTDIR / f"fig_representative_trajectories_{tag}.png", dpi=300)
print("saved", OUTDIR / f"fig_representative_trajectories_{tag}.png")
