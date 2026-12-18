"""
Validation figures for the revised reservoir model (paper_drivers.hzbh.model), one halo, no ensembles.

Each figure tests one property that the model must have, against something that is known independently of the code:

  fig_val_ledger        every baryon that entered the halo is accounted for at every step (conservation)
  fig_val_eddington     the Eddington step is exact: it matches the closed-form solution for any step length, where a
                        forward-Euler step would not (this is what makes the e-fold accounting trustworthy)
  fig_val_partition     the ratio of black hole growth to nuclear star formation, step by step, is eta_acc/eps_sf whenever
                        the black hole is supply-limited and falls below it when it is Eddington-limited (clock-limited)
  fig_val_convergence   nuclear stellar fraction, black hole growth factor and gas-limited fraction against the number of
                        time nodes, with and without sub-stepping
  fig_val_trajectory    the state of the model along one halo for a light and a heavy seed

The halo is halo 0 of the 1e10 Msun bin of tests/fixtures/merger_trees_fixture.h5 (the one used in docs/worked_example.md),
interpolated linearly in cosmic time onto a uniform time grid. A regression check against the frozen model is also run and
written to model_validation_summary.txt. Nothing in the model is modified; the script only calls it.

Run from the repository root:  python scripts/paper_figures/gen_model_validation.py
"""
from ashvini.paths import output_dir
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import paper_style as ps                                                     # noqa: E402
from ashvini import utils, reservoir_stock as frozen
from paper_drivers.hzbh import model as hzbh_model, critical_seed as hzbh_seed
from ashvini import cosmology as cosm
from ashvini.processes.black_holes import strict_eddington_step   # noqa: E402
from ashvini.paper_reservoir_params import PAPER_PARAMS                       # noqa: E402

OUT = output_dir("paper_figures", "model_validation")
OUT.mkdir(parents=True, exist_ok=True)
FIXTURE = ROOT / "tests" / "fixtures" / "merger_trees_fixture.h5"
COS = cosm.MENON_POWER_2024
HM, HR, ZT = utils.read_trees(str(FIXTURE), mass_bin=1e10)
ETA_OVER_EPS = PAPER_PARAMS.eta_acc / PAPER_PARAMS.epsilon_sf
LINES = []


def sl(s):
    """seed label, 10^k"""
    return f"$10^{{{int(round(np.log10(s)))}}}$"


def log(s=""):
    print(s)
    LINES.append(s)


def run(n_nodes, seed, n_sub=1, **kw):
    """Revised model (all three physics switches on) for halo 0 on a uniform-in-time grid of n_nodes nodes, z = 25 to 5."""
    z = cosm.uniform_time_grid(25.0, 5.0, n_nodes, COS)
    M = cosm.interpolate_tree_onto_grid(HM[0:1], ZT, z, COS)
    return hzbh_model.run(M, z, seed, cosmology=COS, n_sub=n_sub, **kw)


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


ps.apply()
plt.rcParams.update({"text.usetex": False})   # mathtext is enough for these labels; avoids needing a LaTeX install

# ---------------------------------------------------------------------------------------------------------------
# 0. Regression against the frozen model (legacy switches), on the fixture grid itself
# ---------------------------------------------------------------------------------------------------------------
log("0. Regression: v2 with LEGACY switches against the frozen model (fixture halo 0, Planck18 grid, rate inflow)")
for seed in (1e3, 1e6):
    a = frozen.run_reservoir_stock(HM[0:1], ZT, seed, halo_growth_rate=HR[0:1])
    b = hzbh_model.run(HM[0:1], ZT, seed, halo_growth_rate=HR[0:1], **dict(dm_nuclear=False, inflow="rate", cosmology=None, seed_trigger="start", cooling_T_vir_K=None))
    worst = max(np.max(np.abs(a[k] - b[k])) for k in ("bh_mass", "stars_nuc", "stars_gal", "gas_nuc", "gas_gal", "mdot_in"))
    same = all(np.array_equal(a[k], b[k]) for k in ("bh_mass", "stars_nuc", "stars_gal", "gas_nuc", "gas_gal", "mdot_in"))
    log(f"   seed {seed:.0e}: arrays identical = {same}, largest absolute difference = {worst:.1e}")

# ---------------------------------------------------------------------------------------------------------------
# 1. Baryon ledger
# ---------------------------------------------------------------------------------------------------------------
SEED_LEDGER = 1e5
o = run(801, SEED_LEDGER)
t, z = o["cosmic_time"], o["redshift"]
dt = np.diff(t)
cum_in = np.concatenate([[0.0], np.cumsum(o["mdot_in"][0, 1:] * dt)])
cum_out = np.concatenate([[0.0], np.cumsum(o["mdot_out"][0, 1:] * dt)])
parts = [("unavailable (fails galaxy cut)", o["gas_unavailable"][0], "#BBBBBB"),
         ("galaxy gas", o["gas_gal"][0], "#66CCEE"),
         ("nuclear gas", o["gas_nuc"][0], "#4477AA"),
         ("galaxy stars", o["stars_gal"][0], "#CCBB44"),
         ("nuclear stars", o["stars_nuc"][0], "#228833"),
         ("black hole growth", o["bh_mass"][0] - SEED_LEDGER, "#AA3377"),
         ("ejected by winds", cum_out, "#EE6677")]
total = sum(p[1] for p in parts)
resid = (total - cum_in)[1:] / cum_in[1:]
log("")
log(f"1. Baryon ledger (seed {SEED_LEDGER:.0e}, 801 nodes): largest |sum of reservoirs - cumulative inflow| / inflow = "
    f"{np.max(np.abs(resid)):.1e}; model's own baryon_residual = {o['baryon_residual'][0]:.1e}; "
    f"cumulative inflow / (f_b x halo mass gained) = {o['budget_ratio'][0]:.3f}")

fig, ax = plt.subplots(2, 1, figsize=(ps.COL, 4.3), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.2], hspace=0.08))
ax[0].stackplot(z, [p[1] for p in parts], labels=[p[0] for p in parts], colors=[p[2] for p in parts], linewidth=0.3,
                edgecolor="white")
ax[0].plot(z, cum_in, color="k", lw=1.0, ls="--", label="cumulative inflow")
ax[0].set_yscale("log"); ax[0].set_ylim(1e5, 3e9)
ax[0].set_ylabel(r"baryon mass [M$_\odot$]")
ax[0].legend(loc="upper left", fontsize=5.5, ncol=1, frameon=False)
ax[1].plot(z[1:], resid, color="k")
ax[1].axhline(0, color="0.6", lw=0.5)
ax[1].set_ylim(-4e-15, 4e-15)
ax[1].set_ylabel("(sum $-$ inflow)\n/ inflow")
ax[1].set_xlabel("redshift"); ax[1].set_xlim(25, 5)
ax[0].set_title("halo 0, $10^{10}\\,{\\rm M_\\odot}$ bin", fontsize=7)
save(fig, "fig_val_ledger")

# ---------------------------------------------------------------------------------------------------------------
# 2. The Eddington step is exact
# ---------------------------------------------------------------------------------------------------------------
kappa = float(o["kappa_edd"])                                  # per Gyr
t_e = 1.0 / kappa
log("")
log(f"2. Eddington step: kappa = {kappa:.4f} per Gyr, e-fold time 1/kappa = {1e3 * t_e:.2f} Myr at epsilon = {PAPER_PARAMS.epsilon}")
M0, M_x = 1e3, 1e6                                              # start mass and mass at which supply starts to bind
A = kappa * M_x                                                 # supply, Msun/Gyr
t_star = np.log(M_x / M0) / kappa
T = t_star + 4.0 * t_e


def exact(tt):
    tt = np.asarray(tt, dtype=float)
    return np.where(tt < t_star, M0 * np.exp(kappa * tt), A / kappa + A * (tt - t_star))


def stepped(n, euler=False):
    tt = np.linspace(0.0, T, n + 1)
    M = np.empty(n + 1); M[0] = M0
    h = T / n
    for i in range(n):
        if euler:
            M[i + 1] = M[i] + min(A, kappa * M[i]) * h
        else:
            M[i + 1] = float(strict_eddington_step(np.array([M[i]]), np.array([A]), kappa, h)[0])
    return tt, M


tt_f = np.linspace(0, T, 2000)
fig, ax = plt.subplots(1, 2, figsize=(ps.FULL, 2.6), gridspec_kw=dict(wspace=0.32))
ax[0].plot(tt_f * 1e3, exact(tt_f), color="k", lw=1.0, label="closed form")
tt, Ms = stepped(8)
ax[0].plot(tt * 1e3, Ms, "o", color=ps.RED, ms=4, label="model step, 8 steps")
tt, Me = stepped(8, euler=True)
ax[0].plot(tt * 1e3, Me, "s", color=ps.BLUE, ms=3, mfc="none", label="forward Euler, 8 steps")
ax[0].set_yscale("log"); ax[0].set_xlabel("time [Myr]"); ax[0].set_ylabel(r"$M_{\rm BH}$ [M$_\odot$]")
ax[0].legend(frameon=False, loc="upper left")
ax[0].text(0.97, 0.05, r"exponential, then linear at $\dot M = \eta_{\rm acc} G_{\rm nuc}/t_{\rm ff}$", transform=ax[0].transAxes,
           ha="right", fontsize=6.5)
ns = np.unique(np.logspace(0.3, 3.0, 14).astype(int))
err_model = [np.max(np.abs(stepped(n)[1] / exact(stepped(n)[0]) - 1.0)) for n in ns]
err_euler = [np.max(np.abs(stepped(n, True)[1] / exact(stepped(n, True)[0]) - 1.0)) for n in ns]
ax[1].loglog(ns, np.maximum(err_model, 1e-17), "o-", color=ps.RED, ms=3, label="model step")
ax[1].loglog(ns, err_euler, "s-", color=ps.BLUE, ms=3, mfc="none", label="forward Euler")
ax[1].set_xlabel("number of steps across the run"); ax[1].set_ylabel("largest relative error in $M_{\\rm BH}$")
ax[1].set_ylim(1e-17, 10); ax[1].legend(frameon=False, loc="center right")
save(fig, "fig_val_eddington")
log(f"   largest relative error of the model step over 1 to 1000 steps = {np.max(err_model):.1e}; forward Euler at 8 steps = "
    f"{err_euler[0]:.1e}, at {ns[-1]} steps = {err_euler[-1]:.1e}")

# ---------------------------------------------------------------------------------------------------------------
# 3. Partition of nuclear gas between black hole and stars
# ---------------------------------------------------------------------------------------------------------------
log("")
log(f"3. Partition: eta_acc / eps_sf = {ETA_OVER_EPS:.4f}")
seeds3 = [1e3, 1e5, 1e7]
cols3 = ps.seq(len(seeds3), 0.05, 0.75)
fig, ax = plt.subplots(1, 2, figsize=(ps.FULL, 2.7), gridspec_kw=dict(wspace=0.28))
for s, c in zip(seeds3, cols3):
    oo = run(801, s)
    dbh = np.diff(oo["bh_mass"][0]); dsn = np.diff(oo["stars_nuc"][0]); zz = oo["redshift"][1:]
    ok = dsn > 0
    ratio = dbh[ok] / dsn[ok]
    ax[0].plot(zz[ok], ratio, ".", ms=1.5, color=c, label=sl(s), rasterized=True)
    sup = ratio > 0.999 * ETA_OVER_EPS
    cum = (oo["bh_mass"][0] - s) / np.maximum(oo["stars_nuc"][0], 1e-30)
    ax[1].plot(oo["redshift"][1:], cum[1:], color=c, label=sl(s))
    log(f"   seed {s:.0e}: per-step ratio within 0.1% of eta/eps in {100 * sup.mean():.0f}% of steps with nuclear star formation; "
        f"final (M_BH - seed)/M_star,nuc = {cum[-1]:.3f}; Eddington-limited steps (ratio below eta/eps) = {100 * (~sup).mean():.0f}%")
for a in ax:
    a.axhline(ETA_OVER_EPS, color="k", lw=0.8, ls="--")
    a.set_xlim(25, 5); a.set_yscale("log"); a.set_xlabel("redshift")
ax[0].set_ylim(5e-3, 1.0); ax[1].set_ylim(5e-3, 1.0)
ax[0].set_ylabel(r"$\Delta M_{\rm BH} / \Delta M_{\star,{\rm nuc}}$ per step")
ax[1].set_ylabel(r"$(M_{\rm BH} - M_{\rm seed}) / M_{\star,{\rm nuc}}$ cumulative")
ax[0].text(24.5, ETA_OVER_EPS * 1.25, r"$\eta_{\rm acc}/\epsilon_{\rm sf}$", fontsize=7)
ax[0].legend(title=r"$M_{\rm seed}$ [M$_\odot$]", frameon=False, loc="lower right", markerscale=4)
save(fig, "fig_val_partition")

# ---------------------------------------------------------------------------------------------------------------
# 4. Step convergence
# ---------------------------------------------------------------------------------------------------------------
log("")
log("4. Step convergence (halo 0; nodes : n_sub -> nuclear stellar fraction, G_BH = M_BH(z=5)/M_seed, fraction of steps where feedback demand exceeds the gas)")
nodes = [201, 401, 801, 1601]
fig, ax = plt.subplots(1, 3, figsize=(ps.FULL, 2.4), gridspec_kw=dict(wspace=0.4))
for n_sub, col, mk in ((1, ps.BLUE, "o"), (8, ps.RED, "s")):
    fn, gb, gl = [], [], []
    for n in nodes:
        oo = run(n, 1e3, n_sub=n_sub)
        st_n, st_g = oo["stars_nuc"][0, -1], oo["stars_gal"][0, -1]
        fn.append(st_n / (st_n + st_g)); gb.append(oo["bh_mass"][0, -1] / 1e3); gl.append(oo["wind_cap"][0, 1:].mean())
        log(f"   {n:5d} : {n_sub:2d} -> {fn[-1]:.4f}, {gb[-1]:9.2f}, {gl[-1]:.3f}")
    lab = "explicit step" if n_sub == 1 else f"{n_sub} sub-steps"
    for a, y in zip(ax, (fn, gb, gl)):
        a.plot(nodes, y, mk + "-", color=col, ms=3.5, label=lab, mfc=col if n_sub == 8 else "none")
for a in ax:
    a.set_xscale("log"); a.set_xticks(nodes); a.set_xticklabels([str(n) for n in nodes]); a.minorticks_off()
    a.set_xlabel("time nodes, $z = 25$ to $5$")
ax[0].set_ylabel("nuclear fraction of stellar mass"); ax[1].set_ylabel(r"$M_{\rm BH}(z=5)/M_{\rm seed}$, $M_{\rm seed}=10^3$")
ax[2].set_ylabel("fraction of steps wind-limited")
ax[0].legend(frameon=False)
save(fig, "fig_val_convergence")

# ---------------------------------------------------------------------------------------------------------------
# 5. State of the model along the halo, light and heavy seed
# ---------------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(ps.FULL, 4.8), gridspec_kw=dict(wspace=0.3, hspace=0.32), sharex=True)
ax = ax.ravel()
oo = {s: run(801, s) for s in (1e3, 1e6)}
base = oo[1e3]
z = base["redshift"]
ax[0].plot(z, base["halo_mass"][0], color="k", label="halo")
ax[0].plot(z, base["stars_mass"][0], color=ps.GREEN, label="stars (galaxy + nucleus)")
ax[0].plot(z, base["gas_mass"][0], color=ps.BLUE, label="gas (galaxy + nucleus)")
ax[0].set_ylabel(r"mass [M$_\odot$]"); ax[0].legend(frameon=False, loc="lower right")
ax[1].plot(z, base["gas_gal"][0], color=ps.CYAN, label="galaxy gas")
ax[1].plot(z, base["gas_nuc"][0], color=ps.BLUE, label="nuclear gas")
ax[1].plot(z, base["gas_unavailable"][0], color=ps.GREY, label="fails galaxy cut")
ax[1].set_ylabel(r"gas mass [M$_\odot$]"); ax[1].legend(frameon=False, loc="lower right")
ax[2].plot(z, base["sfr_gal"][0] / 1e9, color=ps.CYAN, label="SFR galaxy")
ax[2].plot(z, base["sfr_nuc"][0] / 1e9, color=ps.GREEN, label="SFR nucleus")
for s, ls in ((1e3, "-"), (1e6, ":")):
    ax[2].plot(z[1:], np.diff(oo[s]["bh_mass"][0]) / np.diff(oo[s]["cosmic_time"]) / 1e9, color=ps.PURPLE, ls=ls,
               label=f"BH growth, seed {sl(s)}")
ax[2].set_ylabel(r"rate [M$_\odot$ yr$^{-1}$]"); ax[2].legend(frameon=False, loc="lower right", fontsize=6)
for s, ls in ((1e3, "-"), (1e6, ":")):
    ax[3].plot(z, oo[s]["bh_mass"][0], color=ps.PURPLE, ls=ls, label=f"BH, seed {sl(s)}")
ax[3].plot(z, base["stars_nuc"][0], color=ps.GREEN, label="nuclear stars")
ax[3].set_ylabel(r"mass [M$_\odot$]"); ax[3].legend(frameon=False, loc="lower right")
for a in ax:
    a.set_yscale("log"); a.set_xlim(25, 5)
ax[2].set_xlabel("redshift"); ax[3].set_xlabel("redshift")
ax[2].set_ylim(1e-8, None)
save(fig, "fig_val_trajectory")

(OUT / "model_validation_summary.txt").write_text("\n".join(LINES) + "\n")
print("done")
