"""
Occupation against peak mass for the satellites of a DORCHA host, each with its own history and infall time, beside the Milky
Way satellite constraint of Nadler et al. (2020).

    python -m studies.feedback.dorcha [CPUS]
    python -m studies.feedback.dorcha show [VARIANT]     example histories, after the run above
    python -m studies.feedback.dorcha smf                 their stellar mass function, likewise
    python -m studies.feedback.dorcha hosts ORBIT...      z7 for other hosts' orbit files, and their mass functions
    python -m studies.feedback.dorcha grumpy ORBIT...     GRUMPY's settings on the same histories, after hosts

The model is studies.feedback.baseline's (individual supernovae). Each satellite's bound mass is followed up to its infall on
to the host (orbit file from analysistools.orbits), held at the running maximum, and frozen afterwards, so no more gas is
accreted. There is no stripping of gas or stars and no host radiation. "lw" replaces the fixed H2 gate by the mean
Lyman-Werner background of lw.py. Data: $DORCHA_DIR (default ~/Currentwork/Dorcha). Writes OUT/dorcha/*.npz and scores.csv.

Limits: the histories start at the tree's resolution (about 8e6 Msun), so smaller progenitors are not followed; satellites
with peak mass above 1e10 Msun, and those with no recorded infall, are left out. Counts (n_bright: M_V < 0; n_MVm8:
M_V < -8) are for this host, of mass HOST_M200, with no disruption by a central disc.
"""
import csv
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ashvini import config, utils
from ashvini.integrators.events import EventIntegrator
from papers.kravtsov2022.figures import magnitude

from . import lw
from .baseline import SETTINGS
from .common import OUT
from .satellites import NADLER, occupation

DATA = Path(os.environ.get("DORCHA_DIR", "~/Currentwork/Dorcha")).expanduser()
ROOT = OUT / "dorcha"
HOST_M200 = 2.17e12                     # Msun at z = 0 (Group_M_Crit200 of host 0), about twice the Milky Way
MW_M200 = 1.15e12                       # Msun, for scaling counts to the Milky Way
M_MAX = 1.0e10
# name: (z_reion, gate)
VARIANTS = {"z6": (6.0, "fixed"), "z7": (7.0, "fixed"), "z8": (8.0, "fixed"), "z7_lw": (7.0, "lw")}


def histories(orbits=None, trees=None):
    """(z, hm[n_sat, n_snap], peak, z_infall, survives) from an orbit file and the snapshot redshifts of its tree file
    (defaults: host 0 of DATA; other hosts: dorcha_orbits.py). An orbit file given without a tree file supplies the redshifts
    itself, from the scale factors of its resolved points."""
    import h5py

    if trees or not orbits:
        with h5py.File(trees or DATA / "trees.hdf5") as f:
            z = f["TreeTimes/Redshift"][:]
    else:
        with h5py.File(orbits) as f:
            resolved = ~f["Series/extrapolated"][:]          # orphan sub-steps carry times between snapshots
            n, a = f["Series/snapnum"][:][resolved], f["Series/a"][:][resolved]
        n, first = np.unique(n, return_index=True)
        ln_a = np.interp(np.arange(n[-1] + 1), n, np.log(a[first]))
        # no satellite exists before n[0]; step those early outputs back at the usual spacing
        ln_a[:n[0]] = ln_a[n[0]] - np.median(np.diff(ln_a[n[0]:])) * np.arange(n[0], 0, -1)
        z = np.expm1(-ln_a)
    with h5py.File(orbits or DATA / "orbits_host0_test.h5") as f:
        g, offset = f["Satellites"], f["Series/offset"][:]
        snap, mass = f["Series/snapnum"][:], f["Series/mass"][:]
        t = f["Series/t"][:]
        t_inf, z_inf, last = g["t_infall"][:], g["z_infall"][:], g["last_resolved_snap"][:]
        inside = g["inside_now"][:]
    hm, z_in, survives = [], [], []
    for i in np.flatnonzero(np.isfinite(t_inf)):
        s = slice(offset[i], offset[i + 1])
        before = (t[s] <= t_inf[i]) & np.isfinite(mass[s])
        if not before.any():
            continue
        h = np.zeros(len(z))
        h[snap[s][before]] = mass[s][before]
        h = np.maximum.accumulate(h)          # fills snapshot gaps and holds the peak after infall
        if h[-1] <= M_MAX:
            hm.append(h)
            z_in.append(z_inf[i])
            survives.append(bool(inside[i]) and last[i] == len(z) - 1)
    hm = np.array(hm)
    return z, hm, hm[:, -1], np.array(z_in), np.array(survives)


_DATA = None


def evolve(args):
    global _DATA
    warnings.filterwarnings("ignore")
    variant, i = args
    if _DATA is None:
        _DATA = histories()
    z, hm = _DATA[0], _DATA[1]
    return integrate(z, hm, i, *VARIANTS[variant])


def integrate(z, hm, i, z_reion, gate, overrides=()):
    """One satellite's history with the baseline settings, plus overrides; seeded by i alone, so runs can be compared."""
    cfg = config.override(**{**SETTINGS, "reion.z_reion": z_reion, "events.reionised_below_z": z_reion, **dict(overrides)})
    it = EventIntegrator(cfg, sampler="stochastic", seed=[11, i])
    if gate == "lw":
        it.can_form_stars = lw.gate(z_reion, 0.0)
    state, _ = it.run(hm[i:i + 1], np.zeros((1, len(z))), z)
    return state


def run_one(args):
    return evolve(args).stars_mass[0, -1]


PEAKS = (5e7, 3e8, 1e9, 5e9)            # peak masses shown by "show"
INFALL = (("early infall (z > 1.5)", "C0", lambda z: z > 1.5), ("late infall (z < 0.3)", "C3", lambda z: z < 0.3))


def show(variant="z7"):
    """Histories of an early- and a late-infall satellite at each of PEAKS: in each group (peak within 0.15 dex) the one
    with the median final stellar mass."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z, hm, peak, z_inf, _ = histories()
    mstar = np.load(ROOT / f"{variant}.npz")["mstar"]
    t = utils.time_at_z(z)                                                   # Gyr
    fig, axes = plt.subplots(4, len(PEAKS), figsize=(16, 11), sharex=True, sharey="row")
    for col, target in enumerate(PEAKS):
        for label, colour, chosen in INFALL:
            group = np.flatnonzero((abs(np.log10(peak / target)) < 0.15) & chosen(z_inf))
            if not len(group):
                continue
            i = int(group[np.argsort(mstar[group])[len(group) // 2]])
            state = evolve((variant, i))
            assert np.isclose(state.stars_mass[0, -1], mstar[i])
            formed = state.sfr[0] / (1.0 - SETTINGS["sf.return_fraction"]) / 1.0e9      # Msun / yr
            alive = hm[i] > 0
            series = (hm[i], formed, state.stars_mass[0], state.gas_mass[0])
            for row, y in enumerate(series):
                y = np.where(alive & (y > 0), y, np.nan if row != 1 else 1e-12)
                axes[row, col].plot(t[alive], y[alive], color=colour, label=label, lw=1.3,
                                    drawstyle="steps-pre" if row == 1 else "default")
            for ax in axes[:, col]:
                ax.axvline(utils.time_at_z(z_inf[i]), color=colour, ls=":", lw=1)
        axes[0, col].set_title(rf"peak mass {target:.0e} M$_\odot$")
        for ax in axes[:, col]:
            ax.set_yscale("log")
            ax.axvline(utils.time_at_z(VARIANTS[variant][0]), color="0.6", ls="--", lw=1)
        axes[-1, col].set_xlabel("cosmic time [Gyr]")
    for row, (label, low) in enumerate([("halo mass", 5e6), ("star formation rate [M$_\\odot$/yr]", 3e-7),
                                        ("stellar mass", 1e2), ("gas mass", 1e2)]):
        axes[row, 0].set_ylabel(label if row == 1 else label + " [M$_\\odot$]")
        axes[row, 0].set_ylim(bottom=low)
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / f"histories_{variant}.png", dpi=130)
    print(ROOT / f"histories_{variant}.png")


def observed(within=300.0):
    """Stellar masses (M*/L_V = 2) of the Milky Way's confirmed galaxies within a distance (kpc), from the Local Volume Database
    (github.com/apace7/local_volume_database, data/dwarf_mw.csv), saved as OUT/dorcha/lvdb/dwarf_mw.csv. None if absent."""
    path = ROOT / "lvdb" / "dwarf_mw.csv"
    if not path.is_file():
        return None
    with open(path) as f:
        return np.array([10 ** float(r["mass_stellar"]) for r in csv.DictReader(f)
                         if r["confirmed_galaxy"] == "1" and float(r["distance_gc"]) < within and r["mass_stellar"]])


def smf():
    """Stellar mass function of the satellites still inside the host, and of all with a recorded infall, per variant."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edges = 10 ** np.arange(2.0, 8.01, 0.25)
    centre = np.sqrt(edges[:-1] * edges[1:])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    for k, variant in enumerate(VARIANTS):
        d = np.load(ROOT / f"{variant}.npz")
        m, inside = d["mstar"], d["survives"]
        label = f"z_reion = {VARIANTS[variant][0]:g}" + (", Lyman-Werner" if VARIANTS[variant][1] == "lw" else "")
        for keep, ls in ((inside, "-"), (np.ones(len(m), bool), ":")):
            a.stairs(np.histogram(m[keep], edges)[0] / 0.25, edges, color=f"C{k}", ls=ls,
                     label=label if ls == "-" else None)
            x = np.sort(m[keep & (m > 0)])[::-1]
            b.step(x, np.arange(1, len(x) + 1), color=f"C{k}", ls=ls, where="post")
        print(f"{variant}: inside host {inside.sum()}, without stars {np.sum(inside & (m == 0))}; N(>M*) for M* = "
              + ", ".join(f"1e{e}: {np.sum(m[inside] > 10 ** e)}" for e in range(2, 8))
              + f"; largest {m.max():.1e}; median with stars {np.median(m[inside & (m > 0)]):.1e}")
    mw = observed()
    if mw is not None:
        a.stairs(np.histogram(mw, edges)[0] / 0.25, edges, color="k", lw=1.8, label="Milky Way, observed")
        x = np.sort(mw)[::-1]
        b.step(x, np.arange(1, len(x) + 1), color="k", lw=1.8, where="post", label="Milky Way, observed")
        d = np.load(ROOT / "z7.npz")
        m = np.sort(d["mstar"][d["survives"] & (d["mstar"] > 0)])[::-1]
        b.step(m, np.arange(1, len(m) + 1) * MW_M200 / HOST_M200, color="C1", ls="--", where="post",
               label="z_reion = 7, scaled by host mass")
        b.legend(fontsize=8)
        print(f"observed: {len(mw)}; N(>M*) = " + ", ".join(f"1e{e}: {np.sum(mw > 10 ** e)}" for e in range(2, 8))
              + "; scaled model (z7): " + ", ".join(f"1e{e}: {np.sum(m > 10 ** e) * MW_M200 / HOST_M200:.0f}"
                                                    for e in range(2, 8)))
    for ax, ylabel in ((a, r"d$N$/d$\log_{10}M_*$"), (b, r"$N(>M_*)$")):
        ax.set(xscale="log", yscale="log", xlabel=r"stellar mass [M$_\odot$]", ylabel=ylabel, xlim=(1e2, 1e8))
        ax.set_ylim(bottom=1)
    a.legend(fontsize=8, title="solid: inside host; dotted: all", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "smf.png", dpi=140)
    print(ROOT / "smf.png")


_HOST = {}


def run_host(args):
    """Final stellar mass of satellite i of the host in an orbit file, as run_one for VARIANTS["z7"]."""
    warnings.filterwarnings("ignore")
    path, i = args
    if path not in _HOST:
        _HOST[path] = histories(path)
    z, hm = _HOST[path][:2]
    return integrate(z, hm, i, *VARIANTS["z7"]).stars_mass[0, -1]


def hosts(paths, cpus=8):
    """Mass functions of the satellites inside each host, beside the Milky Way galaxies within 300 kpc and within the
    R200c of a halo of MW_M200. Writes OUT/dorcha/hosts/NAME.npz, scores.csv and smf.png."""
    import h5py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "hosts"
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    with ProcessPoolExecutor(cpus) as pool:
        for path in map(str, paths):
            name = Path(path).stem
            saved = out / f"{name}.npz"
            if not saved.is_file():
                _, hm, peak, z_inf, survives = histories(path)
                mstar = np.array(list(pool.map(run_host, [(path, i) for i in range(len(peak))], chunksize=4)))
                with h5py.File(path) as f:
                    m200 = float(f.attrs["host_M200_msun"])
                np.savez(saved, mstar=mstar, peak=peak, z_infall=z_inf, survives=survives, host_M200=m200)
            runs.append((name, np.load(saved)))
            print(f"done {name}", flush=True)

    levels = [10.0 ** e for e in range(2, 8)]
    rows = []
    for name, d in runs:
        m = d["mstar"][d["survives"]]
        rows.append({"sample": name, "host_M200": float(d["host_M200"]), "inside": len(m), "no_stars": int(np.sum(m == 0)),
                     **{f"N_gt_1e{e}": int(np.sum(m > x)) for e, x in zip(range(2, 8), levels)}})
    r200 = (3.0 * MW_M200 / (800.0 * np.pi * 127.6)) ** (1.0 / 3.0)      # kpc; critical density for h = 0.678
    for limit in (300.0, r200):
        mw = observed(limit)
        if mw is not None:
            rows.append({"sample": f"Milky Way < {limit:.0f} kpc", "host_M200": MW_M200, "inside": len(mw), "no_stars": 0,
                         **{f"N_gt_1e{e}": int(np.sum(mw > x)) for e, x in zip(range(2, 8), levels)}})
    for row in rows:
        print(row)
    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    for k, (name, d) in enumerate(runs):
        x = np.sort(d["mstar"][d["survives"] & (d["mstar"] > 0)])[::-1]
        ax.step(x, np.arange(1, len(x) + 1), where="post", color=f"C{k}", lw=1,
                label=rf"{name.split('_host')[0]} ({float(d['host_M200']) / 1e12:.2f}$\times10^{{12}}$)")
    for limit, ls in ((300.0, "-"), (r200, "--")):
        mw = observed(limit)
        if mw is not None:
            x = np.sort(mw)[::-1]
            ax.step(x, np.arange(1, len(x) + 1), where="post", color="k", ls=ls, lw=1.8,
                    label=f"Milky Way, < {limit:.0f} kpc")
    ax.set(xscale="log", yscale="log", xlabel=r"stellar mass [M$_\odot$]", ylabel=r"$N(>M_*)$", xlim=(1e2, 1e9))
    ax.set_ylim(bottom=1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "smf.png", dpi=140)
    print(out / "smf.png")


def grumpy_tracks(z, hm, z_reion, chunk=500):
    """Final stellar mass and stellar metal mass with papers.kravtsov2022 (GRUMPY) on the histories hm: its growth rate,
    inflow and grid integrator. As in grumpy_comparison.satellite_histories, nothing is accreted once a halo stops growing."""
    from papers.kravtsov2022 import run as R

    size = 10.0 ** np.random.default_rng(2).normal(0.0, R.SCATTER_DEX, len(hm))
    name = {6.0: "fiducial", 7.0: "zrei7"}[z_reion]
    stars, metals, supplied = [], [], []
    for a in range(0, len(hm), chunk):
        h = hm[a:a + chunk]
        grid, mass, rate = R.model_grid({"mass": h, "z": z}, 1500)
        stop = z[np.argmax(h >= h[:, -1:], axis=1)]                    # the output at which each halo reaches its peak
        done = grid[None, :] <= stop[:, None]
        mass = np.where(done, h[:, -1:], np.minimum(mass, h[:, -1:]))  # the spline can overshoot the peak
        rate = np.where(done, 0.0, rate)
        state, _ = R.run(name, grid, mass, rate, size[a:a + chunk])
        stars.append(state.stars_mass[:, -1])
        metals.append(state.stars_metals[:, -1])
        t = utils.time_at_z(grid)
        supplied.append(np.sum(0.5 * (rate[:, 1:] + rate[:, :-1]) * np.diff(t), axis=1) / h[:, -1])
    return np.concatenate(stars), np.concatenate(metals), np.concatenate(supplied)


def grumpy(paths):
    """N(>M*) of the satellites inside each host with GRUMPY's settings (z_reion 6, its own, and 7), beside the baseline
    (from hosts) and the Milky Way. Writes OUT/dorcha/hosts/NAME_grumpy.npz, grumpy.csv and grumpy.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "hosts"
    levels = [10.0 ** e for e in range(2, 8)]
    runs = {}
    for path in map(str, paths):
        name = Path(path).stem
        saved = out / f"{name}_grumpy.npz"
        base = np.load(out / f"{name}.npz")
        if not saved.is_file():
            z, hm = histories(path)[:2]
            data = {}
            for zr in (6.0, 7.0):
                data[f"mstar_z{zr:g}"], data[f"zstar_z{zr:g}"], data["growth"] = grumpy_tracks(z, hm, zr)
            np.savez(saved, peak=base["peak"], survives=base["survives"], **data)
        g = np.load(saved)
        assert np.allclose(g["peak"], base["peak"])
        runs[name] = {"baseline, z_reion 7": base["mstar"][base["survives"]],
                      "GRUMPY, z_reion 6": g["mstar_z6"][g["survives"]], "GRUMPY, z_reion 7": g["mstar_z7"][g["survives"]]}
        print(f"done {name}; integral of the growth rate / peak mass, 16/50/84 per cent: "
              + str(np.round(np.percentile(g["growth"], [16, 50, 84]), 2)), flush=True)

    rows = []
    for name, models in runs.items():
        for model, m in models.items():
            rows.append({"sample": name, "model": model, "inside": len(m), "no_stars": int(np.sum(~(m > 1.0))),
                         **{f"N_gt_1e{e}": int(np.sum(m > x)) for e, x in zip(range(2, 8), levels)}})
            print(rows[-1])
    with open(out / "grumpy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    for k, model in enumerate(next(iter(runs.values()))):
        for j, models in enumerate(runs.values()):
            x = np.sort(models[model][models[model] > 1.0])[::-1]
            ax.step(x, np.arange(1, len(x) + 1), where="post", color=f"C{k}", lw=0.9, label=model if j == 0 else None)
    mw = observed()
    if mw is not None:
        x = np.sort(mw)[::-1]
        ax.step(x, np.arange(1, len(x) + 1), where="post", color="k", lw=1.8, label="Milky Way, < 300 kpc")
    ax.set(xscale="log", yscale="log", xlabel=r"stellar mass [M$_\odot$]", ylabel=r"$N(>M_*)$", xlim=(1e2, 1e9))
    ax.set_ylim(bottom=1)
    ax.legend(fontsize=8, title=f"{len(runs)} hosts, one line each", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "grumpy.png", dpi=140)
    print(out / "grumpy.png")


def main():
    if sys.argv[1:2] == ["grumpy"]:
        grumpy(sys.argv[2:])
        return
    if sys.argv[1:2] == ["hosts"]:
        hosts(sys.argv[2:])
        return
    if sys.argv[1:] == ["smf"]:
        smf()
        return
    if sys.argv[1:2] == ["show"]:
        show(*sys.argv[2:3])
        return
    cpus = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ROOT.mkdir(parents=True, exist_ok=True)
    z, hm, peak, z_inf, survives = histories()
    print(f"{len(peak)} satellites ({survives.sum()} still inside the host); median peak mass {np.median(peak):.2e}, "
          f"median infall redshift {np.median(z_inf):.2f}", flush=True)
    with ProcessPoolExecutor(cpus) as pool:
        for variant in VARIANTS:
            path = ROOT / f"{variant}.npz"
            if not path.is_file():
                mstar = np.array(list(pool.map(run_one, [(variant, i) for i in range(len(peak))], chunksize=4)))
                np.savez(path, mstar=mstar, peak=peak, z_infall=z_inf, survives=survives)
            print(f"done {variant}", flush=True)

    rows = []
    print(f"\npeak mass at which half the satellites have M_V < 0 (Nadler et al.: below {NADLER:.1e}); fraction at that mass")
    for variant in VARIANTS:
        mstar = np.load(ROOT / f"{variant}.npz")["mstar"]
        bright = (np.nan_to_num(magnitude(mstar), nan=8.0) < 0).astype(float)
        for sample, keep in (("all", np.ones(len(peak), bool)), ("surviving", survives)):
            half, frac = occupation(peak[keep], bright[keep], 0.5)
            half_any, _ = occupation(peak[keep], mstar[keep], 1.0)
            rows.append({"variant": variant, "sample": sample, "n": int(keep.sum()), "log_half_MV0": round(float(half), 3),
                         "frac_at_nadler": round(float(frac), 3), "log_half_1Msun": round(float(half_any), 3),
                         "n_bright": int(bright[keep].sum()),
                         "n_MVm8": int((np.nan_to_num(magnitude(mstar), nan=8.0)[keep] < -8).sum())})
            print(rows[-1])
    with open(ROOT / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
