"""
A sweep on the common baseline (baseline.py): what can the model reach for the DORCHA satellites and for central galaxies at
the same time? It maps the attainable predictions; nothing is fitted.

    python -m studies.feedback.dorcha_sweep export            OUT/dorcha_sweep/inputs.npz, the only input a cluster needs
    python -m studies.feedback.dorcha_sweep design            OUT/dorcha_sweep/design.csv (set 0 is the baseline)
    python -m studies.feedback.dorcha_sweep run BLOCK [CPUS]  sets BLOCK*8 to BLOCK*8+7 (ozstar/dorcha.sbatch)
    python -m studies.feedback.dorcha_sweep collect           scores.csv and scores.png from the finished sets

POINTS Latin hypercube points over PARAMS, each run with both wind models, with and without the mean Lyman-Werner background
(which replaces the H2 mass gate for the satellites). The ranges are a choice: none is fitted or has a formal derivation.

    wind     supernova wind strength: eps_fb for the energy-driven wind, epsilon_p for the mass loading of Menon & Power
    eps_sf   star formation efficiency per free-fall time
    z_reion  reionisation redshift
    m_h2     halo mass for H2 cooling (not used with the Lyman-Werner background)

Scores (satellites inside the host; counts scaled to the Milky Way by host mass; no stripping or disc disruption):
M_* above 1e5 and 1e6 Msun, M_V < 0 count, peak mass of half occupation, offset from the Kirby et al. (2013) relation
(model Z against [Fe/H], so indicative; scales with the yield), and central M_*/Behroozi (2019) and /Moster (2018) at z = 0.1.
Each set keeps every satellite's M_* and stellar metals, so stripping can be applied afterwards without rerunning.
"""
import csv
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import qmc

from ashvini import config
from ashvini.components.gates import GatedStarFormation
from ashvini.constants import Z_SUN
from ashvini.integrators.grid import GridIntegrator
from papers.kravtsov2022.figures import magnitude

from . import dorcha as d
from .baseline import SETTINGS, Z_END
from .common import OUT, moster
from .envelope import behroozi19
from .satellites import NADLER, occupation

ROOT = OUT / "dorcha_sweep"
POINTS, SEED, BLOCK = 128, 2, 8
#           name: (low, high, sample in log, baseline)
PARAMS = {"wind": (0.0, 1.0, False, None),
          "eps_sf": (0.005, 0.05, True, 0.015),
          "z_reion": (6.0, 9.0, False, 7.0),
          "m_h2": (3e5, 3e6, True, 7e5)}
#         wind model: (parameter it sets, low, high, baseline); sampled in log at the point's "wind" coordinate
WINDS = {"energy": ("sn.eps_fb", 0.02, 0.5, 0.1), "ashvini": ("sn.epsilon_p", 1.0, 30.0, 5.0)}
CENTRALS = (11.0, 12.0, 12.5)           # log10 halo mass at Z_END, bins of 0.5 dex
N_CENTRAL = 40                          # histories per bin


def export():
    """Satellite histories, and N_CENTRAL central histories in each of CENTRALS on baseline.py's grid."""
    from papers.kravtsov2022 import run as R

    z, hm, peak, z_inf, survives = d.histories()
    out = dict(z=z, hm=hm, peak=peak, z_inf=z_inf, survives=survives)
    from .trials import trees

    rng = np.random.default_rng(SEED)
    left = {c: N_CENTRAL for c in CENTRALS}
    for k, (zz, mass, rate, _) in enumerate(trees()):
        m = mass[:, np.argmin(abs(zz - Z_END))]
        pick = []
        for c in CENTRALS:
            inside = np.flatnonzero((m >= 10 ** (c - 0.25)) & (m < 10 ** (c + 0.25)))
            chosen = rng.permutation(inside)[:left[c]]
            left[c] -= len(chosen)
            pick.extend(chosen)
        out.update({f"c_z{k}": zz, f"c_mass{k}": mass[pick], f"c_rate{k}": rate[pick]})
    ROOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / "inputs.npz", **out)
    print(f"{len(peak)} satellites; centrals short of {N_CENTRAL}: {left}; saved {ROOT / 'inputs.npz'}")


def design():
    u = qmc.LatinHypercube(d=len(PARAMS), seed=SEED).random(POINTS)
    base = {k: v[3] for k, v in PARAMS.items() if k != "wind"}
    rows = [{"wind_model": "energy", "lw": 0, "wind": WINDS["energy"][3], **base}]
    for point in u:
        x = {k: (10 ** (np.log10(a) + q * np.log10(b / a)) if log else a + q * (b - a))
             for q, (k, (a, b, log, _)) in zip(point, PARAMS.items())}
        for model, (_, low, high, _) in WINDS.items():
            for lw in (0, 1):
                rows.append({**x, "wind_model": model, "lw": lw, "wind": low * (high / low) ** point[0]})
    ROOT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "design.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["set", *rows[0]])
        w.writeheader()
        w.writerows({"set": i, **r} for i, r in enumerate(rows))
    print(f"{len(rows)} sets in {-(-len(rows) // BLOCK)} blocks, written to {ROOT / 'design.csv'}")


def read_design():
    with open(ROOT / "design.csv") as f:
        return {int(r.pop("set")): {k: v if k == "wind_model" else float(v) for k, v in r.items()} for r in csv.DictReader(f)}


def overrides(p):
    return {"sn.wind_model": p["wind_model"], WINDS[p["wind_model"]][0]: p["wind"], "sf.efficiency": p["eps_sf"],
            "events.cooling_mass": p["m_h2"]}


_INPUTS = None


def inputs():
    global _INPUTS
    if _INPUTS is None:
        with np.load(ROOT / "inputs.npz") as f:
            _INPUTS = {k: f[k] for k in f.files}
    return _INPUTS


def satellite(args):
    p, i = args
    warnings.filterwarnings("ignore")
    a = inputs()
    s = d.integrate(a["z"], a["hm"], i, p["z_reion"], "lw" if p["lw"] else "fixed", overrides(p))
    return s.stars_mass[0, -1], s.stars_metals[0, -1]


def centrals(p):
    """(halo mass, stellar mass) at Z_END of the central histories, on the grid."""
    warnings.filterwarnings("ignore")
    a = inputs()
    cfg = config.override(**{**SETTINGS, "reion.z_reion": p["z_reion"], "events.reionised_below_z": p["z_reion"],
                             **overrides(p)})
    out = []
    for k in (0, 1):
        z, mass = a[f"c_z{k}"], a[f"c_mass{k}"]
        if not len(mass):
            continue
        it = GridIntegrator(cfg)
        it.star_formation = GatedStarFormation(it.star_formation, cfg)
        state, _ = it.run(mass, a[f"c_rate{k}"], z)
        j = int(np.argmin(abs(z - Z_END)))
        out.append((mass[:, j], state.stars_mass[:, j]))
    return tuple(np.concatenate([o[n] for o in out]) for n in (0, 1))


def path(i):
    return ROOT / "sets" / f"set{i:04d}.npz"


def run(block, cpus):
    sets = read_design()
    (ROOT / "sets").mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(block * BLOCK, (block + 1) * BLOCK) if i in sets and not path(i).is_file()]
    n = len(inputs()["peak"])
    print(f"block {block}: sets {todo} on {cpus} processes", flush=True)
    with ProcessPoolExecutor(cpus) as pool:
        for i in todo:
            start = time.time()
            high = pool.submit(centrals, sets[i])
            sats = np.array(list(pool.map(satellite, [(sets[i], k) for k in range(n)], chunksize=4)))
            mh, ms = high.result()
            tmp = path(i).with_suffix(".tmp.npz")
            np.savez(tmp, mstar=sats[:, 0], stars_metals=sats[:, 1], c_mh=mh, c_ms=ms)
            tmp.replace(path(i))
            print(f"set {i} done in {(time.time() - start) / 60:.1f} min", flush=True)


def score(r, peak, survives):
    mstar, scale = r["mstar"], d.MW_M200 / d.HOST_M200
    bright = np.nan_to_num(magnitude(mstar), nan=8.0) < 0
    half, frac = occupation(peak, bright.astype(float), 0.5)
    k = survives & (mstar >= 5e3)
    kirby = -1.69 + 0.30 * np.log10(mstar[k] / 1e6)
    out = {"n_1e5": np.sum(mstar[survives] > 1e5) * scale, "n_1e6": np.sum(mstar[survives] > 1e6) * scale,
           "n_MV0": np.sum(bright[survives]) * scale, "log_half": half, "frac_at_nadler": frac,
           "kirby_offset": np.median(np.log10(r["stars_metals"][k] / mstar[k] / Z_SUN) - kirby) if k.sum() >= 10 else np.nan}
    mh, ms = r["c_mh"], r["c_ms"]
    for c in CENTRALS:
        b = (mh >= 10 ** (c - 0.25)) & (mh < 10 ** (c + 0.25))
        for name, relation in (("behroozi", behroozi19), ("moster", moster)):
            out[f"{name}_{c:g}"] = np.median(ms[b] / relation(mh[b], Z_END)) if b.sum() >= 5 else np.nan
    return {k: round(float(v), 4) for k, v in out.items()}


def collect():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a, sets = inputs(), read_design()
    rows = []
    for i, p in sorted(sets.items()):
        if path(i).is_file():
            with np.load(path(i)) as r:
                rows.append({"set": i, **p, **score(r, a["peak"], a["survives"])})
    if not rows:
        sys.exit("no finished sets")
    with open(ROOT / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    mw = d.observed()
    n_obs = int(np.sum(mw > 1e5)) if mw is not None else 14
    tests = {f"N(>1e5) within a factor 2 of {n_obs}": lambda r: n_obs / 2 <= r["n_1e5"] <= 2 * n_obs,
             "half occupation below Nadler's limit": lambda r: r["frac_at_nadler"] >= 0.5,
             "M*/Behroozi within a factor 2 at 1e12": lambda r: 0.5 <= r["behroozi_12"] <= 2.0}
    print(f"{len(rows)} of {len(sets)} sets finished")
    for name, test in tests.items():
        print(f"  {name}: {sum(map(test, rows))}")
    joint = [r["set"] for r in rows if all(test(r) for test in tests.values())]
    print(f"  all three: {len(joint)} {joint[:20]}")

    names = ("n_1e5", "n_1e6", "frac_at_nadler", "behroozi_12", "kirby_offset")
    pars = ("wind", "eps_sf", "z_reion", "m_h2")
    fig, axes = plt.subplots(len(names), len(pars) + 1, figsize=(14, 12), sharey="row", squeeze=False)
    for row, name in enumerate(names):
        for col, par in enumerate((*pars[:1], *pars)):
            ax = axes[row, col]
            model = "ashvini" if col == 1 else "energy"
            shown = [r for r in rows if col > 1 or r["wind_model"] == model]
            for lw, colour in ((0, "C0"), (1, "C3")):
                x = [r for r in shown if r["lw"] == lw]
                ax.plot([r[par] for r in x], [r[name] for r in x], ".", color=colour, ms=3,
                        label="Lyman-Werner" if lw else "H2 mass gate")
            if PARAMS[par][2] or par == "wind":
                ax.set_xscale("log")
            if name.startswith(("n_", "behroozi")):
                ax.set_yscale("log")
            if row == len(names) - 1:
                ax.set_xlabel(WINDS[model][0] if par == "wind" else par)
        axes[row, 0].set_ylabel(name)
    for row, value in ((0, n_obs), (1, int(np.sum(mw > 1e6)) if mw is not None else 8), (2, 0.5), (3, 1.0), (4, 0.0)):
        for ax in axes[row]:
            ax.axhline(value, color="k", lw=0.8, ls="--")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "scores.png", dpi=130)
    print(f"saved scores.csv and scores.png in {ROOT}")


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "export":
        export()
    elif command == "design":
        design()
    elif command == "run":
        run(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 9)
    elif command == "collect":
        collect()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
