"""
Feedback trials on the trees of papers.kravtsov2022 (800 haloes to 10^11.7 Msun, plus 400 from 10^11.5 to 10^13), compared with
Moster et al. (2018) from z = 0.1 to 4.

    python -m studies.feedback.trials <study> [...]        # scaling, surface_density, cutoff, switching, prevention, mach, cooling

Run `python -m papers.kravtsov2022.run` first (it makes the smaller set of trees). Each study writes OUT/<study>.npz and prints a table.
"""
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from ashvini import config, utils
from ashvini.components.disc_winds import SurfaceDensityWind, SwitchingWind
from ashvini.components.inflow import CosmicInflow
from ashvini.components.preventive import PreventiveInflow, cooled_retention
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes import halo
from ashvini.processes.feedback import E_SN_PER_STELLAR_MASS, mach_coupling
from ashvini.trees.foraois_adapter import build_forest_masses
from papers.kravtsov2022 import run as R

from .common import FORAOIS_CONFIG, OUT, Z_SUN, median_in_bin, moster

REDSHIFTS = (0.1, 0.5, 1, 2, 4)
BINS = (10.25, 10.75, 11.25, 11.75, 12.25)          # log10 M_h
N_STEPS = 1500


@dataclass(frozen=True)
class Case:
    """
    One model: overrides on top of the Kravtsov & Manwadkar fiducial set-up, an optional disc wind and an optional preventive wind.

    disc_wind    None, ("surface_density", {...}) or ("switching", {...}): keyword arguments of components.disc_winds
    prevention   None or a dict: eps (number) | mach=(eps at 100 km/s, slope) | cooling="wind"/"mix"; wind_speed_kms for momentum
    cutoff       keep the inflow cut-off above 4e11 Msun
    """
    name: str
    overrides: dict = field(default_factory=dict)
    disc_wind: tuple = None
    prevention: dict = None
    cutoff: bool = True


def prevention_process(spec):
    if "mach" in spec:
        eps_100, slope = spec["mach"]
        return PreventiveInflow(lambda v_c: mach_coupling(v_c, eps_100=eps_100, slope=slope, eps_max=0.7))
    if "cooling" in spec:
        return PreventiveInflow(0.7, retained=cooled_retention(spec["cooling"], spec.get("wind_speed_kms", 300.0)))
    return PreventiveInflow(spec["eps"], wind_speed_kms=spec.get("wind_speed_kms"))


def integrator_for(case, cfg, loading):
    """loading: a dict that receives each step's mass loading."""
    it = GridIntegrator(cfg)
    it.inflow = CosmicInflow(cfg)

    def edit(chain):
        if case.disc_wind is not None:
            kind, kw = case.disc_wind
            cls = {"surface_density": SurfaceDensityWind, "switching": SwitchingWind}[kind]
            chain.replace("feedback", cls(chain["feedback"], it.star_formation, cfg, **kw))
        if case.prevention is not None:
            chain.insert_after("feedback", prevention_process(case.prevention))
        chain.insert_before("gas_and_stars", Record(loading))

    it.edit_chain = edit
    return it


def trees():
    """[(z, mass, rate, disc size factor)] for the two sets of trees."""
    path = R.OUT / "trees_massive_400.npz"
    if not path.is_file():
        m0 = np.logspace(11.5, 13.0, 400)
        mass, _, z, _ = build_forest_masses(str(FORAOIS_CONFIG), m0, 0.0, 20.0, 0.00025, m_res_fraction=1e-4, seed=5, algorithm="zh",
                                            backend="numba", pk_kmax_override=1e3)
        t = utils.time_at_z(z)
        nodes = np.unique(np.searchsorted(t, np.geomspace(t[0], t[-1], 150)).clip(0, len(t) - 1))
        np.savez(path, mass=mass[:, nodes], z=z[nodes], m0=m0)
    out = []
    for k, name in enumerate(("trees_800", "trees_massive_400")):
        if not (R.OUT / f"{name}.npz").is_file():
            raise SystemExit("run `python -m papers.kravtsov2022.run` first")
        z, mass, rate = R.model_grid(np.load(R.OUT / f"{name}.npz"), N_STEPS)
        size = 10.0 ** np.random.default_rng(2 + k).normal(0.0, R.SCATTER_DEX, len(mass))
        out.append((z, mass, rate, size))
    return out


def run_case(case):
    """Halo, stellar, gas and stellar metal masses at REDSHIFTS, and the share of supernova energy the ejecting wind uses."""
    warnings.filterwarnings("ignore")
    over = {**R.FIDUCIAL, **case.overrides}
    if not case.cutoff:
        over["accretion.hot_mass_Msun"] = None
    cols = {k: [] for k in ("mh", "ms", "mg", "mz", "sn_energy")}
    for z, mass, rate, size in trees():
        cfg = config.override(**over)
        loading = {}
        it = integrator_for(case, cfg, loading)
        it.star_formation.size_factor = size
        state, _ = it.run(mass, rate, z)
        idx = [int(np.argmin(abs(z - zz))) for zz in REDSHIFTS]
        energy = np.zeros((len(mass), len(idx)))
        for c, j in enumerate(idx):
            v_esc = halo.v_esc_cms(np.maximum(mass[:, j - 1], 1.0), z[j])
            energy[:, c] = 0.5 * loading[j] * v_esc ** 2 / E_SN_PER_STELLAR_MASS
        for key, value in (("mh", mass[:, idx]), ("ms", state.stars_mass[:, idx]), ("mg", state.gas_mass[:, idx]),
                           ("mz", state.stars_metals[:, idx]), ("sn_energy", energy)):
            cols[key].append(value)
    return case.name, {k: np.vstack(v) for k, v in cols.items()}


class Record:
    """Keeps each step's mass loading."""
    name = "record_loading"

    def __init__(self, store):
        self.store = store

    def __call__(self, f):
        self.store[f.j] = np.broadcast_to(f.ML, f.halo_mass.shape).copy()


def summary(d):
    """(rms of log M*/Moster, slope at z = 0.1 over 10^10.5-10^11.5, {z: ratios in BINS}). rms: 10^10.75-11.75, z = 0.1 to 4."""
    logs, table = [], {}
    for j, z in enumerate(REDSHIFTS):
        table[z] = [median_in_bin(d["mh"][:, j], d["ms"][:, j], x) / moster(10 ** x, z) for x in BINS]
        if z != 0.5:
            logs += [np.log10(max(r, 1e-4)) for x, r in zip(BINS, table[z]) if 10.5 < x < 12 and np.isfinite(r)]
    mh, ms = d["mh"][:, 0], d["ms"][:, 0]
    k = (mh >= 10 ** 10.5) & (mh < 10 ** 11.5) & (ms > 0)
    return float(np.sqrt(np.mean(np.square(logs)))), float(np.polyfit(np.log10(mh[k]), np.log10(ms[k]), 1)[0]), table


def report(name, d):
    rms, slope, table = summary(d)
    ms = d["ms"][:, 0]
    q = np.abs(np.log10(np.maximum(ms, 1.0)) - 8) < 0.3
    z_star = np.median(d["mz"][q, 0] / ms[q]) / Z_SUN if q.sum() > 5 else np.nan
    gas = np.median(d["mg"][q, 0] / ms[q]) if q.sum() > 5 else np.nan
    energy = median_in_bin(d["mh"][:, 0], d["sn_energy"][:, 0], 10.25)
    print(f"{name:34s} rms {rms:.2f} slope {slope:.2f} | " + "  ".join(f"z{z:g} " + " ".join(f"{v:.2f}" for v in row) for z, row in table.items())
          + f" | at M*=1e8: Z* {z_star:.3f} Zsun, Mgas/M* {gas:.1f} | SN energy used at 1e10.25: {energy:.2f}", flush=True)


# --- the studies -------------------------------------------------------------------------------------------------------------

def _wind(eta_p, norm, eta_c):
    return {"sn.eta_p": eta_p, "sn.eta_norm": norm, "sn.eta_c": eta_c}


EJECT = {"energy": {"sn.wind_model": "energy", "sn.eps_fb": 0.3}, "momentum": {"sn.wind_model": "momentum", "sn.eps_fb": 0.3},
         "fiducial": {}}


def studies():
    out = {}
    grid = [(p, n, 4.5) for p in (0.35, 0.5, 0.6, 0.7) for n in (3.6, 7.2, 14.4)] + [(p, n, 0.0) for p in (0.6, 0.7) for n in (1.8, 3.6, 7.2)]
    grid += [(p, n, 0.0) for p in (0.6, 0.7, 0.8) for n in (0.2, 0.45, 0.9, 1.3)] + [(p, n, 4.5) for p in (0.6, 0.7) for n in (0.9, 1.8)]
    out["scaling"] = [Case(f"eta_p {p} norm {n} eta_c {c}", _wind(p, n, c)) for p, n, c in grid]

    def sigma(a, slope, metal, eps):
        return Case(f"sigma A {a} a {slope} b {metal} eps {eps}", disc_wind=("surface_density", dict(
            norm=a, sigma_slope=slope, metal_slope=metal, max_energy_fraction=eps)))
    weak = [(a, s, 0.0, 0.3) for a in (3, 10, 30, 100) for s in (0.8, 1.5, 2.5)] + [(10, 1.5, 0.4, 0.3), (30, 1.5, 0.4, 0.3), (10, 1.5, 0.0, 1.0)]
    strong = [(a, s, 0.0, 0.3) for a in (100, 300, 1000, 3000) for s in (0.3, 0.6, 0.9, 1.2)]
    strong += [(a, s, 0.0, 1.0) for a in (300, 1000, 3000) for s in (0.6, 0.9)] + [(300, 0.6, 0.4, 0.3), (1000, 0.9, 0.4, 0.3)]
    out["surface_density"] = [Case("fiducial")] + [sigma(*g) for g in weak + strong]

    cap, mid = sigma(3000, 0.6, 0.0, 0.3), sigma(100, 0.9, 0.0, 0.3)
    out["cutoff"] = [Case("energy-limited", disc_wind=cap.disc_wind), Case("surface density", disc_wind=mid.disc_wind),
                     Case("energy-limited, no cut-off", disc_wind=cap.disc_wind, cutoff=False),
                     Case("weak wind, no cut-off", disc_wind=sigma(3, 0.8, 0.0, 0.3).disc_wind, cutoff=False),
                     Case("fiducial, no cut-off", cutoff=False)]

    def switch(mode, half, boost, eps):
        return Case(f"{mode} half {half} boost {boost} eps {eps}", cutoff=False,
                    disc_wind=("switching", dict(mode=mode, half=half, momentum_boost=boost, coupling=eps)))
    out["switching"] = ([switch(m, 0.0, b, 0.3) for m in ("momentum", "energy") for b in (1, 4)]
                        + [switch("unbind", x, b, e) for x in (0.1, 1, 10) for b in (1, 4) for e in (0.3, 1.0)]
                        + [switch("density", x, b, e) for x in (10, 100) for b in (1, 4) for e in (0.3, 1.0)])

    def prevent(base, label, **spec):
        return Case(f"{base} + {label}", EJECT[base], prevention=spec, cutoff=False)
    out["prevention"] = ([Case(f"{b}, none", EJECT[b], cutoff=False) for b in EJECT]
                         + [prevent(b, f"energy {e}", eps=e) for b in ("energy", "momentum") for e in (0.03, 0.1, 0.3, 0.7, 3.0)]
                         + [prevent(b, f"momentum {e} at {v}", eps=e, wind_speed_kms=v)
                            for b in ("energy", "momentum") for v in (200, 500) for e in (0.1, 0.3, 0.7)]
                         + [prevent("fiducial", f"energy {e}", eps=e) for e in (0.1, 0.3, 0.7)])
    out["mach"] = [prevent(b, f"mach {e} slope {n}", mach=(e, n)) for b in EJECT for e in (0.03, 0.1, 0.3) for n in (2, 4)]
    out["cooling"] = ([prevent(b, f"cooling wind {v}", cooling="wind", wind_speed_kms=v) for b in ("energy", "fiducial") for v in (300, 1000)]
                      + [prevent(b, "cooling mix", cooling="mix") for b in ("energy", "fiducial")])
    return out


def main(argv=None):
    every = studies()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("study", nargs="+", choices=[*every, "all"])
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    trees()                                                    # build the massive set once, before the workers
    for study in every if "all" in args.study else args.study:
        print(f"== {study}", flush=True)
        saved = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for name, d in pool.map(run_case, every[study]):
                report(name, d)
                saved.update({f"{name}|{k}": v for k, v in d.items()})
        np.savez(OUT / f"{study}.npz", **saved)


if __name__ == "__main__":
    main()
