"""
Run the models behind every figure of Menon & Power 2024 and store what the plot scripts need.

    python -m papers.menon2024.run                    closest to the published figures (specs/figures.json)
    python -m papers.menon2024.run --model present    the same experiments with the model as it should be (see REPRODUCE.md)

"as_published" does not reproduce them quantitatively (REPRODUCE.md). It differs from "present" in two units: the accretion rate is |dm_h/dz| (trees.py) and H(z) in the UV term is in km/s/Mpc.
Writes a run record (paper_drivers.manifest) with results.npz under <output root>/menon2024/<model>/.
"""
import argparse
import dataclasses
from pathlib import Path

import numpy as np

from ashvini import config, utils
from ashvini.components.inflow import CosmicInflow
from ashvini.constants import Mpc_cm
from ashvini.integrators.grid import GridIntegrator
from ashvini.paths import foraois_root, output_dir
from ashvini.processes import reionization
from paper_drivers.manifest import Run
from paper_drivers.runspec import RunSpec

from .trees import histories

SPEC = Path(__file__).parent / "specs" / "figures.json"


class PublishedUVInflow:
    """
    Cosmological inflow with H(z) in the rate-dependent UV term given in km/s/Mpc, as in the code of 2024. The term needs a rate in
    1/Gyr, so this makes it 978 times too large (docs/UV_SUPPRESSION_AUDIT.md). It is here only to redraw the published figures.
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def rate(self, redshift, halo_mass, halo_mass_rate):
        r = self.cfg.reion
        hubble = lambda z: utils.hubble_rate_per_s(z) * Mpc_cm / 1.0e5          # km/s/Mpc
        suppression = reionization.uv_suppression_rate_dependent(redshift, halo_mass, halo_mass_rate, hubble,
                                                                 r.z_reion, r.gamma, r.omega)
        return utils.Omega_b / utils.Omega_m * halo_mass_rate * suppression


MODELS = {"as_published": "per_redshift", "present": "per_time"}      # model -> what its accretion rate is per (trees.histories)


def simulate(mass, mass_rate, redshift, cfg, model="as_published"):
    """Gas and stellar mass (n_halos, n_steps) for one scenario. mass_rate must be the one MODELS[model] names."""
    if model not in MODELS:
        raise ValueError(f"model {model!r}: use one of {sorted(MODELS)}")
    integrator = GridIntegrator(cfg)
    if model == "as_published" and cfg.reion.UVB_enabled:
        integrator.inflow = PublishedUVInflow(cfg)
    else:
        integrator.inflow = CosmicInflow(cfg)
    state, _ = integrator.run(mass, mass_rate, redshift)
    return state.gas_mass, state.stars_mass


def percentiles(x):
    """(3, n_steps): 10th, 50th and 90th percentile over haloes, ignoring NaN."""
    return np.nanpercentile(x, [10, 50, 90], axis=0)


def run_all(spec, model):
    inputs, out = spec.inputs, {}
    trees, n_steps = inputs["trees"], inputs["n_steps"]
    all_masses = sorted({m for s in inputs["scenarios"].values() for m in s["masses_msun"]} | {inputs["assembly_mass_msun"]})
    halo = {m: histories(m, trees, n_steps, rate_is=MODELS[model]) for m in all_masses}

    mass, rate, z = halo[inputs["assembly_mass_msun"]]
    out["redshift"], out["time_gyr"] = z, utils.time_at_z(z)
    with np.errstate(invalid="ignore"):
        out["assembly_mass"], out["assembly_rate"] = np.where(mass > 0, mass, np.nan), np.where(mass > 0, rate, np.nan)

    example = inputs["example"]
    out["example_halo_mass"] = halo[example["mass_msun"]][0][example["index"]]
    for name, scenario in inputs["scenarios"].items():
        cfg = config.override(**{**inputs["base_overrides"], **scenario["overrides"]})
        for m in scenario["masses_msun"]:
            gas, stars = simulate(*halo[m], cfg, model=model)
            key = f"{name}/{m:.0e}"
            out[f"{key}/gas"], out[f"{key}/stars"] = percentiles(gas), percentiles(stars)
            total = gas + stars
            with np.errstate(invalid="ignore", divide="ignore"):
                fraction = np.where(total > 0, stars / total, np.nan)
            idx = [int(np.argmin(np.abs(z - zs))) for zs in inputs["snapshot_redshifts"]]
            out[f"{key}/fraction"] = np.nanpercentile(fraction[:, idx], [10, 50, 90], axis=0)
            if m == example["mass_msun"]:
                out[f"{key}/example_gas"], out[f"{key}/example_stars"] = gas[example["index"]], stars[example["index"]]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), default="as_published")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--allow-dirty", action="store_true", help="run from uncommitted code; the record is graded exploratory")
    args = ap.parse_args(argv)

    spec = RunSpec.from_json(SPEC)
    spec = dataclasses.replace(spec, model_kwargs={"model": args.model})
    outdir = Path(args.outdir) if args.outdir else output_dir("menon2024", args.model)
    with Run(spec, outdir, allow_dirty=args.allow_dirty, foraois_root=foraois_root()) as run:
        np.savez_compressed(run.path("results.npz"), **run_all(spec, args.model))
        run.add_output("results.npz")
    print(run.dir)


if __name__ == "__main__":
    main()
