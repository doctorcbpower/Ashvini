"""
The experiments behind the figures of Menon & Power 2024, one run for all of them.

    python -m papers.menon2024.run                    as the figures were published (papers/published.py)
    python -m papers.menon2024.run --model present    the same experiments with the model as it should be

Writes a run record (paper_drivers.manifest) with results.npz under <output root>/menon2024/<model>/.
"""
import argparse
import dataclasses
from pathlib import Path

import numpy as np

from ashvini import config
from ashvini.paths import output_dir
from paper_drivers.manifest import Run
from paper_drivers.runspec import RunSpec

from ..published import MODELS, Trees, integrator, output_times
from . import published

SPEC = Path(__file__).parent / "specs" / "figures.json"


def simulate(mass, mass_rate, redshift, cfg, model="as_published"):
    """Gas and stellar mass (n_halos, n_steps) for one scenario; mass_rate as published.Trees gives it for ``model``."""
    if model == "as_published":
        return published.simulate(mass, mass_rate, redshift, cfg)
    state, _ = integrator(cfg, model).run(mass, mass_rate, redshift)
    return state.gas_mass, state.stars_mass


def percentiles(x):
    """(3, n_steps): 10th, 50th and 90th percentile over haloes, ignoring NaN."""
    return np.nanpercentile(x, [10, 50, 90], axis=0)


def run_all(spec, model):
    inputs, out, trees = spec.inputs, {}, Trees()
    z = trees.redshift
    time = published.cosmic_time(z) if model == "as_published" else trees.time
    keep = output_times(time)
    out["redshift"], out["time_gyr"] = z[keep], time[keep]
    mass, rate = trees(inputs["assembly_mass_msun"], model)
    out["assembly_mass"], out["assembly_rate"] = mass[:, keep], rate[:, keep]

    all_masses = sorted({m for s in inputs["scenarios"].values() for m in s["masses_msun"]})
    halo = {m: trees(m, model) for m in all_masses}
    example = inputs["example"]
    out["example_halo_mass"] = halo[example["mass_msun"]][0][example["index"], keep]
    for name, scenario in inputs["scenarios"].items():
        cfg = config.override(**{**inputs["base_overrides"], **scenario["overrides"]})
        for m in scenario["masses_msun"]:
            gas, stars = simulate(*halo[m], z, cfg, model=model)
            key = f"{name}/{m:.0e}"
            out[f"{key}/gas"], out[f"{key}/stars"] = percentiles(gas[:, keep]), percentiles(stars[:, keep])
            total = gas + stars
            with np.errstate(invalid="ignore", divide="ignore"):
                fraction = np.where(total > 0, stars / total, np.nan)
            idx = [int(np.argmin(np.abs(z - zs))) for zs in inputs["snapshot_redshifts"]]
            out[f"{key}/fraction"] = np.nanpercentile(fraction[:, idx], [10, 50, 90], axis=0)
            if m == example["mass_msun"]:
                out[f"{key}/example_gas"], out[f"{key}/example_stars"] = gas[example["index"], keep], stars[example["index"], keep]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS, default="as_published")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--allow-dirty", action="store_true", help="run from uncommitted code; the record is graded exploratory")
    args = ap.parse_args(argv)

    spec = RunSpec.from_json(SPEC)
    spec = dataclasses.replace(spec, model_kwargs={"model": args.model})
    outdir = Path(args.outdir) if args.outdir else output_dir("menon2024", args.model)
    with Run(spec, outdir, allow_dirty=args.allow_dirty) as run:
        np.savez_compressed(run.path("results.npz"), **run_all(spec, args.model))
        run.add_output("results.npz")
    print(run.dir)


if __name__ == "__main__":
    main()
