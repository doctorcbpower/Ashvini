"""
The experiments behind the figures of Menon, Balu & Power (metals and dust), one run for all of them.

    python -m papers.menon2025.run                    as the figures were published (papers/published.py)
    python -m papers.menon2025.run --model present    the same experiments with the model as it should be

Writes a run record (paper_drivers.manifest) with results.npz under <output root>/menon2025/<model>/.
"""
import argparse
import dataclasses
from pathlib import Path

import numpy as np

from ashvini import config
from ashvini.components.wind_model import AshviniLoading
from ashvini.constants import Z_SUN
from ashvini.paths import output_dir
from ashvini.processes.feedback import metallicity_function
from paper_drivers.manifest import Run
from paper_drivers.runspec import RunSpec

from ..published import MODELS, Trees, integrator, output_times, published_dust

SPEC = Path(__file__).parent / "specs" / "figures.json"
QUANTITIES = ("gas_mass", "stars_mass", "gas_metals", "stars_metals", "dust_mass")


class MetalDependentLoading(AshviniLoading):
    """Equation 8 of the paper: the mass loading times a step from a (metal poor) to b, centred on m Z_sun with width s Z_sun."""

    def __init__(self, cfg, step):
        super().__init__(cfg)
        self.step = step

    def mass_loading(self, redshift, halo_mass, stellar_metallicity, stellar_mass=None):
        base = super().mass_loading(redshift, halo_mass, stellar_metallicity)
        return base * metallicity_function(stellar_metallicity, **self.step)


def simulate(mass, mass_rate, redshift, cfg, model="as_published", metal_step=None):
    """The model's state for one scenario; cfg must have sn.metallicity_step off. metal_step: Equation 8, or None."""
    run = integrator(cfg, model)
    if metal_step is not None:
        run.wind_model = MetalDependentLoading(cfg, metal_step)
    state, cosmic_time = run.run(mass, mass_rate, redshift)
    if model == "as_published":
        state.dust_mass[:] = published_dust(state, cosmic_time, redshift, mass, cfg, run.wind_model)
    return state


def ratio(a, b):
    """a / b, NaN where b is not positive."""
    return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def run_all(spec, model):
    inputs, out, trees = spec.inputs, {}, Trees()
    z, keep = trees.redshift, output_times(trees.time)
    out["redshift"], out["time_gyr"] = z[keep], trees.time[keep]
    snapshots = [int(np.argmin(np.abs(z - zs))) for zs in inputs["snapshot_redshifts"]]
    for name, scenario in inputs["scenarios"].items():
        cfg = config.override(**{**inputs["base_overrides"], **scenario["overrides"]})
        step = inputs["metal_dependent_step"] if scenario.get("metal_dependent_feedback") else None
        for m in scenario["masses_msun"]:
            state = simulate(*trees(m, model), z, cfg, model=model, metal_step=step)
            key = f"{name}/{m:.0e}"
            for q in QUANTITIES:
                out[f"{key}/{q}"] = np.percentile(getattr(state, q)[:, keep], [10, 50, 90], axis=0)
            at = {q: getattr(state, q)[:, snapshots] for q in QUANTITIES}             # (haloes, redshifts)
            out[f"{key}/snap_stars_mass"] = at["stars_mass"]
            out[f"{key}/snap_Zg"] = ratio(at["gas_metals"], at["gas_mass"]) / Z_SUN
            out[f"{key}/snap_Zs"] = ratio(at["stars_metals"], at["stars_mass"]) / Z_SUN
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS, default="as_published")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--allow-dirty", action="store_true", help="run from uncommitted code; the record is graded exploratory")
    args = ap.parse_args(argv)

    spec = dataclasses.replace(RunSpec.from_json(SPEC), model_kwargs={"model": args.model})
    outdir = Path(args.outdir) if args.outdir else output_dir("menon2025", args.model)
    with Run(spec, outdir, allow_dirty=args.allow_dirty) as run:
        np.savez_compressed(run.path("results.npz"), **run_all(spec, args.model))
        run.add_output("results.npz")
    print(run.dir)


if __name__ == "__main__":
    main()
