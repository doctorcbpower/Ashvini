"""
What each correction to the published behaviour (papers/published.py) changes, on its own and together.

    python -m papers.separate_corrections

Three corrections each: the accretion rate (dm_h/dt, not dm_h/dz), the delay (t_d in time, not a number of steps), and for 2024 the
numerics (each step its own length, and instantaneous feedback at the current redshift: menon2024/published.py), for 2025 the dust
destruction. All eight combinations are run, without accretion smoothing as in the papers, and also the present model, which has it. It reruns the present model on every 2nd and 4th step
of the trees, to see that the numbers do not depend on the step length.
Writes summary.json, summary.md and a figure under <output root>/corrections/.
"""
import itertools
import json
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ashvini import config, utils  # noqa: E402
from ashvini.components.delay import make_delay  # noqa: E402
from ashvini.components.inflow import CosmicInflow  # noqa: E402
from ashvini.integrators.grid import GridIntegrator  # noqa: E402
from ashvini.paths import output_dir  # noqa: E402

from .published import StepCountDelay, Trees, published_dust  # noqa: E402
from .menon2024 import published as published_2024  # noqa: E402
from .menon2024.run import SPEC as SPEC_2024  # noqa: E402
from .menon2025.run import SPEC as SPEC_2025  # noqa: E402

THIRD = {"2024": "numerics", "2025": "dust"}
MASSES = {"2024": (1e7, 1e11), "2025": (1e7, 1e10)}
FEEDBACK = ("instantaneous", "delayed")


def run(cfg, mass, rate, z, fixed, paper):
    """
    (state, cosmic time) for one combination; ``fixed`` is the set of corrections applied, or None for the present model.
    """
    if paper == "2024" and fixed is not None:
        gas, stars = published_2024.simulate(mass, rate, z, cfg, true_step="numerics" in fixed, step_redshift="numerics" in fixed,
                                             delay_in_time="delay" in fixed)
        return SimpleNamespace(gas_mass=gas, stars_mass=stars, dust_mass=np.full_like(gas, np.nan)), published_2024.cosmic_time(z)
    if fixed is None:
        fixed = {"rate", "delay", "dust"}
    else:                                   # the corrections are to the papers, which smoothed nothing
        cfg = config.override(cfg, **{"accretion.smoothing_t_dyn": 0.0})
    model = GridIntegrator(cfg)
    model.inflow = CosmicInflow(cfg)
    model.delay_factory = (lambda t: make_delay(cfg, t)) if "delay" in fixed else (lambda t: StepCountDelay(cfg, t))
    state, t = model.run(mass, rate, z)
    if paper == "2025" and "dust" not in fixed:
        state.dust_mass[:] = published_dust(state, t, z, mass, cfg, model.wind_model)
    return state, t


def measures(state, time, z):
    """Medians over haloes, and the fraction of haloes that lose all their gas between 0.25 Gyr and reionization."""
    at = lambda q, zz: float(np.median(getattr(state, q)[:, int(np.argmin(np.abs(z - zz)))]))
    window = (time > 0.25) & (z > 7.0)
    return {"stars_z5": at("stars_mass", 5.0), "gas_z7": at("gas_mass", 7.0), "gas_z5": at("gas_mass", 5.0),
            "dust_z5": at("dust_mass", 5.0), "emptied_before_reionization": float(np.mean((state.gas_mass[:, window] <= 0).any(axis=1)))}


def specification(paper):
    path = SPEC_2024 if paper == "2024" else SPEC_2025
    return json.loads(path.read_text())["inputs"]["base_overrides"]


def combinations(paper):
    names = ("rate", "delay", THIRD[paper])
    return [frozenset(c) for k in range(4) for c in itertools.combinations(names, k)]


def label(fixed):
    return "present model" if fixed is None else "published" if not fixed else "all three" if len(fixed) == 3 else " + ".join(sorted(fixed))


def thinned(mass, z, time, stride):
    """Every ``stride``-th step, keeping the last, with dm_h/dt from the thinned masses."""
    keep = np.unique(np.append(np.arange(0, len(z), stride), len(z) - 1))
    m, t = mass[:, keep], time[keep]
    rate = np.maximum(np.diff(m, axis=1), 0.0) / np.diff(t)
    return m, np.concatenate([rate, rate[:, -1:]], axis=1), z[keep], t


def main():
    trees, out = Trees(), output_dir("corrections")
    z, time = trees.redshift, trees.time
    results, curves, convergence = [], {}, []
    for paper in ("2024", "2025"):
        base = specification(paper)
        for mass_bin, feedback in itertools.product(MASSES[paper], FEEDBACK):
            cfg = config.override(**{**base, "sn.type": feedback})
            for fixed in combinations(paper) + [None]:
                mass, rate = trees(mass_bin, "present" if fixed is None or "rate" in fixed else "as_published")
                state, t = run(cfg, mass, rate, z, fixed, paper)
                results.append({"paper": paper, "mass": mass_bin, "feedback": feedback, "fixed": label(fixed),
                                **measures(state, t, z)})
                if paper == "2024" and mass_bin == 1e7:
                    curves[fixed, feedback] = t, np.median(state.gas_mass, axis=0), np.median(state.stars_mass, axis=0)
            mass, _ = trees(mass_bin, "present")
            for stride in (1, 2, 4):
                m, r, zz, t = thinned(mass, z, time, stride)
                state, _ = run(cfg, m, r, zz, None, paper)
                convergence.append({"paper": paper, "mass": mass_bin, "feedback": feedback, "stride": stride, **measures(state, t, zz)})
            print(paper, f"{mass_bin:.0e}", feedback, flush=True)
    (out / "summary.json").write_text(json.dumps({"results": results, "convergence": convergence}, indent=1))

    keys = ("stars_z5", "gas_z7", "gas_z5", "dust_z5", "emptied_before_reionization")
    lines = ["| paper | M_h | feedback | corrected | " + " | ".join(keys) + " |", "|---" * 9 + "|"]
    for r in results:
        lines.append(f"| {r['paper']} | {r['mass']:.0e} | {r['feedback']} | {r['fixed']} | " + " | ".join(f"{r[k]:.2g}" for k in keys) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    columns = [frozenset(), frozenset({"rate"}), frozenset({"delay"}), frozenset({"numerics"}), None]
    fig, axes = plt.subplots(2, len(columns), figsize=(17, 6.5), sharex=True, sharey="row", gridspec_kw=dict(hspace=0, wspace=0))
    keep = np.arange(0, len(time), 20)
    for col, fixed in enumerate(columns):
        axes[0, col].set_title("present model" if fixed is None else "published" if not fixed else f"only {next(iter(fixed))} corrected")
        for feedback, color, ls in zip(FEEDBACK, ("#2b2e8c", "#8b2626"), (":", "-")):
            t, *histories = curves[fixed, feedback]
            for row, y in enumerate(histories):
                axes[row, col].plot(t[keep], y[keep], color=color, ls=ls, lw=1.8, label=feedback)
        for ax in axes[:, col]:
            ax.set_yscale("log", nonpositive="clip")
            ax.axvline(float(utils.time_at_z(7.0)), color="0.6", lw=0.8)
            ax.grid(True, ls="--", alpha=0.4)
        axes[1, col].set_xlabel("Cosmic time (Gyr)")
    axes[0, 0].set_ylim(1e-1, 3e5)
    axes[1, 0].set_ylim(1e-1, 2e4)
    axes[0, 0].set_ylabel(r"median $m_g$ ($M_\odot$)")
    axes[1, 0].set_ylabel(r"median $m_\star$ ($M_\odot$)")
    axes[1, 0].legend(loc="lower right")
    fig.suptitle(r"$10^7\,M_\odot$ haloes, Menon & Power 2024 set-up (grey line: reionization)")
    fig.savefig(out / "corrections_1e7.png", dpi=130, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
