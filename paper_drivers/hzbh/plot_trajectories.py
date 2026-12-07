"""
Plot the histories of a recorded run: halo mass, gas, stars and the black hole against cosmic time, one line per tree.

    python -m paper_drivers.hzbh.plot_trajectories RUN_DIR [--out FIGURE.png]

RUN_DIR is a run directory made by ``paper_drivers.hzbh.run``. It holds ``trajectories_critical.npz`` (every tree at its own
critical seed) and, if the specification gave ``inputs.fixed_seed_msun``, ``trajectories_fixed.npz`` (every tree at that one
seed). Each file is a row of four panels (the last shows the black hole mass over its seed mass); a tree has the same colour in every panel. Solid lines are the total of a kind and
the other line styles show its parts: gas (cold gas in the galaxy and nucleus, solid; hot halo gas, dashed), stars (all stars,
solid; nuclear stars, dotted). The figure is written next to the run's outputs, so it can be traced to the manifest.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _row(axes, d, label):
    t, z = d["cosmic_time"], d["redshift"]
    n = d["halo_mass"].shape[0]
    colours = [f"C{i % 10}" for i in range(n)]
    panels = [
        ("halo mass", [("halo_mass", "-")]),
        ("gas mass", [(("gas_gal", "gas_nuc"), "-"), ("gas_hot", "--")]),
        ("stellar mass", [(("stars_gal", "stars_nuc"), "-"), ("stars_nuc", ":")]),
        ("black hole growth", [("growth", "-")]),
    ]
    for ax, (title, parts) in zip(axes, panels):
        for i in range(n):
            for key, style in parts:
                if key == "growth":
                    y = d["bh_mass"][i] / d["seed_mass"][i]
                else:
                    y = sum(d[k][i] for k in key) if isinstance(key, tuple) else d[key][i]
                ax.plot(t, np.where(y > 0, y, np.nan), style, color=colours[i], lw=0.9)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=9)
        ax.tick_params(direction="in", top=True, right=True)
        # redshift on the top edge, from the run's own time-redshift grid
        sec = ax.secondary_xaxis("top", functions=(lambda x: np.interp(x, t, z), lambda x: np.interp(x, z[::-1], t[::-1])))
        sec.set_xticks([5, 6, 8, 10, 15])
        sec.tick_params(direction="in", labelsize=7)
    axes[0].set_ylabel(f"{label}\nmass (Msun)", fontsize=9)
    axes[3].set_ylabel("M_BH / M_seed")


def plot_run(run_dir, out=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    files = [("trajectories_critical.npz", "critical seed"), ("trajectories_fixed.npz", "fixed seed")]
    present = [(f, lab) for f, lab in files if (run_dir / f).exists()]
    if not present:
        raise FileNotFoundError(f"no trajectories_*.npz in {run_dir}")
    fig, axes = plt.subplots(len(present), 4, figsize=(11, 3.2 * len(present)), sharex=True, squeeze=False)
    for row, (f, lab) in zip(axes, present):
        d = np.load(run_dir / f)
        seeds = d["seed_mass"]
        _row(row, d, lab + (f" ({seeds[0]:.0e} Msun)" if np.all(seeds == seeds[0]) else ""))
    for ax in axes[-1]:
        ax.set_xlabel("cosmic time (Gyr)")
    fig.tight_layout()
    out = Path(out) if out else run_dir / "trajectories.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    print(plot_run(a.run_dir, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
