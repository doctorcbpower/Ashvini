"""
Plot the histories of a recorded run: halo mass, gas, stars and the black hole against cosmic time, one line per tree.

    python -m paper_drivers.hzbh.plot_trajectories RUN_DIR [--out FIGURE.png]

RUN_DIR is a run directory made by ``paper_drivers.hzbh.run``. It holds ``trajectories_critical.npz`` (every tree at its own
critical seed) and, if the specification gave ``inputs.fixed_seed_msun``, ``trajectories_fixed.npz`` (every tree at that one
seed). Each file is a row of four panels sharing one mass axis and joined with no gap between them; a tree has the same colour in every panel. Solid lines are the total of a kind and
the other line styles show its parts: gas (cold gas in the galaxy and nucleus, solid; hot halo gas, dashed), stars (all stars,
solid; nuclear stars, dotted); a key is drawn in the first panel. The figure is written next to the run's outputs, so it can be traced to the manifest.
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
        ("black hole mass", [("bh_mass", "-")]),
    ]
    for ax, (title, parts) in zip(axes, panels):
        for i in range(n):
            for key, style in parts:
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


def plot_run(run_dir, out=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    files = [("trajectories_critical.npz", "critical seed"), ("trajectories_fixed.npz", "fixed seed")]
    present = [(f, lab) for f, lab in files if (run_dir / f).exists()]
    if not present:
        raise FileNotFoundError(f"no trajectories_*.npz in {run_dir}")
    fig, axes = plt.subplots(len(present), 4, figsize=(11, 3.4 * len(present)), sharex=True, sharey=True, squeeze=False)
    for row, (f, lab) in zip(axes, present):
        d = np.load(run_dir / f)
        seeds = d["seed_mass"]
        _row(row, d, lab + (f" ({seeds[0]:.0e} Msun)" if np.all(seeds == seeds[0]) else ""))
    for ax in axes[-1]:
        ax.set_xlabel("cosmic time (Gyr)")
    for ax in axes.ravel():                            # no tick at the right edge, where it would meet the next panel's first label
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    for row in axes:                                   # the panels share one mass axis, so only the first shows it
        for ax in row[1:]:
            ax.tick_params(labelleft=False)
    from matplotlib.lines import Line2D
    key = [Line2D([], [], color="k", ls="-", lw=0.9), Line2D([], [], color="k", ls="--", lw=0.9), Line2D([], [], color="k", ls=":", lw=0.9)]
    axes[0][0].legend(key, ["total (gas: cold; stars: all)", "hot halo gas", "nuclear stars"], fontsize=7, loc="lower right",
                      frameon=False)
    fig.subplots_adjust(wspace=0.0, hspace=0.3, left=0.07, right=0.99, top=0.93, bottom=0.1)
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
