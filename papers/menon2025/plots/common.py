"""
What the figure scripts share: reading the latest run, the redshift axis, bands and saving.

    python -m papers.menon2025.plots.fig1_fiducial [--model present] [--run RUN_DIR]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ashvini import utils  # noqa: E402
from ashvini.paths import output_dir  # noqa: E402

RED, BLUE, GREY = "#8b2626", "#2b2e8c", "0.6"
CURVES = {"gas_mass": ("-", r"$M_g$"), "stars_mass": ("-.", r"$M_\star$"), "gas_metals": ("--", r"$M_{Z,g}$"),
          "stars_metals": (":", r"$M_{Z,\star}$"), "dust_mass": ("--", r"$M_d$")}
BARYONS_AND_METALS = ("gas_mass", "stars_mass", "gas_metals", "stars_metals")


class Results:
    def __init__(self, run_dir, model):
        self.model = model
        self.data = np.load(run_dir / "results.npz")
        self.spec = json.loads((run_dir / "spec_resolved.json").read_text())
        self.time = self.data["time_gyr"]
        self.figures = output_dir("paper_figures", "menon2025", model)

    def __getitem__(self, key):
        return self.data[key]


def load(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--model", choices=("as_published", "present"), default="as_published")
    ap.add_argument("--run", default=None, help="run directory (default: the latest completed one)")
    args = ap.parse_args()
    if args.run:
        return Results(Path(args.run), args.model)
    runs = []
    for d in output_dir("menon2025", args.model).iterdir():
        manifest = d / "manifest.json"
        if manifest.is_file() and json.loads(manifest.read_text())["status"] == "completed":
            runs.append((json.loads(manifest.read_text())["started_utc"], d))
    if not runs:
        raise SystemExit(f"no completed run: python -m papers.menon2025.run --model {args.model}")
    return Results(max(runs)[1], args.model)


def time_axes(rows, cols, size):
    fig, axes = plt.subplots(rows, cols, figsize=size, sharex=True, squeeze=False, gridspec_kw=dict(hspace=0, wspace=0.0 if cols == 1 else 0.18))
    for ax in axes.flat:
        ax.set_yscale("log", nonpositive="clip")
        ax.set_xlim(0.0, 1.2)
        ax.grid(True, ls="--", alpha=0.4)
        ax.tick_params(direction="in", which="both")
    ticks = np.arange(0.2, 1.21, 0.2)
    for ax in axes[0]:
        top = ax.twiny()
        top.set_xlim(ax.get_xlim())
        top.set_xticks(ticks, [f"{z:.3g}" for z in utils.z_at_time(ticks)])
        top.set_xlabel("Redshift, z")
    for ax in axes[-1]:
        ax.set_xlabel("Cosmic Time (Gyr)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$M$ ($M_\odot$)")
    return fig, axes


def draw(ax, results, scenario, mass, quantity, color, band=True):
    p = results[f"{scenario}/{mass:.0e}/{quantity}"]
    ls, label = CURVES[quantity]
    if band:
        ax.fill_between(results.time, p[0], p[2], color=color, alpha=0.2, lw=0)
    ax.plot(results.time, p[1], color=color, ls=ls, lw=1.6, label=label)


def mass_label(ax, mass):
    ax.text(0.96, 0.08, rf"$M_h=10^{{{int(np.log10(mass))}}}\,M_\odot$", transform=ax.transAxes, ha="right")


def variations(results, rows):
    """Figs. 2 and 3: (scenario, title) per panel for 1e7 Msun, the fiducial metals in grey behind."""
    fig, axes = time_axes(len(rows), 1, (6, 7))
    for ax, (scenario, title) in zip(axes[:, 0], rows):
        for q in ("gas_metals", "stars_metals"):
            draw(ax, results, "del", 1e7, q, GREY)
        for q in BARYONS_AND_METALS:
            draw(ax, results, scenario, 1e7, q, BLUE, band=q.endswith("metals"))
        ax.set_ylim(1e-8, 5e5)
        ax.text(0.96, 0.08, title, transform=ax.transAxes, ha="right")
    axes[0, 0].legend(*[h[2:] for h in axes[0, 0].get_legend_handles_labels()], loc="upper left", fontsize=9)
    return fig


def dust(results, mass, ylim):
    """Figs. 7 and 8: gas, stars and dust for instantaneous (upper) and delayed (lower) feedback."""
    fig, axes = time_axes(2, 1, (6, 7))
    for ax, scenario, color in zip(axes[:, 0], ("inst", "del"), (RED, BLUE)):
        for q in ("gas_mass", "stars_mass", "dust_mass"):
            draw(ax, results, scenario, mass, q, color, band=q == "dust_mass")
        ax.set_ylim(*ylim)
        mass_label(ax, mass)
    axes[0, 0].legend(loc="upper left", fontsize=9)
    return fig


def relation(results, what, ylabel):
    """
    Figs. 5 and 6: metallicity against stellar mass at z = 5, 7 and 10, all mass bins together, in bins of 0.5 dex in stellar mass
    (median and 10th to 90th percentile; bins with fewer than 10 haloes are left out). The paper does not say how it binned.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, gridspec_kw=dict(wspace=0))
    edges = np.arange(0.0, 8.51, 0.5)
    redshifts = results.spec["inputs"]["snapshot_redshifts"]
    for ax, scenario, title in zip(axes, ("del", "del_zdep"), ("Fiducial feedback", "Metal-dependent feedback")):
        masses = results.spec["inputs"]["scenarios"][scenario]["masses_msun"]
        for i, (z, color) in enumerate(zip(redshifts, (BLUE, "#2e8b30", RED))):
            stars = np.concatenate([results[f"{scenario}/{m:.0e}/snap_stars_mass"][:, i] for m in masses])
            value = np.concatenate([results[f"{scenario}/{m:.0e}/snap_{what}"][:, i] for m in masses])
            good = (stars > 0) & np.isfinite(value) & (value > 0)
            x, p = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                inside = good & (stars >= 10 ** lo) & (stars < 10 ** hi)
                if inside.sum() >= 10:
                    x.append(10 ** (0.5 * (lo + hi)))
                    p.append(np.percentile(value[inside], [10, 50, 90]))
            p = np.array(p).T
            ax.fill_between(x, p[0], p[2], color=color, alpha=0.2, lw=0)
            ax.plot(x, p[1], color=color, ls="--", label=rf"$z={z}$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1.0, 1e9)
        ax.set_title(title)
        ax.grid(True, ls="--", alpha=0.4)
        ax.set_xlabel(r"$M_\star$ ($M_\odot$)")
    axes[0].set_ylabel(ylabel)
    axes[0].legend(loc="upper left")
    return fig


def save(results, fig, name):
    if results.model == "present":            # the axis limits are the paper's; the corrected masses can run off the top
        for ax in fig.axes:
            highest = ax.dataLim.y1
            if ax.get_yscale() == "log" and np.isfinite(highest) and highest > ax.get_ylim()[1]:
                ax.set_ylim(top=3 * highest)
    path = results.figures / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(path)
