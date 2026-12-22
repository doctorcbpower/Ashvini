"""
What the figure scripts share: reading the latest run, the paper's line styles, the redshift axis and saving.

    python -m papers.menon2024.plots.fig3_population [--model present] [--run RUN_DIR]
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

from .. import published  # noqa: E402

STYLE = {"inst_uv": dict(color="#2b2e8c", ls=":", label="Instantaneous + UV"),
         "del_uv": dict(color="#8b2626", ls="-.", label="Delayed + UV")}


class Results:
    """results.npz and the specification of one run."""

    def __init__(self, run_dir, model):
        self.model = model
        self.data = np.load(run_dir / "results.npz")
        self.spec = json.loads((run_dir / "spec_resolved.json").read_text())
        self.time = self.data["time_gyr"]
        self.figures = output_dir("paper_figures", "menon2024", model)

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
    for d in output_dir("menon2024", args.model).iterdir():
        manifest = d / "manifest.json"
        if manifest.is_file() and json.loads(manifest.read_text())["status"] == "completed":
            runs.append((json.loads(manifest.read_text())["started_utc"], d))
    if not runs:
        raise SystemExit(f"no completed run: python -m papers.menon2024.run --model {args.model}")
    return Results(max(runs)[1], args.model)


def panels(results, n=2, heights=None, size=(6.4, 6.6)):
    fig, axes = plt.subplots(n, 1, figsize=size, sharex=True, gridspec_kw=dict(hspace=0, height_ratios=heights or [1] * n))
    for ax in axes:
        ax.set_yscale("log", nonpositive="clip")
        ax.set_xlim(0.0, 1.2)
        ax.grid(True, ls="--", alpha=0.4)
        ax.tick_params(direction="in", which="both")
    axes[-1].set_xlabel("Cosmic Time (in Gyr)")
    top = axes[0].twiny()
    top.set_xlim(axes[0].get_xlim())
    ticks = np.arange(0.2, 1.21, 0.2)
    redshift_at = published.redshift_at if results.model == "as_published" else utils.z_at_time
    top.set_xticks(ticks, [f"{z:.3g}" for z in redshift_at(ticks)])
    top.set_xlabel("Redshift")
    return fig, axes


def band(ax, time, p, **style):
    """Median line and 10th to 90th percentile band from p = (p10, p50, p90)."""
    ax.fill_between(time, p[0], p[2], color=style["color"], alpha=0.2, lw=0)
    ax.plot(time, p[1], lw=2, **style)


def baryon_history(results, mass, scenarios, fiducial=(), text=None, ylim=((1e-1, 9e4), (1e-1, 9e4))):
    """Gas (upper) and stellar (lower) mass of one halo mass; ``fiducial`` scenarios are drawn in grey behind."""
    fig, axes = panels(results)
    for i, (ax, what) in enumerate(zip(axes, ("gas", "stars"))):
        for name, style in fiducial:
            band(ax, results.time, results[f"{name}/{mass:.0e}/{what}"], **dict(STYLE[style], color="0.6"))
        for name, style in scenarios:
            p = results[f"{name}/{mass:.0e}/{what}"]
            band(ax, results.time, p, **dict(STYLE[style], label="_" if fiducial else STYLE[style]["label"]))
        ax.set_ylim(*ylim[i])
    axes[0].set_ylabel(r"$m_g$ (in $M_\odot$)")
    axes[1].set_ylabel(r"$m_\star$ (in $M_\odot$)")
    axes[1].legend(loc="upper left")
    if text:
        axes[0].text(0.03, 0.93, text, transform=axes[0].transAxes, va="top")
    return fig


def variant(results, tag, text):
    """One variant of the 1e7 Msun population against the fiducial pair in grey (Figs. 4 to 7)."""
    pair = [("inst_uv", "inst_uv"), ("del_uv", "del_uv")]
    return baryon_history(results, 1e7, [(f"{n}_{tag}", s) for n, s in pair], fiducial=pair, text=text)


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
