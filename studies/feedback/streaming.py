"""
A spread of baryon-dark matter streaming velocities, without new runs: the runs of lw.py at 0, 15, 30, 45 and 60 km/s
weighted by the velocity distribution, as patchy.py does for z_reion.

    python -m studies.feedback.streaming          with the Lyman-Werner background
    python -m studies.feedback.streaming nolw     without it (run lw.py nolw first)

The speed at recombination is Maxwellian with rms V_RMS = 30 km/s (Tseliakhovich & Hirata 2010, quoted from memory). Each
history draws independently (the exact average, no draws): a cosmic average. The runs at a single velocity stand for one
region, since the velocity is coherent over a few comoving Mpc. No correlation with assembly is put in: the trees do not
know about streaming.
"""
import sys
from math import erf

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import lw
from . import patchy
from . import photo_events as pe
from . import reion_range as rr
from .common import OUT

V_RMS = 30.0
NODES = np.array(list(lw.VARIANTS.values()))
EDGES = np.concatenate(([0.0], 0.5 * (NODES[1:] + NODES[:-1]), [np.inf]))


def cdf(v):
    """Maxwellian speed distribution."""
    if np.isinf(v):
        return 1.0
    s = V_RMS / np.sqrt(3.0)
    return erf(v / (np.sqrt(2.0) * s)) - np.sqrt(2.0 / np.pi) * v / s * np.exp(-0.5 * (v / s) ** 2)


def main():
    weights = np.diff([cdf(e) for e in EDGES])
    print(f"weights at v = {NODES}: {np.round(weights, 3)}")
    nolw = "nolw" in sys.argv[1:]
    variants, title, name_png = (lw.NOLW, "no background", "shell_streaming_nolw.png") if nolw else \
        (lw.VARIANTS, "Lyman-Werner background", "shell_streaming.png")
    fig, axes = plt.subplots(3, 2, figsize=(11, 11), sharex=True, sharey="row")
    for col, z_reion in enumerate(lw.Z_REION):
        stars = []
        for variant in variants:
            lw.select(z_reion, variant)
            r = pe.load(*rr.CASE)
            stars.append(rr.SURVIVING * r["stars"])
        stars, m0 = np.array(stars), r["m0"]
        cases = [(f"all at {v:g} km/s", (NODES == v).astype(float)) for v in (0.0, 30.0, 60.0)] + [("distribution", weights)]
        for (name, w), colour in zip(cases, ("k", "C0", "C3", "C2")):
            frac, median, scatter, half = patchy.summarise(stars, np.repeat(w[:, None], len(m0), axis=1), m0)
            print(f"\nz_reion {z_reion:g}, {name}: half occupied at {half:.2e}\n  fraction {np.round(frac, 2)}\n  median M*",
                  ["%.1e" % m for m in median], f"\n  scatter {np.round(scatter, 2)}")
            for ax, y in zip(axes[:, col], (frac, median, scatter)):
                ax.plot(pe.MASSES, y, color=colour, marker=".", lw=2.5 if name == "distribution" else 1.2, label=name)
        axes[0, col].set(xscale="log", xlim=(1e7, 1.3e9), title=rf"z$_{{reion}}$ = {z_reion:g}, {title}")
        axes[0, col].axvline(8.5e7, color="0.5", ls=":", lw=1)
        axes[2, col].set_xlabel(r"M$_h$ [M$_\odot$]")
    axes[1, 0].set_yscale("log")
    for ax, label in zip(axes[:, 0], ("fraction with stars", r"median M$_*$, occupied [M$_\odot$]", "scatter in log M$_*$ [dex]")):
        ax.set_ylabel(label)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / name_png, dpi=150)
    print(f"\nsaved {OUT / name_png}")


if __name__ == "__main__":
    main()
