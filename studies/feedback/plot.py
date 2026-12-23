"""
Median stellar mass against halo mass for chosen cases of one study, with Moster et al. (2018).

    python -m studies.feedback.plot <study> "<case name>" ["<case name>" ...]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import OUT, moster
from .trials import REDSHIFTS


def main(study, names):
    d = np.load(OUT / f"{study}.npz")
    edges = np.arange(10.0, 12.75, 0.25)
    x = 10 ** (0.5 * (edges[1:] + edges[:-1]))
    fig, axes = plt.subplots(1, len(REDSHIFTS), figsize=(18, 4.2), sharey=True)
    for j, (ax, z) in enumerate(zip(axes, REDSHIFTS)):
        for name in names:
            lm = np.log10(np.maximum(d[f"{name}|mh"][:, j], 1))
            bins = [(lm >= lo) & (lm < hi) for lo, hi in zip(edges[:-1], edges[1:])]
            ax.plot(x, [np.median(d[f"{name}|ms"][k, j]) if k.sum() >= 15 else np.nan for k in bins], lw=2, label=name)
        ax.plot(x, moster(x, z), color="#e76f51", lw=4, alpha=0.8, label="Moster+18")
        ax.set(xscale="log", yscale="log", title=f"z = {z}", xlabel=r"$M_h(z)\ (M_\odot)$", ylim=(1e5, 3e11))
    axes[0].set_ylabel(r"median $M_\star\ (M_\odot)$")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    path = OUT / f"{study}.png"
    fig.savefig(path, dpi=120)
    print(path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
