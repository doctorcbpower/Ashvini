"""Figure 8: m_star / (m_star + m_gas) against halo mass at z = 5, 7 and 10."""
import numpy as np

from .common import STYLE, load, plt, save


def main():
    r = load(__doc__)
    masses = sorted(r.spec["inputs"]["scenarios"]["inst_uv"]["masses_msun"])
    redshifts = r.spec["inputs"]["snapshot_redshifts"]
    fig, axes = plt.subplots(1, len(redshifts), figsize=(15, 5), sharey=True, gridspec_kw=dict(wspace=0))
    for i, (ax, z) in enumerate(zip(axes, redshifts)):
        for name in ("inst_uv", "del_uv"):
            p = np.array([r[f"{name}/{m:.0e}/fraction"][:, i] for m in masses]).T
            x, p = np.array(masses)[np.isfinite(p[1])], p[:, np.isfinite(p[1])]           # 5e10 is empty in the tree file
            ax.fill_between(x, p[0], p[2], color=STYLE[name]["color"], alpha=0.2, lw=0)
            ax.plot(x, p[1], lw=2, **STYLE[name])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 10)
        ax.grid(True, ls="--", alpha=0.4)
        ax.set_xlabel(r"$m_h$ (in $M_\odot$)")
        ax.text(0.04, 0.95, rf"$z={z}$", transform=ax.transAxes, va="top")
    axes[0].set_ylabel(r"$m_\star/m_b$")
    axes[0].legend(loc="upper right")
    save(r, fig, "fig8_stellar_fraction")


if __name__ == "__main__":
    main()
