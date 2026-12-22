"""Figure 1: mass and accretion rate of 100 haloes of 1e8 Msun at z = 5."""
import numpy as np

from .common import load, panels, save


def main():
    r = load(__doc__)
    fig, axes = panels(r)
    for ax, key in zip(axes, ("assembly_mass", "assembly_rate")):
        x = r[key]
        ax.plot(r.time, x.T, color="0.7", lw=0.5, alpha=0.5)
        p = np.nanpercentile(x, [10, 50, 90], axis=0)
        for line, ls, label in zip(p, ("--", "-", ":"), ("10th percentile", "Median", "90th percentile")):
            ax.plot(r.time, line, color="#8b2626", ls=ls, lw=1.8, label=label)
    axes[0].set_ylim(1e3, 9e8)
    axes[1].set_ylim(1e3, 9e8 if r.model == "as_published" else 9e9)
    axes[0].set_ylabel(r"Halo mass, $m_h$ (in $M_\odot$)")
    published = r.model == "as_published"          # the published quantity is per unit redshift, though labelled per Gyr
    axes[1].set_ylabel(r"$|dm_h/dz|$ (in $M_\odot$)" if published else r"$\dot m_h$ (in $M_\odot$/Gyr)")
    axes[0].legend(loc="lower right")
    save(r, fig, "fig1_halo_assembly")


if __name__ == "__main__":
    main()
