"""Figure 2: one 1e7 Msun halo with instantaneous or delayed feedback, with and without the UV background."""
from .common import load, panels, save

CASES = (("inst_nouv", "-", "Instantaneous + No UV"), ("inst_uv", ":", "Instantaneous + UV"),
         ("del_nouv", "--", "Delayed + No UV"), ("del_uv", "-.", "Delayed + UV"))


def main():
    r = load(__doc__)
    fig, axes = panels(r, 3, heights=[3, 3, 1], size=(6.4, 8.4))
    for name, ls, label in CASES:
        for ax, what in zip(axes, ("gas", "stars")):
            ax.plot(r.time, r[f"{name}/1e+07/example_{what}"], color="#1f2380", ls=ls, lw=2, alpha=0.85, label=label)
    axes[2].plot(r.time, r["example_halo_mass"], color="#7a1010", lw=2)
    axes[0].set_ylim(1e-1, 9e4)
    axes[1].set_ylim(1e-1, 9e4)
    axes[2].set_ylim(1e4, 7e7)
    axes[0].set_ylabel(r"$m_g$ (in $M_\odot$)")
    axes[1].set_ylabel(r"$m_\star$ (in $M_\odot$)")
    axes[2].set_ylabel(r"$m_h$ (in $M_\odot$)")
    axes[1].legend(loc="upper left")
    save(r, fig, "fig2_example_halo")


if __name__ == "__main__":
    main()
