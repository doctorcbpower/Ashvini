"""Figure 1: gas, stars and their metals with instantaneous (left) and delayed feedback, for 1e7 (top) and 1e10 Msun."""
from .common import BARYONS_AND_METALS, BLUE, RED, draw, load, mass_label, save, time_axes


def main():
    r = load(__doc__)
    fig, axes = time_axes(2, 2, (11, 7))
    for col, (scenario, color, title) in enumerate((("inst", RED, "Instantaneous + UV"), ("del", BLUE, "Delayed + UV"))):
        for row, (mass, ylim) in enumerate(((1e7, (1e-6, 5e5)), (1e10, (1e-4, 8e8)))):
            ax = axes[row, col]
            for q in BARYONS_AND_METALS:
                draw(ax, r, scenario, mass, q, color)
            ax.set_ylim(*ylim)
            mass_label(ax, mass)
        axes[0, col].text(0.96, 0.92, title, transform=axes[0, col].transAxes, ha="right")
    axes[0, 0].legend(loc="upper left", fontsize=9, ncol=2)
    save(r, fig, "fig1_fiducial")


if __name__ == "__main__":
    main()
