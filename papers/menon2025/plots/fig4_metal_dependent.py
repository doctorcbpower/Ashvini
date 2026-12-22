"""Figure 4: metal-dependent feedback against the fiducial model (grey), for 1e7 and 1e10 Msun with delayed feedback."""
from .common import BARYONS_AND_METALS, BLUE, GREY, draw, load, mass_label, save, time_axes


def main():
    r = load(__doc__)
    fig, axes = time_axes(2, 1, (6, 7))
    for ax, mass, ylim in zip(axes[:, 0], (1e7, 1e10), ((1e-6, 5e5), (1e-4, 8e8))):
        for scenario, color in (("del", GREY), ("del_zdep", BLUE)):
            for q in BARYONS_AND_METALS:
                draw(ax, r, scenario, mass, q, color, band=q.endswith("metals"))
        ax.set_ylim(*ylim)
        mass_label(ax, mass)
    save(r, fig, "fig4_metal_dependent")


if __name__ == "__main__":
    main()
