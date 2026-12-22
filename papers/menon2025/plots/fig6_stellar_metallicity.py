"""Figure 6: stellar metallicity against stellar mass."""
from .common import load, relation, save


def main():
    r = load(__doc__)
    save(r, relation(r, "Zs", r"$Z_\star$ ($Z_\odot$)"), "fig6_stellar_metallicity")


if __name__ == "__main__":
    main()
