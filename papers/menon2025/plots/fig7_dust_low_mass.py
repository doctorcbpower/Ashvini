"""Figure 7: dust in haloes of 1e7 Msun."""
from .common import dust, load, save


def main():
    r = load(__doc__)
    save(r, dust(r, 1e7, (1e-4, 5e5)), "fig7_dust_low_mass")


if __name__ == "__main__":
    main()
