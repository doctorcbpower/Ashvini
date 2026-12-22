"""Figure 8: dust in haloes of 1e10 Msun."""
from .common import dust, load, save


def main():
    r = load(__doc__)
    save(r, dust(r, 1e10, (1e-4, 8e8)), "fig8_dust_high_mass")


if __name__ == "__main__":
    main()
