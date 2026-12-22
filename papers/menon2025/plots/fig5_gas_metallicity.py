"""Figure 5: gas-phase metallicity against stellar mass (without the paper's observational points)."""
from .common import load, relation, save


def main():
    r = load(__doc__)
    save(r, relation(r, "Zg", r"$Z_g$ ($Z_\odot$)"), "fig5_gas_metallicity")


if __name__ == "__main__":
    main()
