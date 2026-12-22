"""Figure 4: star formation efficiency 0.0015 and 0.1 (the fiducial 0.015 in grey)."""
from .common import load, save, variant


def main():
    r = load(__doc__)
    save(r, variant(r, "esf0.0015", r"$\epsilon_{sf}=0.0015$"), "fig4a_sf_efficiency_low")
    save(r, variant(r, "esf0.1", r"$\epsilon_{sf}=0.1$"), "fig4b_sf_efficiency_high")


if __name__ == "__main__":
    main()
