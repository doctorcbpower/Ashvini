"""Figure 5: feedback efficiency 2 and 7 (the fiducial 5 in grey)."""
from .common import load, save, variant


def main():
    r = load(__doc__)
    save(r, variant(r, "efb2", r"$\epsilon_{fb}=2$"), "fig5a_fb_efficiency_low")
    save(r, variant(r, "efb7", r"$\epsilon_{fb}=7$"), "fig5b_fb_efficiency_high")


if __name__ == "__main__":
    main()
