"""Figure 6: feedback delay 0.0075 and 0.03 Gyr (the fiducial 0.015 Gyr in grey)."""
from .common import load, save, variant


def main():
    r = load(__doc__)
    save(r, variant(r, "td0.0075", r"$t_d=0.0075$ Gyr"), "fig6a_delay_short")
    save(r, variant(r, "td0.03", r"$t_d=0.03$ Gyr"), "fig6b_delay_long")


if __name__ == "__main__":
    main()
