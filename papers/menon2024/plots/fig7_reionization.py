"""Figure 7: reionization at z = 10 (the fiducial z = 7 in grey)."""
from .common import load, save, variant


def main():
    r = load(__doc__)
    save(r, variant(r, "zrei10", r"$z_{rei}=10$"), "fig7_reionization")


if __name__ == "__main__":
    main()
