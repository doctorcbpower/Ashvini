"""Figure 3: heavy element yield 0.006 and 0.6 (1e7 Msun, delayed; the fiducial metals in grey)."""
from .common import load, save, variations


def main():
    r = load(__doc__)
    rows = [("yz_low", r"$Y_Z=0.006$"), ("yz_high", r"$Y_Z=0.6$")]
    save(r, variations(r, rows), "fig3_metal_yield")


if __name__ == "__main__":
    main()
