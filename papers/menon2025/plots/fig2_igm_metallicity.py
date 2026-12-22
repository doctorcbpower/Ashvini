"""Figure 2: IGM metallicity 1e-5 and 0.1 Z_sun (1e7 Msun, delayed; the fiducial metals in grey)."""
from .common import load, save, variations


def main():
    r = load(__doc__)
    rows = [("zigm_low", r"$Z_{IGM}=10^{-5}Z_\odot$"), ("zigm_high", r"$Z_{IGM}=10^{-1}Z_\odot$")]
    save(r, variations(r, rows), "fig2_igm_metallicity")


if __name__ == "__main__":
    main()
