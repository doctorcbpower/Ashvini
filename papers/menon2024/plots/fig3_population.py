"""Figure 3: 100 haloes of 1e7 Msun, median and 10th to 90th percentile."""
from .common import baryon_history, load, save


def main():
    r = load(__doc__)
    fig = baryon_history(r, 1e7, [("inst_uv", "inst_uv"), ("del_uv", "del_uv")], text=r"$m_h=10^7 M_\odot$")
    save(r, fig, "fig3_population")


if __name__ == "__main__":
    main()
