"""Figure A1: 100 haloes of 1e6 Msun and of 1e11 Msun."""
from .common import baryon_history, load, save

PAIR = [("inst_uv", "inst_uv"), ("del_uv", "del_uv")]


def main():
    r = load(__doc__)
    save(r, baryon_history(r, 1e6, PAIR, text=r"$m_h=10^6 M_\odot$"), "figA1a_low_mass")
    save(r, baryon_history(r, 1e11, PAIR, text=r"$m_h=10^{11} M_\odot$", ylim=((1e2, 8e9), (1e2, 8e9))), "figA1b_high_mass")


if __name__ == "__main__":
    main()
