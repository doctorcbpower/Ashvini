"""Every figure from one run: python -m papers.menon2024.plots.all [--model present]"""
from . import (fig1_halo_assembly, fig2_example_halo, fig3_population, fig4_sf_efficiency, fig5_fb_efficiency, fig6_delay,
               fig7_reionization, fig8_stellar_fraction, figA1_low_high_mass)

if __name__ == "__main__":
    for module in (fig1_halo_assembly, fig2_example_halo, fig3_population, fig4_sf_efficiency, fig5_fb_efficiency, fig6_delay,
                   fig7_reionization, fig8_stellar_fraction, figA1_low_high_mass):
        module.main()
