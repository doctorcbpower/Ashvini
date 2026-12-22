"""Every figure from one run: python -m papers.menon2025.plots.all [--model present]"""
from . import (fig1_fiducial, fig2_igm_metallicity, fig3_metal_yield, fig4_metal_dependent, fig5_gas_metallicity,
               fig6_stellar_metallicity, fig7_dust_low_mass, fig8_dust_high_mass)

if __name__ == "__main__":
    for module in (fig1_fiducial, fig2_igm_metallicity, fig3_metal_yield, fig4_metal_dependent, fig5_gas_metallicity,
                   fig6_stellar_metallicity, fig7_dust_low_mass, fig8_dust_high_mass):
        module.main()
