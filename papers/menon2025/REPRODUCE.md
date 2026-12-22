# Menon, Balu & Power

*On bursty star formation during cosmological reionization: influence on the metal and dust content of low-mass galaxies.*
[arXiv:2508.08363v2](https://arxiv.org/abs/2508.08363).

## Run

```bash
python -m papers.menon2025.run                      # about 2 minutes; --model present for the corrected model
python -m papers.menon2025.plots.all                # all figures; --model present likewise
```

Needs `data/inputs/merger_trees.h5` (528 MB, not in git, not yet archived; SHA-256 in `specs/figures.json`).

| Item | Command (`python -m papers.menon2025.plots.` +) | Reads | Writes (`.pdf`, `.png`) |
|---|---|---|---|
| Fig. 1 fiducial | `fig1_fiducial` | latest `results.npz` | `fig1_fiducial` |
| Fig. 2 IGM metallicity | `fig2_igm_metallicity` | " | `fig2_igm_metallicity` |
| Fig. 3 metal yield | `fig3_metal_yield` | " | `fig3_metal_yield` |
| Fig. 4 metal-dependent feedback | `fig4_metal_dependent` | " | `fig4_metal_dependent` |
| Fig. 5 gas metallicity relation | `fig5_gas_metallicity` | " | `fig5_gas_metallicity` |
| Fig. 6 stellar metallicity relation | `fig6_stellar_metallicity` | " | `fig6_stellar_metallicity` |
| Fig. 7 dust, 10⁷ M⊙ | `fig7_dust_low_mass` | " | `fig7_dust_low_mass` |
| Fig. 8 dust, 10¹⁰ M⊙ | `fig8_dust_high_mass` | " | `fig8_dust_high_mass` |

Runs are in `<output root>/menon2025/<model>/<run id>/`, figures in `<output root>/paper_figures/menon2025/<model>/`.

## The two models

The default, `as_published`, reproduces the paper. `papers/published.py` lists what it does differently from the model as it should be
(`present`):

1. The trees' `halo_growth_rates` is dm_h/dz and is read as M⊙/Gyr. Integrated over time it supplies about a tenth of the halo's mass.
2. The feedback delay is a fixed number of steps on a grid uniform in z: 15 Myr at z = 25, 385 Myr at z = 5, not 0.015 Gyr.
3. Dust destruction is M_swept γ SFR / (stars formed in one step), γ = 1.3×10⁻⁴. It depends on the step length and not on the dust mass,
   unlike Equation 14 (γ = 1.077×10⁻²).

With `present`, final stellar, gas and metal masses are roughly 3 to 25 times higher in the 10⁷ and 10¹⁰ M⊙ haloes, and the
delayed haloes of 10⁷ M⊙ keep some gas. The paper's conclusions should be rechecked against that run.

## Comparison (by eye against the arXiv v2 figures)

All eight figures agree (Figs. 5 and 7 against the files in the arXiv source; Fig. 5 without its observational points).

Instantaneous feedback takes the present star formation rate in the dust equations (confirmed by an author). The committed August
2025 code used the delayed one, which does not match Fig. 8.

Inferred rather than known:

- How Figs. 5 and 6 bin in stellar mass (here 0.5 dex, at least 10 haloes).

Missing: the observational points of Figs. 5 and 6, and the 5×10¹⁰ M⊙ mass bin, which is empty in the tree file.
