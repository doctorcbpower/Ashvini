# Menon & Power 2024

*On bursty star formation during cosmological reionisation: how does it influence the baryon mass content of dark matter haloes?*
PASA 41, e049; [arXiv:2405.03211](https://arxiv.org/abs/2405.03211).

**Status: every figure has a script, and they reproduce the paper.** The figures were made by an earlier script of the authors'
(`Merger_Tree_Routine.py`) that is not in this repository. `published.py` here gets its behaviour from `ashvini`'s integrator and physics, with only the
script's differences replaced.

## Run

```bash
python -m papers.menon2024.run                      # about 2 minutes; --model present for the corrected model
python -m papers.menon2024.plots.all                # all figures; --model present likewise
```

Needs `data/inputs/merger_trees.h5` (528 MB, not in git, not yet archived; SHA-256 in `specs/figures.json`).

| Item | Command (`python -m papers.menon2024.plots.` +) | Reads | Writes (`.pdf`, `.png`) |
|---|---|---|---|
| Fig. 1 halo assembly | `fig1_halo_assembly` | latest `results.npz` | `fig1_halo_assembly` |
| Fig. 2 example halo | `fig2_example_halo` | " | `fig2_example_halo` |
| Fig. 3 population | `fig3_population` | " | `fig3_population` |
| Fig. 4 star formation efficiency | `fig4_sf_efficiency` | " | `fig4a_…_low`, `fig4b_…_high` |
| Fig. 5 feedback efficiency | `fig5_fb_efficiency` | " | `fig5a_…_low`, `fig5b_…_high` |
| Fig. 6 feedback delay | `fig6_delay` | " | `fig6a_delay_short`, `fig6b_delay_long` |
| Fig. 7 early reionization | `fig7_reionization` | " | `fig7_reionization` |
| Fig. 8 stellar fraction | `fig8_stellar_fraction` | " | `fig8_stellar_fraction` |
| Fig. A1 low and high mass | `figA1_low_high_mass` | " | `figA1a_low_mass`, `figA1b_high_mass` |

Runs are in `<output root>/menon2024/<model>/<run id>/`, figures in `<output root>/paper_figures/menon2024/<model>/`.

## The two models

`as_published` (the default) is `published.py`, on the trees' stored accretion rate. `present` is the model in `ashvini/`. They differ in:

| | `as_published` | `present` |
|---|---|---|
| Accretion rate | the trees' dm_h/dz (without part of the merger growth), read as M⊙/Gyr | dm_h/dt from the mass history |
| Accretion smoothing | none | over 0.5 halo dynamical times (`accretion.smoothing_t_dyn`) |
| Feedback delay | a fixed number of steps: 15 Myr at z = 25, 385 Myr at z = 5 | 15 Myr throughout |
| Step length | every step has the run's mean length | each step's own |
| Instantaneous feedback | free-fall time and mass loading taken at the step numbered by the halo's number (0 to 99), so at z ≈ 25 | at the current redshift |
| Cosmic time | matter dominated, starting at 0.13 Gyr | Planck18 |

H(z) in the UV term is in 1/Gyr in both.

## How `as_published` is built from the package

`published.py` runs `ashvini`'s `GridIntegrator`: its exact step for gas and stars, supernova wind loading, UV suppression and
free-fall star formation law. Only the script's differences are swapped in, without changing the package:

| The script's behaviour | How it goes in |
|---|---|
| Its own H(z), in star formation and UV suppression | `ScriptStarFormation`, `ScriptInflow` |
| Its baryon fraction | `ScriptInflow` |
| Matter-dominated time, constant step length, halo-number indexing | `ScriptStep`, one more process in the chain |
| Delay counted in steps | `StepCountDelay` (`papers/published.py`) |

The script stepped with fourth-order Runge-Kutta. Against a standalone rewrite of that, the plotted 10th, 50th and 90th percentiles
typically differ by less than 0.1%, and 99% of points by less than 6% (19% with the delay corrected).

## What each correction does

`python -m papers.separate_corrections` (about 25 minutes) runs all eight combinations and writes `<output root>/corrections/`.
"Numerics" here means each step's own length, and instantaneous feedback at the current redshift. The combinations have no accretion
smoothing, as the paper had none; the numbers below are without it. The `present` model has it, which lowers median stellar masses at
z = 5 by about 15% (10⁷ and 10¹⁰ M⊙).

- **Accretion rate** sets the masses. Correcting it alone, stellar masses at z = 5 rise 30 to 40 times at 10⁷ M⊙ and about 20 times
  at 10¹¹ M⊙.
- **Delay and step length together** set the burstiness. The fraction of delayed 10⁷ M⊙ haloes that lose all their gas between
  0.25 Gyr and z = 7 is 1 as published, 0.9 with the delay alone corrected, 0.88 with the numerics alone, and 0.08 with both. With the
  rate corrected too it is 0.67, mostly before 0.4 Gyr and never after 0.6 Gyr.
- **Numerics** alone changes stellar masses by less than 1.5 times, except delayed feedback at 10¹¹ M⊙ (6 times). It raises the gas
  of instantaneous 10⁷ M⊙ haloes at z = 7 about 3 times.
- With all three, the results match the `present` model without smoothing: final stellar masses 16 to 70 times the published ones.
- Keeping only every 2nd or 4th step of the trees leaves the `present` results unchanged to better than a few per cent.

## Comparison (`as_published` against the arXiv v1 figures)

All figures agree by eye, including the gas and stellar histories, the timing of the bursts and the stellar fractions.

## Other notes

- The 5×10¹⁰ M⊙ group of the tree file is empty (all zeros), so Fig. 8 lacks that mass.
- τ_sf = 0.141/(H f_sf); the paper writes 0.15.
- Figure 2 is halo 55 of the 10⁷ M⊙ bin.
- `notebooks/menon_power_2024_all_figures.ipynb` is an earlier attempt; these scripts replace it for the paper's figures.
