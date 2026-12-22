# Menon & Power 2024

*On bursty star formation during cosmological reionisation: how does it influence the baryon mass content of dark matter haloes?*
PASA 41, e049; [arXiv:2405.03211](https://arxiv.org/abs/2405.03211).

**Status: every figure has a script; some reproduce the paper and some do not.** The code that made the figures is not in this
repository (its history starts in July 2024, after the paper). See "Comparison" below.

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

`papers/published.py` lists what the default, `as_published`, does differently from the model as it should be (`present`): the trees'
dm_h/dz is read as M⊙/Gyr, the feedback delay is a fixed number of steps (15 Myr at z = 25, 385 Myr at z = 5), and H(z) in the UV term
is in km/s/Mpc. The first two are confirmed by Menon, Balu & Power (`papers/menon2025`), which the same choices reproduce. The third
is what the August 2024 code did.

With `present`, final stellar masses are more than ten times higher.

## What each correction does

`python -m papers.separate_corrections` (about 25 minutes) runs all eight combinations and writes `<output root>/corrections/`.

- **Accretion rate** sets the masses: stellar masses rise 25 to 30 times at 10⁷ M⊙ and 12 to 14 times at 10¹⁰ to 10¹¹ M⊙.
- **Delay** sets the burstiness. Correcting it alone, the fraction of delayed 10⁷ M⊙ haloes that lose all their gas between 0.25 Gyr
  and z = 7 falls from about 0.9 to 0.08. With the rate corrected too it is 0.65, mostly before 0.4 Gyr and never after 0.6 Gyr.
- **H(z) units** changes little on its own: up to about a factor of 3 in gas at 10⁷ M⊙.
- Keeping only every 2nd or 4th step of the trees leaves the corrected results unchanged to better than a few per cent.

## Comparison (`as_published` against the arXiv v1 figures)

Agrees: Fig. 1; Fig. 3 in shape, the delayed bursts, and the final stellar masses (140 and 230 M⊙ against about 180 and 210).

Does not agree:

| Quantity (median) | Paper | Here |
|---|---|---|
| peak m_g at 10⁷ M⊙, instantaneous | about 2×10³ | about 6×10³ |
| m_⋆/m_b at z = 10, instantaneous | 0.06 to 0.08 | about 0.02 |
| m_⋆/m_b at z = 5, 10⁹ M⊙, delayed | about 0.03 | 1 (the gas is gone) |

A star formation efficiency of 0.05 in place of the stated 0.015 brings the instantaneous curves close, but not the delayed ones. That
is not used here. The original code is needed to settle it.

## Other notes

- The 5×10¹⁰ M⊙ group of the tree file is empty (all zeros), so Fig. 8 lacks that mass.
- τ_sf = 0.141/(H f_sf); the paper writes 0.15. Time and baryon fraction are Planck18.
- `notebooks/menon_power_2024_all_figures.ipynb` is an earlier attempt; these scripts replace it for the paper's figures.
