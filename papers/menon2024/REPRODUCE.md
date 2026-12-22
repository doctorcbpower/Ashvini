# Menon & Power 2024

*On bursty star formation during cosmological reionisation: how does it influence the baryon mass content of dark matter haloes?*
PASA 41, e049; [arXiv:2405.03211](https://arxiv.org/abs/2405.03211).

**Status: every figure has a script, but the published curves are not reproduced quantitatively.** The code that made them is not in this
repository (its history starts in July 2024, after the paper), and some choices are not stated in the text. See "Comparison" below.

## Run

```bash
python -m papers.menon2024.run                      # about 3 minutes; --model present for the other version
python -m papers.menon2024.plots.all                # all figures; --model present likewise
```

Needs foraois (`ASHVINI_FORAOIS_ROOT`) for the trees. A foraois checkout with uncommitted changes needs `--allow-dirty`.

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
Parameters and experiments are all in `specs/figures.json`.

## The two models

| | accretion rate given to the model | H(z) in the UV suppression |
|---|---|---|
| `as_published` (default) | \|dm_h/dz\|, treated as M⊙/Gyr | km/s/Mpc |
| `present` | dm_h/dt in M⊙/Gyr | 1/Gyr |

The first column of `as_published` is inferred from the published Figure 1, whose rate is about 0.2 m_h at z = 5 and matches this
quantity. The second is what the August 2024 code did (`docs/UV_SUPPRESSION_AUDIT.md`). Both should be checked against the original
code: if the inference holds, the published inflow is several times too low.

## Comparison (`as_published` against the arXiv v1 figures)

Agrees: the halo mass histories (Fig. 1 top) and the size of the Fig. 1 rate; the timing of the UV cut-off; the final stellar mass at
10⁷ M⊙ (about 220 against 180 to 210); the qualitative trends with mass and feedback delay.

Does not agree:

| Quantity (median) | Paper | Here |
|---|---|---|
| m_g at z = 5, 10¹¹ M⊙ | about 4×10⁸ | about 2×10⁹ |
| m_⋆ at z = 5, 10¹¹ M⊙, instantaneous / delayed | 2×10⁷ / 5×10⁶ | 4×10⁷ / 4×10⁷ |
| m_⋆/m_b at z = 5, 10¹¹ M⊙, instantaneous / delayed | 0.05 / 0.009 | 0.018 / 0.018 |
| m_g at 10⁷ M⊙, delayed | repeatedly emptied from 0.14 to 0.87 Gyr | emptied only briefly, early on |

The delayed feedback is the main difference: in the paper it removes much more gas and leaves fewer stars in massive haloes.

## Other departures from the text

- Time and baryon fraction come from Planck18 (the paper quotes slightly different parameters; about 0.6% in Ω_b/Ω_m).
- τ_sf = 0.141/(H f_sf); the paper writes 0.15.
- Tree mass resolution (max of 10⁻⁵ M₀ and 300 M⊙) and the number of ln a samples (100) are not in the paper.
- foraois warns that `pk_kmax` is too small for 1% accuracy in σ(M) at the finest resolutions.
- Fig. 8 uses the halo masses the published figure plots (1 and 5 per decade), not the linear spacing the text describes.

`notebooks/menon_power_2024_all_figures.ipynb` is an earlier attempt; these scripts replace it for the paper's figures.
