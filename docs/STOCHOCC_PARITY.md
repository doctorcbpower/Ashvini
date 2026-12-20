# Ashvini's event integrator against Stochastic_Occupation

Question: does `run_events` (Ashvini) give what the engine of Stochastic_Occupation (stochocc) gives, on the halo histories and settings
of the discreteness paper? Compared: the final stellar mass of the smooth control, and the offset
Delta = <M_star, stochastic> / M_star, smooth - 1, for the 16 histories of the atomic-gate production set (preset `main`).

How: `scripts/stochocc_parity/dump_histories.py` (run in stochocc's environment) writes each history from its threshold crossing to z = 5.
`scripts/stochocc_parity/compare_cells.py` runs Ashvini on it with the settings that mean the same: Salpeter 8-100 Msun, Georgy+13
lifetimes at Z = 0.002, energy closure with eps_fb, a 1e4 K threshold for star formation, f_b = 0.157, initial gas f_b M_h at the crossing, and
eps_ff = 0.05 expressed in Ashvini's free-fall time (0.05 x 0.141 / 0.2047). The stochocc results are the stored `results/P1_main_s*.json`,
which a rerun through `driver/` reproduces bit for bit (96 of 96 cells).

## Result

1. **Toy minihalo, both closures** (`tests/test_stochocc_agreement.py`, needs the lifetime tables via `DATA_DIR`): 200 realisations per code
   agree on stars formed and gas removed within four standard errors, and on the scatter within 35 per cent. 7 passed.
2. **Real histories, smooth control**: Ashvini / stochocc final stellar mass = 0.9998 to 1.0006 on all 16 histories at eps_fb = 0.5, with the
   threshold matched (below). At 0.1, 0.3, 0.5 and 1.0 over 64 cells: within 0.1 per cent except one cell (0.7 per cent).
3. **Per-explosion statistics** (4000 and 4002 at eps_fb 0.5, 4000 at 0.1): gas-limited fraction 0.692 / 0.690, 0.670 / 0.667, 0.196 / 0.194
   (stochocc / Ashvini); energy-use efficiency 0.348 / 0.353, 0.358 / 0.366, 0.819 / 0.822; same number of explosions per star formed.
4. **Delta, independent seeds** (eps_fb = 0.5, 200 realisations each, fresh seeds in both codes): median over the 16 histories 7.51 per cent
   (stochocc) and 7.71 per cent (Ashvini); mean difference -0.29 +- 0.17 points. Per history the differences are within about one standard
   error, with one exception (below).

## What was found on the way

* **The threshold is a knife edge for histories selected at the crossing.** The paper starts each history where T_vir first reaches 1e4 K.
  After that T_vir can fall by only a few kelvin, so star formation stops again within a few Myr, and when it stops depends on T_vir at the
  0.06 per cent level. The two codes' T_vir differ by that much (cosmology: Planck18 against Omega_m = 0.312; physical constants). Without
  matching, history 4018's smooth control differs by +23 per cent (eps_fb 0.3) and -6.5 per cent (0.1). Scaling the threshold by the ratio of
  the two T_vir at the crossing (`--match`) brings both to 1 per cent. The same sensitivity is in the paper's own setup.
* **History 4018 still differs in Delta** after matching (-2.3 points, about four standard errors): the gate opens and closes repeatedly
  along that history and a single ratio does not match it everywhere. Not resolved.
* **The stored Delta values depend on the 50 baryon seeds.** Every cell of the production set uses the same seeds (8000-8049), so the
  16 histories share one noise realisation. With 300 fresh seeds stochocc gives 7.06, 2.06, 3.34, 8.65 per cent for 4000-4003 at eps_fb = 0.5,
  against 8.10, 2.58, 5.04, 10.24 per cent stored. Against the stored values Ashvini's median Delta is 1.5 to 2.5 points low at every coupling;
  against fresh seeds that offset disappears. Errors on the paper's Delta should not treat the histories as independent.
* **Node spacing does not matter** (0.05-2.7 Myr tested): the event integrator interpolates the history and takes its own substeps.

## Other presets (eps_fb = 0.5, 16 histories; to be refilled)

A first pass on OzSTAR (`scripts/stochocc_parity/ozstar/`) is **withdrawn**. A bug in `ashvini_side.py` left every Ashvini cell on the same
100 seeds (the per-cell offset was defined but not used), so the 16 histories and all presets shared one noise realisation, the artefact described
above. The stochocc side used its own seed for every cell and is valid. The smooth controls are unaffected and agree as reported (1e-3 for the
IMF, lifetime, coupling and wind presets).

What is established about reionisation without the faulty run: with seeds that differ between cells, four reionised cells (`scan_rei8`, 100
realisations each) give Delta 40.7, 34.6, 8.9 and 41.0% in Ashvini against 42.0, 37.0, 9.2 and 36.1% stored for stochocc, and 300 realisations of
each code on four cells agree to within the sampling error. Gas budgets (stars + gas + ejected) of the stochastic runs match their controls to 3e-4 in
both codes. The 5-point gap reported earlier for `scan_rei8` was the shared seeds. Separately, Ashvini's supply rule is the original
start-of-substep one (smooth controls agree with stochocc's original rule to 1e-3 and with its corrected rule `STOCHOCC_ACC=1` only to 0.90-0.998);
the paper's final results use the corrected rule, so Ashvini needs it before it can reproduce them.

The per-preset table will be refilled after the Ashvini side is rerun.

Not run: `main_texp`, `clipoff`, `linear` and `kscale` (no Ashvini equivalent), the H2 mass gate, metals, momentum closure, top-heavy IMF and the
coupling variants of the panel runs.

## Not covered

Other presets (reionisation, the H2 gate, metals, momentum closure, top-heavy IMF, coupling variants) were not compared. The cosmology
is not matched (Ashvini's events use Planck18), only the threshold is. Ashvini's grid integrator is not part of this comparison.
