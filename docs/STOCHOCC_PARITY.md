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

## Other presets (eps_fb = 0.5, 16 histories, 100 realisations per cell and code, own seeds for every cell, OzSTAR: `scripts/stochocc_parity/ozstar/`)

Mean over the histories of Delta(Ashvini) - Delta(stochocc), in percentage points, with its standard error, with and without history 4018 (the gate
knife edge described above, an outlier in every row).

| preset | smooth control A/S | median Delta stochocc | median Delta Ashvini | mean difference, all 16 | without 4018 |
|---|---|---|---|---|---|
| `main_Z014` (lifetimes at Z = 0.014) | 0.9967-1.0007 | 6.96% | 7.00% | +0.07 +- 0.23 | +0.17 +- 0.24 |
| `scan_kroupa` | 0.9944-1.0008 | 7.30% | 7.95% | +0.15 +- 0.21 | +0.22 +- 0.22 |
| `scan_chabrier` | 0.9943-1.0008 | 7.07% | 7.99% | +0.05 +- 0.21 | +0.14 +- 0.22 |
| `scan_salp_nuK` (coupling x 1.5) | 0.9997-1.0007 | 9.94% | 10.36% | +0.01 +- 0.26 | +0.10 +- 0.28 |
| `scan_wind0.5` (wind travel time) | 0.9998-1.0015 except 4018 (1.04) | 0.04% | 0.06% | -0.40 +- 0.08 | +0.04 +- 0.07 |
| `scan_wind2.0` | 0.9982-1.0005 except 4018 (1.02) | 0.05% | 0.02% | -0.12 +- 0.03 | -0.01 +- 0.02 |
| `scan_rei8` (reionisation at z = 8, gas suppressed) | 0.9995-1.0044 | 30.05% | 30.63% | -1.1 +- 1.1 | -0.9 +- 1.2 |
| `scan_rei6` | 1.0000-1.0007 | 9.83% | 10.21% | +0.24 +- 0.59 | +0.41 +- 0.63 |

Every preset agrees within the sampling error once 4018 is set aside. (In the wind rows the delay removes the offset in both codes, so the spread is tiny and
a z-score is meaningless: the differences are 0.04 and -0.01 points.) The two cells that differ are 4018's: its Delta is 1-2 points low in most rows, 7 points
low at wind 0.5 and 4.4 points low at `scan_rei8`.

A first pass on this run was invalid: a bug in `ashvini_side.py` left every Ashvini cell on the same 100 seeds, and it showed as a 5-point gap in `scan_rei8`.
It was fixed (commit c441873) and the Ashvini side rerun; the numbers above are from the rerun.

Supply of gas under reionisation: Ashvini evaluates the suppression at the start of each substep, as stochocc's default rule does, and the stored
paper results (P1) reproduce bit for bit with that rule (`STOCHOCC_ACC` unset). Both codes also have a partition-independent alternative that reads the supply
from one cumulative table with the suppression at each interval's midpoint (Ashvini: `integrated_supply=True`, stochocc: `STOCHOCC_ACC=1`). Ashvini's
table follows stochocc's to 1% in cumulative supply, but the two do not give the same smooth controls (0.95-0.99): stochocc's 40000-interval table
starts before the threshold crossing and smears the merger step at the crossing across a coarse interval, so for history 4015 it supplies 17171 Msun
where its own table integrates to 9711. The paper does not use this rule, so it is left off in Ashvini by default.

Not run: `main_texp`, `clipoff`, `linear` and `kscale` (no Ashvini equivalent), the H2 mass gate, metals, momentum closure, top-heavy IMF and the
coupling variants of the panel runs.

## Not covered

Other presets (reionisation, the H2 gate, metals, momentum closure, top-heavy IMF, coupling variants) were not compared. The cosmology
is not matched (Ashvini's events use Planck18), only the threshold is. Ashvini's grid integrator is not part of this comparison.
