# Which feedback reproduces the stellar-to-halo mass relation?

Trials against Moster, Naab & White (2018). None of these prescriptions is part of the default model: they are processes put into
the grid integrator's chain (`ashvini/components/disc_winds.py`, `preventive.py`, `gas_cycle.py`; physics in `processes/feedback.py`
and `processes/cooling.py`).

```
python -m papers.kravtsov2022.run --foraois-config /path/to/planck2018_camb.yml      # first: the smaller set of trees
python -m studies.feedback.trials all                                                 # or one of the studies below
python -m studies.feedback.plot mach "fiducial + mach 0.1 slope 4"
python -m studies.feedback.ladder all
```

Outputs go to `$ASHVINI_OUTPUT_DIR/feedback_testing` (default `~/Currentwork/Ashvini`). Trees made with foraois' numba sampler are not
guaranteed to come out the same from the same seed, so the cached trees in `feedback_testing/trees` are the ones behind the numbers.

## trials.py: on the Kravtsov & Manwadkar set-up

Slope is d log M* / d log M_h at z = 0.1 over 10^10.5 - 10^11.5 Msun; Moster's is 2.67. The fiducial model gives 1.70 on these trees.

| Study | What it varies | Result |
|---|---|---|
| `scaling` | wind exponent, normalisation and offset | exponent 0.6-0.7 gives 2.4-2.5, matching at z = 0.1 only; 2-5 times low at z >= 1 and needs more than the supernova energy below 10^10.3 Msun |
| `surface_density` | loading set by disc surface density and metallicity | best only where the energy limit sets it everywhere |
| `cutoff` | the inflow cut-off above 4e11 Msun | accounts for part of the shortfall of massive haloes, mostly at z = 0.1 |
| `switching` | momentum driving rolling over to energy driving | 1.3 - 1.6: the two differ by one power of v_esc only |
| `prevention` | a hot wind holding back the infall, fixed coupling | lowers stellar mass, hardly steepens: regulated star formation cancels the halo mass dependence |
| `mach` | coupling rising as v_c^-2 or v_c^-4 | up to 2.07; closest match of all, but the law is chosen, not derived |
| `cooling` | coupling from the cooling of the shocked gas | 1.5 - 1.6: cooling is fastest in small haloes, the wrong trend |

## escape.py: escape of supernova energy through low-column channels

A read-only diagnostic (`ashvini/components/escape.py`; physics in `processes/escape.py`). A remnant sweeps a column N_crit = n R_cool
before it radiates. f_esc is the fraction of directions out of the disc with a lower column, for a lognormal of width s set by the Mach
number. The loading would be (1 - f_esc) eta_momentum + f_esc eta_energy. It is not coupled to the model.

```
python -m studies.feedback.escape
```

Predictions for two isolated discs, recorded on 2026-12-23 before any disc was simulated:

| | z = 4, M_h = 10^8.6 | z = 0, M_h = 10^10 |
|---|---|---|
| gas mass (Msun), metallicity (Zsun) | 6.4e6, 0.05 | 1.1e8, 0.13 |
| half-mass radius (kpc), half-height (pc) | 0.19, 98 | 1.9, 610 |
| mean n_H (cm^-3) | 4.4 | 0.12 |
| column N, N_crit from the midplane (cm^-2) | 1.3e21, 2.5e20 | 2.3e20, 2.7e19 |
| f_esc, warm gas (Mach 1.7, b 0.5, s 0.44): **fiducial** | 2e-4 | 2e-6 |
| f_esc, cold gas (Mach 17, b 0.5, s 1.07) | 0.16 | 0.07 |
| f_esc, cold gas, b = 1/3 to 1 (s 0.82 to 1.51) | 0.05 to 0.36 | 0.015 to 0.26 |
| f_esc at s = 0.5, 1.0, 1.5, 2.0 | 0.001, 0.12, 0.36, 0.57 | 3e-5, 0.05, 0.25, 0.47 |

A simulated disc will not have exactly this column, thickness or Mach number. The test is f_esc at the N_crit / N and s measured in it,
with s not adjusted: f_esc is the normal cumulative distribution of (ln(N_crit / N) + s^2 / 2) / s.

The cooling radius and column variance formulae were written from memory and have not been checked against their papers.

## Bubble, reservoir, low-mass and photoionisation studies

Each script's docstring gives its assumptions and what it needs to have been run first. All are trial physics, not part of the model.
Run with `python -m studies.feedback.<name>`.

| scripts | what |
|---|---|
| `shell`, `blast`, `spread` | radius and velocity of the swept-up shell in an isothermal halo (King 2005 applied to stars) |
| `histories`, `bursts` | the shell evaluated along halo histories, without changing the run |
| `coupled`, `accumulate`, `blocking`, `molecular`, `loading` | the bubble coupled to the grid integrator, and variants |
| `reservoir`, `heating` | a gas reservoir with the bubble, and its heating by outflows |
| `envelope`, `widen` | the range of model predictions against Moster et al. and Behroozi et al. |
| `lowmass`, `lowermass` | 10^6 to 10^10 Msun on the grid integrator, with cooling gates and UV suppression |
| `photo` | photoionisation by young stars, grid integrator |
| `photo_events` | the same with sampled stars and its smooth control, event integrator |
| `occupation`, `reion_range`, `metals` | occupation and occupied stellar mass, reionisation redshift, stellar metallicity |
| `patchy` | a spread of reionisation redshifts, mixing the `reion_range` runs |
| `lw`, `streaming` | a Lyman-Werner background and streaming velocity in place of the fixed H2 gate, and a spread of velocities |
| `calib` | the runs of `photo_events` on the halo histories of an Arepo-Solas box, compared at z = 7, with metals |
| `sweep`, `ozstar/` | a Latin hypercube over coupling, efficiency, z_reion, metals and H2 mass, with job files for OzSTAR |
| `threshold` | the z = 7 haloes with the disc surface density threshold on, at two feedback strengths |
| `detection` | occupation at detection limits and scatter in stellar mass, from the saved sweep runs |
| `dorcha_orbits` | orbit file with infall times for any z = 0 host of a SubFind tree, made with AnalysisTools |
| `dorcha`, `dorcha_sweep` | the DORCHA satellites with their own histories and infall times (`dorcha hosts` for several runs, `dorcha grumpy` for them with the GRUMPY settings, `dorcha tides` for stripping and disc disruption, `dorcha light` for FSPS V magnitudes, `dorcha survey` for survey detection limits), and a sweep of them with central galaxies |
| `cooling_test` | whether supernova-heated gas cools inside the disc, along baseline histories; a record only |
| `robust` | time step, supply and random seed tests, and the sweep with a Lyman-Werner background |
| `satellites` | occupation against peak mass with halo growth stopped at infall, beside the Milky Way satellite limit |
| `slope` | the slope predicted from the mass-loading formula against the `trials` runs, and the bubble runs against energy driving |
| `turnover` | whether the Bower et al. (2017) buoyancy and black hole components turn the relation over without the imposed cut-off |

Limits to keep in mind:

- The King energy equation in `shell` is as recalled and has not been checked against the paper.
- `photo` uses a fitted stellar lifetime, max(3, 1e4 m^-2.5) Myr; `photo_events` uses Ashvini's lifetimes.
- The photon rate is a blackbody estimate, good to a factor of about 2.
- The results saved for `photo` and `photo_events` predate the move to `ashvini.constants` (test runs moved by at most 0.04%).
- The Lyman-Werner background fit in `lw` was read only in summary form and has not been checked against its paper.
- The simulation yield and returned fraction in `calib` come from a star feedback table assumed to be the one the run used.

## ladder.py: a simple model, one process at a time

On trees to 10^14 Msun, at z = 0 and 2. A disc star formation law and the return of ejected gas give a peak in M*/M_h and a hot-halo
cut-off trims above it; the slope below the peak stays too shallow. Two gas zones did better than one in slope and peak; the crude
three-zone version (an outer disc with a free timescale) did not improve on two.

## Limits

Isolated main-progenitor haloes only, no mergers. Values were chosen on coarse grids by eye, not fitted. Moster's relation is constrained
above about 10^10.5 Msun at low redshift.
