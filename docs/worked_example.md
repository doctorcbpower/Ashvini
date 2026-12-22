# Worked example: one halo, by hand

## 1. Purpose and scope

This document is not an API guide and not an architecture overview. It is a
calculation-level trace of exactly what the code computes, for one concrete
halo, so that a reader can follow the model with a calculator rather than by
reading source. Every number below was obtained by running the current code
(`ashvini.main.run1`, `ashvini.main.run_forest`, and their constituent
functions directly) against a real, fixed merger history -- nothing here is
invented to make the example neat.

Four annotations are used throughout for anything non-obvious:

- **CODE** -- what the current implementation actually does.
- **PHYSICS** -- the physical interpretation of that operation.
- **ASSUMPTION** -- a modelling choice embedded in the code, not derivable
  from first principles.
- **UNKNOWN** -- something this document could not establish from the code
  or configuration alone.

Anything that looks physically questionable is flagged as **Potential issue
-- needs human review** rather than corrected. This document does not change
model behaviour.

## 2. The canonical example

**Halo 0, mass bin `1e10`, from `tests/fixtures/merger_trees_fixture.h5`**
(a real, downsampled merger tree: 5 haloes x 301 redshift steps, z=25 to
z=5), run through `ashvini.main.run1()` with the repository's fiducial
`run_params.yaml`. This is the same fixture and halo already used as a
regression baseline by `tests/test_run1.py::REFERENCE_FINAL_VALUES` --
reusing it means every number in this document is cross-checkable against
an existing test, rather than a parallel, one-off demonstration.

Reproduction:

```python
from ashvini import utils
from ashvini.main import run1

halo_masses, halo_mass_rates, redshift = utils.read_trees(
    "tests/fixtures/merger_trees_fixture.h5", mass_bin=1e10
)
result = run1(halo_masses[0], halo_mass_rates[0], redshift)
```

No randomness is involved anywhere in this pipeline once the tree is fixed
(**CODE**: `run1`/`run_forest` are deterministic ODE integrators; the only
stochastic step in the whole Ashvini chain is upstream tree *generation* via
`pymctrees`, not used here since `tests/fixtures/...` is a pre-built file).

Two steps are used as worked examples:

- **Step 0->1** (z=25.0 -> z=24.9333): the halo's very first step -- shows
  baryon accretion, the star-formation ODE, and (as it turns out) black-hole
  seeding, all starting from an empty gas reservoir.
- **Step 269->270** (z=7.0661 -> z=6.9994): the halo has grown to
  `M_halo ~ 3.9e9 Msun`, close enough to the reionisation redshift
  (`z_rei=7`) that UV suppression is doing real work.

## 3. Execution order

```
halo mass, halo mass rate (given, from the tree)  [step j-1]
    |
    v
BH seeding check  (uses halo mass, redshift, gas metallicity, all at j-1)
    |
    v
BH growth this step (gas-supply-limited, Eddington-capped)
    |
    v
baryon accretion rate = (Omega_b/Omega_m) * halo_mass_rate * UV_suppression(z, M_halo, Mdot_halo)
    |
    v
gas reservoir ODE:  + accretion, - star formation, - SN wind (delayed), - BH accretion, - AGN wind
    |
    v
gas metals ODE:  + IGM-enriched accretion, - metals removed by SF, + delayed SN yield, - SN wind metals
    |
    v
stars mass / stars metals:  pure quadrature over freefall time, from the *previous* step's gas
    |
    v
dust reservoir ODE:  + delayed SN dust yield, - SN-driven destruction, - wind loss
    |
    v
updated state  [step j]  ->  SFR recomputed from the *clamped* (non-negative) gas mass
```

**CODE**: BH seeding/growth and the AGN-wind term are computed *before* the
gas-mass ODE every step, because the gas ODE needs this step's BH accretion
rate and AGN wind rate as inputs (`ashvini/main.py`, `run_forest`). Metals
and dust are not a post-processing pass -- their ODEs are solved in the same
per-step loop, using the same frozen (previous-step or step-midpoint)
coefficients as the gas-mass ODE.

**ASSUMPTION**: coefficients that vary with redshift within a step
(`B_sf`, mass-loading `ML`) are frozen at the step's midpoint redshift, not
integrated continuously -- this is what makes the closed-form
(`_linear_ode_step`) update possible instead of a numerical ODE solver.
`tests/test_run1.py::test_vectorized_matches_scalar_reference` cross-checks
this approximation against the slower, continuously-integrated
`run1_scalar()` reference and requires agreement to ~2%.

## 4. Worked calculation #1: z=25.0 -> z=24.9333 (seeding, first accretion)

Inputs from the tree, at the start of the step (physical Msun,
Msun/Gyr):

```
M_halo   = 2.9325492e7
Mdot_halo = 6.8697595e6
z        = 25.0
```

**Cosmic time** (`ashvini.utils.time_at_z`, Planck18):

```
t(z=25.0000) = 0.129061 Gyr
t(z=24.9333) = 0.129562 Gyr
dt           = 0.0005010 Gyr
z_mid        = z( 0.5*(t0+t1) ) = 24.9666
```

### 4.1 Black-hole seeding

`black_hole_pznk11.seeding_mask_and_mass` is evaluated using the
*previous* step's halo mass, redshift, and gas metallicity (gas has not
formed yet, so `Z_gas_prev = 0`):

```
pop3 channel:  z_min=15, M_halo_min=1e6, Z_gas_max=1e-4, M_seed=100

  z(25.0)      >= z_min(15)        -> True
  M_halo(2.93e7) >= M_halo_min(1e6) -> True
  Z_gas(0)     <= Z_gas_max(1e-4)  -> True

  => triggered, seed_mass = 100.0 Msun
```

**Potential issue -- needs human review** (`ashvini/components/black_hole_pznk11.py`,
`seeding_mask_and_mass`, and its fiducial thresholds in `run_params.yaml`):
for *any* halo whose earliest resolved redshift is >= 15 and mass >= 1e6
Msun -- true of essentially every halo in a mass_bin=1e10 forest -- the
pop3 channel triggers on the very first resolved step, because the gas
metallicity threshold (`Z_gas <= 1e-4`) is trivially satisfied before any
gas has accreted (`Z_gas_prev = 0` by construction). Whether "seed
immediately at first resolution" is the intended behaviour for this
channel, or an artefact of evaluating the metallicity gate before any gas
exists, is not something this document resolves -- flagged for review, not
corrected. **UNKNOWN**: whether other haloes in the fixture, or at other
mass bins, seed via a different channel or at a later step; not checked
here.

### 4.2 Black-hole growth this step

Gas mass is still 0 at the start of the step, so the gas-supply-limited
growth term is 0:

```
A_bh = (e_bh / t_ff(z_mid)) * M_gas_prev = (0.001 / 0.027516) * 0 = 0

closed-form step (ashvini.main._bh_growth_step), A_bh=0:
  M_BH[step1] = M_BH_seed + A_bh*dt = 100.0 + 0 = 100.0 Msun

agn_growth_rate = (100.0 - 100.0) / dt = 0
agn_wind = eta_agn * agn_growth_rate = 0.5 * 0 = 0
```

**PHYSICS**: a freshly seeded BH with no gas around it yet cannot grow or
drive a wind in the same step it was seeded -- both are correctly 0 here,
not because of any special-casing, just because `M_gas_prev = 0`.

### 4.3 Baryon accretion

```
UV suppression at (z=25, M=2.93e7): M_c(z=25; z_rei=7, gamma=15) underflows
  to 0 (z >> z_rei), so mu_c = M_halo/M_c -> infinity, and
  s(mu_c, omega=2) -> 1.0  (no suppression this far from reionisation)

A_acc = (Omega_b/Omega_m) * Mdot_halo * suppression
      = (0.04897/0.30966) * 6.8697595e6 * 1.0
      = 0.158141 * 6.8697595e6
      = 1.086392e6  Msun/Gyr
```

### 4.4 Gas reservoir ODE

`feedback_type = "no"` this step: fewer than `t_d = 0.015 Gyr` of cosmic
time have elapsed since the start of the run (only 0.0005 Gyr has), so
there is no delayed-feedback history yet (**CODE**:
`main._delay_lookback_index` returns -1 here). No SN wind, no BH
accretion or AGN wind (both 0, section 4.2) enter this step:

```
dM_gas/dt = A_acc - B_sf*M_gas          (affine ODE: forcing=A_acc, decay=B_sf)

B_sf = e_ff / t_ff(z_mid) = 0.015 / 0.027516 = 0.545132 /Gyr

M_gas(dt) = M_gas0*exp(-B_sf*dt) + A_acc*(1 - exp(-B_sf*dt))/B_sf
          = 0 + 1.086392e6 * (1 - exp(-0.545132*0.0005010)) / 0.545132
          = 544.26 Msun
```

(the code's exact float32 pipeline gives `544.2611974` -- see the
precision note in section 11; a float64 hand recomputation from the same
inputs lands within ~0.02%.)

### 4.5 Gas metals ODE

Same closed form; forcing is the IGM-enriched accretion only (no wind
term, since `feedback_type="no"`):

```
forcing = Z_IGM * A_acc = 1e-3 * 1.086392e6 = 1086.39
decay   = B_sf = 0.545132 /Gyr        (no wind-loss decay term this step)

gas_metals(dt) = 0 + 1086.39*(1 - exp(-0.545132*0.0005010))/0.545132
               ~= 0.5443 Msun
```

(code: `0.54433558`.)

### 4.6 Stars mass and stars metals

```
stars_mass[step1] = stars_mass[step0] + M_gas_prev * e_ff * I_0
                   = 0 + 0 * e_ff * I_0
                   = 0
```

**PHYSICS**: the star-formation quadrature uses the gas mass at the
*start* of the step, not the gas just accreted within it -- so a halo with
no gas at the start of a step forms no stars in that step even though gas
appears by its end. `stars_metals` is 0 for the same reason (it scales
with `gas_metals[step0] = 0`).

### 4.7 Dust reservoir

No delayed-feedback history yet, so `past_sfr = past_stars_mass = 0`:

```
dust_forcing = Y_d*past_sfr - M_swept*SNe_rate*dust_loading = 0
dust_decay   = 0
dust_mass[step1] = 0
```

### 4.8 State after step 1 (verified by direct execution)

| quantity | value |
| --- | --- |
| gas_mass | 544.26 Msun |
| stars_mass | 0 |
| gas_metals | 0.5443 Msun |
| stars_metals | 0 |
| dust_mass | 0 |
| bh_mass | 100.0 Msun |
| sfr | 296.12 Msun/Gyr |

## 5. Worked calculation #2: z=7.0661 -> z=6.9994 (UV suppression)

```
M_halo   = 3.8017874e9 Msun
Mdot_halo = 1.1536088e9 Msun/Gyr
```

### 5.1 Equilibrium prescription (shared `ashvini.processes.reionization`)

```
beta(z_rei=7, gamma=15)          = 6.498426
c_omega(omega=2)                 = 0.587401
M_c(z=6.9994; z_rei=7, gamma=15) = 9.29e6 Msun      (collapses steeply right at z_rei)
mu_c = M_halo / M_c = 3.8018e9 / 9.29e6 = 417.8
s(mu_c=417.8, omega=2) = (1 + 0.587401*417.8^-2)^(-3/2) ~= 1.0000
```

**PHYSICS**: this halo is ~400x more massive than the characteristic
filtering mass at this redshift, so the *equilibrium* suppression factor
alone is negligible (~1.0000) -- by this prescription's own physics, the
halo is far too massive to be affected by reionisation at this step.

### 5.2 Ashvini's additional rate-dependent correction

This part is **not** in the shared equilibrium module -- it is
Ashvini-specific, living only in `ashvini/components/reionization.py`:

```
X(z,M) = 3*c_omega*(M_c/M)^omega / (1 + c_omega*(M_c/M)^omega) = 1.018e-5
epsilon(z=6.9994)                                              = 0.3114
H(z=6.9994)  [Planck15]                                        = 854.6 km/s/Mpc
ratio_term = 2*epsilon*M_halo*X*(1+z)*H(z) / Mdot_halo         = 0.1428

uv_suppression = s(mu_c,omega)*(1+X) - ratio_term
               = 1.0*(1.0000102) - 0.1428
               = 0.8572
```

(code: `0.8572`.)

```
f_ret = 0.8572   ->   ~14% of the naive baryon supply is removed at this
step -- entirely by the rate-dependent correction, not by the equilibrium
filtering-mass mechanism, whose own factor is 1.0000 at this mass.
```

### 5.3 Where this enters the baryon budget

```
A_acc(UV enabled)  = (Omega_b/Omega_m) * Mdot_halo * 0.8572 = 1.5644e8 Msun/Gyr
A_acc(UV disabled) = (Omega_b/Omega_m) * Mdot_halo * 1.0    = 1.8248e8 Msun/Gyr
```

This is the exact same `A_acc` term traced in section 4.3/4.4 above -- UV
suppression is not a separate stage, it is one multiplicative factor
inside `components.inflow.gas_inflow_rate`, which then flows into the same
gas-mass ODE (section 4.4).

### 5.4 Potential issue -- needs human review

Continuing this halo's history past z~6.5 (still with the fiducial
UV_background enabled), the rate-dependent correction dominates
increasingly:

| z | mu_c | ratio_term | uv_suppression |
| --- | --- | --- | --- |
| 6.999 | 417.8 | 0.14 | 0.857 |
| 6.333 | 54.6 | 14.08 | 0.000 |
| 5.666 | 39.2 | 17.20 | 0.000 |
| 5.333 | 32.9 | 19.51 | 0.000 |
| 5.000 | 28.2 | 22.05 | 0.000 |

`mu_c` stays 30-55 at every one of these steps -- i.e. by the equilibrium
prescription alone, this halo is always 30-55x too massive to be
suppressed. Yet `uv_suppression` is floored at exactly 0.0 by
`np.maximum(suppressed, 0.0)` (`ashvini/components/reionization.py`, `uv_suppression`)
for every step below z~6.5 in this example: **all** baryon accretion is
cut off for this halo from z~6.5 onward, produced entirely by the
rate-dependent correction term, not by the physical UV-filtering-mass
mechanism it augments. This matches a pre-existing, already-disclosed
finding (`ashvini/processes/reionization.py`'s own module docstring notes
"its own audit found the rate-dependent form behaves problematically at
low mass") -- this section gives it one concrete numerical instance from
this halo's actual history. Not corrected here.

## 6. Model variants

### 6.1 What each variant switches

| Component | A | B | C | D | E |
| --- | -: | -: | -: | -: | -: |
| halo assembly (external, given) | Y | Y | Y | Y | Y |
| baryon accretion | Y | Y | Y | Y | Y |
| star formation | Y | Y | Y | Y | Y |
| stellar (SN) feedback | | Y | Y | Y | Y |
| metals | Y (always) | Y (always) | Y (always) | Y (always) | Y (always) |
| dust | Y (always) | Y (always) | Y (always) | Y (always) | Y (always) |
| BH seeding | | | Y | Y | Y |
| BH growth | | | Y | Y | Y |
| BH accretion as gas-mass sink | | | Y | Y | Y |
| AGN wind feedback | | | | Y | Y |
| UV/reionisation suppression | | | | | Y |

**Correction to a naively "clean" A/B split**: the code has no flag that
turns BH seeding/growth off structurally -- `run_forest()` always computes
`seeding_mask_and_mass`/BH growth/AGN terms unconditionally every step.
Variants A-D below approximate "off" via `ashvini.interface.configure.set_params`
(`bh_enabled=False` disables every seeding channel, so `bh_mass` stays
identically 0 and the AGN terms it would otherwise produce become 0 too --
mathematically equivalent to "off", implemented as a parameter override,
not a missing code path). **Metals and dust have no disable switch at
all** -- confirmed by inspection of `main.py`'s loop, `evolve_gas_metals`/
`update_dust_reservoir` are called unconditionally every step, so even
variant A produces nonzero metal and dust output. This is documented here
rather than silently hidden from the "stripped-down" variant.

### 6.2 Final-state values, halo 0, full run (z=25 -> z=5)

Each variant below is the *entire* 301-step history for the same halo,
run to completion, with `ashvini.interface.configure.set_params` toggling
`sn_type` ("no" vs. "delayed"), `bh_enabled`, `eta_agn`, and
`uv_background` as shown. Variant E is the unmodified fiducial
configuration and matches `tests/test_run1.py::REFERENCE_FINAL_VALUES`
exactly (cross-checked directly).

| quantity (final step, z=5) | A | B | C | D | E |
| --- | -: | -: | -: | -: | -: |
| gas_mass (Msun) | 1.558e8 | 1.059e8 | 1.059e8 | 1.059e8 | 1.677e7 |
| stars_mass (Msun) | 3.569e6 | 2.452e6 | 2.452e6 | 2.452e6 | 1.329e6 |
| gas_metals (Msun) | 1.558e5 | 2.053e5 | 2.053e5 | 2.053e5 | 6.100e4 |
| stars_metals (Msun) | 3569 | 4452 | 4452 | 4452 | 2858 |
| dust_mass (Msun) | 9873 | 6765 | 6765 | 6765 | 3009 |
| bh_mass (Msun) | 0 | 0 | 998.493 | 998.493 | 998.493 |
| sfr (Msun/Gyr) | 9.454e6 | 6.428e6 | 6.428e6 | 6.428e6 | 1.018e6 |

Configuration used for each column:

```
A: sn_type="no",      bh_enabled=False, eta_agn=n/a, uv_background=False
B: sn_type="delayed", bh_enabled=False, eta_agn=n/a, uv_background=False
C: sn_type="delayed", bh_enabled=True,  eta_agn=0.0, uv_background=False
D: sn_type="delayed", bh_enabled=True,  eta_agn=0.5, uv_background=False
E: sn_type="delayed", bh_enabled=True,  eta_agn=0.5, uv_background=True   (fiducial)
```

Observations directly supported by these numbers (not further
interpretation beyond what the numbers show):

- **A -> B** (adding SN feedback): gas mass drops by ~32% and SFR by
  ~32% at z=5 -- the wind term is depleting the reservoir that would
  otherwise form stars, as expected of a mass-loaded wind competing with
  star formation for the same gas.
- **B -> C** (adding BH seeding/growth, no wind): gas/stars/sfr are
  visually unchanged to 4 significant figures -- BH accretion draws down
  gas mass too (section 4.2's `bh_accretion_rate` sink), but this BH's
  final mass (998.5 Msun) is tiny next to the ~1e8 Msun gas reservoir, so
  the effect is present but small for this halo.
- **C -> D** (adding the AGN wind, `eta_agn=0.5`): again a small but
  present shift (gas_mass drops by a further ~281 Msun, `bh_mass` by
  ~0.0002 Msun) -- consistent with the AGN wind being proportional to
  this BH's small accretion rate.
- **D -> E** (enabling UV suppression): by far the largest change of any
  step in this table -- gas mass drops by ~84%, SFR by ~84%. This is the
  numerical consequence of the rate-dependent suppression floor described
  in section 5.4: for most of this halo's history below z~6.5, baryon
  accretion is cut to exactly 0.

## 7. Metals and dust, in detail

Metals and dust are not a post-processing footnote -- their ODEs are
solved inside the same per-step loop as gas mass, using the same frozen
coefficients, and (section 6.1) cannot currently be switched off.

**Where metals are produced** (`ashvini/main.py`'s gas-metals update,
mirroring `ashvini/reference/solve_ivp.py::evolve_gas_metals`): two source terms,
(1) `Z_IGM * A_acc` -- freshly accreted gas carries the fixed IGM
metallicity (`Z_IGM=1e-3`, `run_params.yaml`), and (2) `Z_yield * wind_sfr`
-- gas returned by the delayed SN wind carries a fixed yield
(`Z_yield=0.06`). **ASSUMPTION**: both are constant yields, not a
mass/metallicity-dependent stellar yield table -- this is a fixed-yield
approximation, not a stellar population synthesis calculation.

**How metals enter stars**: `stars_metals` accumulates by the same
quadrature as `stars_mass`, scaled by the *gas* metal fraction at the
start of the step (`gas_metals[j-1] * e_ff * I_j`) -- i.e. stars are
assumed to form with exactly the metallicity of the gas they form from,
at the instant of formation.

**How feedback affects metal transport**: the gas-metals decay term
(`ML * wind_sfr / M_gas`, i.e. metals leave the ISM in direct proportion
to how much *mass* the wind removes) is the same mass-loading factor
`ML` used for the plain gas-mass wind loss -- metals are carried out of
the gas reservoir at the ambient gas metal fraction, not preferentially
enriched or depleted in the wind.

**Where dust is produced**: `ashvini/reference/solve_ivp.py::update_dust_reservoir`
(mirrored in `main.py`'s vectorised loop) -- growth term `Y_d * past_sfr`
(`Y_d=0.004`, `run_params.yaml`), i.e. dust production tracks the
*delayed* SFR history (the same `t_d`-lagged lookup used for SN feedback),
not the instantaneous one.

**Whether dust depends on the metal reservoir**: **not directly** --
`update_dust_reservoir`'s arguments are `gas_mass`, `halo_mass`,
`past_sfr`, `past_stars_mass`, `stellar_metallicity`; it does not take
`gas_metals` at all. Dust production/destruction depend on the SFR/stellar
mass history and on `stellar_metallicity` (via the wind-loss term's mass
loading, `components.wind_model.mass_loading_factor`), not on the gas metal
mass directly. **Potential ambiguity, not an issue**: dust and metals share
an SFR-history dependence but are otherwise independently tracked
reservoirs in this model.

**Destruction/growth terms present**:

```
dust_loading    = 1 - exp(-(M_gas/M_crit)^Alpha)      (M_crit=1e5, Alpha=8)
SNe_rate        = Gamma * past_sfr / past_stars_mass   (Gamma=1.3e-4)
destruction     = M_swept * SNe_rate * dust_loading    (M_swept=1e3)
wind_loss       = (dust_mass/gas_mass) * ML * past_sfr
```

At the step used in section 5 (z~7.0661->6.9994, `M_gas` at the start of
this step is well below `M_crit=1e5`, so `dust_loading` is close to 0 at
this particular step -- dust destruction is negligible here specifically
because the gas reservoir hasn't yet grown past the critical mass for
efficient SN sweep-up; this is a property of *this step in this halo's
history*, not a general statement about the dust model.

**Whether metals/dust are produced even in a stripped-down variant**:
yes -- confirmed directly in section 6.2's variant-A column
(`gas_metals=1.558e5`, `dust_mass=9873` even with SN feedback, BH physics,
and UV suppression all disabled).

## 8. Validation checklist

Quantities checkable against this specific halo/example, for future
implementation changes:

| Check | Value / bound (this halo, fiducial config, z=5) | Source |
| --- | --- | --- |
| `gas_mass, stars_mass, gas_metals, stars_metals, dust_mass, bh_mass, sfr` all finite and >= 0 at every step | confirmed | `tests/test_run1.py::test_run1_output_shapes_and_validity` |
| Final-step values match pinned regression baseline | `gas_mass=16773599.01, stars_mass=1328598.90, gas_metals=60997.95, stars_metals=2858.10, dust_mass=3008.997, bh_mass=998.493, sfr=1018092.47` | `tests/test_run1.py::REFERENCE_FINAL_VALUES` |
| No gas metals or dust when gas_mass <= 0 | enforced every step (`main.py`'s `no_gas` mask) | `tests/test_run1.py::test_run1_output_shapes_and_validity` |
| BH mass is monotonically non-decreasing | `diff(bh_mass) >= -1e-8` | `tests/test_run1.py::test_bh_seeding_and_growth` |
| Baryon budget: `gas_mass + stars_mass + bh_mass <= cumulative integrated accretion supply` | supply (trapezoidal, approx.) = 4.744e7 Msun; final `gas+stars+bh` = 1.810e7 Msun; retained fraction ~= 0.382 | computed directly in this session; not currently an automated test -- see note below |
| Effect of UV suppression (section 6.2, D vs. E) | gas_mass: 1.059e8 -> 1.677e7 (-84%); sfr: 6.428e6 -> 1.018e6 (-84%) | this document, section 6.2 |
| Effect of stellar feedback (section 6.2, A vs. B) | gas_mass: 1.558e8 -> 1.059e8 (-32%); sfr: 9.454e6 -> 6.428e6 (-32%) | this document, section 6.2 |
| Effect of BH feedback (section 6.2, C vs. D) | gas_mass: 1.059e8 -> 1.059e8 (-0.0003%, present but small for this halo) | this document, section 6.2 |

**Note**: the baryon-budget check above is an *inequality*, not an exact
conservation identity -- the "cumulative integrated accretion supply" is a
trapezoidal approximation of `integral(A_acc dt)` computed after the fact,
not a quantity the code itself tracks or returns. An exact identity would
require instrumenting `run_forest()` to accumulate every loss term
(SN wind, BH accretion, AGN wind) explicitly, which the current code does
not do. This is noted as a gap, not fixed here.

## 9. Reproduction recipe

```python
import numpy as np
from ashvini import utils
from ashvini.interface import configure
from ashvini.main import run1
from ashvini.processes import reionization as rp
from ashvini.run_params import PARAMS

halo_masses, halo_mass_rates, redshift = utils.read_trees(
    "tests/fixtures/merger_trees_fixture.h5", mass_bin=1e10
)
m, mdot, z = halo_masses[0], halo_mass_rates[0], redshift

# Full fiducial run (variant E / REFERENCE_FINAL_VALUES)
result = run1(m, mdot, z)

# Section 5: equilibrium reionisation quantities at one step
idx = 270  # z ~ 6.9994
beta = rp.beta(PARAMS.reion.z_reion, PARAMS.reion.gamma)
Mc = rp.M_c(z[idx], PARAMS.reion.z_reion, PARAMS.reion.gamma)
mu = rp.mu_c(z[idx], m[idx], PARAMS.reion.z_reion, PARAMS.reion.gamma)
s_val = rp.s(mu, PARAMS.reion.omega)

# Section 6: model variants via ashvini.interface.configure.set_params
for kw in [
    dict(sn_type="no", bh_enabled=False, uv_background=False),          # A
    dict(sn_type="delayed", bh_enabled=False, uv_background=False),     # B
    dict(sn_type="delayed", bh_enabled=True, eta_agn=0.0, uv_background=False),  # C
    dict(sn_type="delayed", bh_enabled=True, eta_agn=0.5, uv_background=False),  # D
    dict(sn_type="delayed", bh_enabled=True, eta_agn=0.5, uv_background=True),   # E
]:
    configure.set_params(**kw)
    r = run1(m, mdot, z)
    print({k: r[k][-1] for k in
           ["gas_mass", "stars_mass", "gas_metals", "stars_metals",
            "dust_mass", "bh_mass", "sfr"]})

configure.set_params(sn_type="delayed", bh_enabled=True, eta_agn=0.5,
                      uv_background=True)  # restore fiducial
```

## 10. Precision note

`halo_mass`/`halo_mass_rate` are stored and read as `float32` (the tree
HDF5 fixture). Because of how NumPy scalar/array type promotion works,
several downstream quantities derived directly from them (e.g. `A_acc` in
sections 4.3/4.4) stay `float32` even though most of the surrounding code
(cosmology interpolation, physics constants) is `float64`. A hand
recomputation in pure float64, starting from the same printed input
values, will therefore agree with the code's own output only to
~3-4 significant figures, not bit-for-bit -- this is expected and is not
evidence of an error; where exact values matter (section 8's regression
baseline), they are quoted directly from the code's own output, not
recomputed by hand.

## 11. Out of scope for this example

- The alternative BH growth model (`growth_model="hobbs_slimdisk"`,
  `ashvini/components/black_hole_slimdisk.py`) -- not the fiducial
  configuration, not exercised here.
- The optional M-sigma self-regulation AGN coupling
  (`black_holes.sigma_feedback.enabled`) -- off by default, not exercised.
- `ashvini/analysis/critical_seed.py`, `ashvini/analysis/seed_mass_function.py`,
  `ashvini/paper_reservoir.py`/`reservoir_stock*.py` -- confirmed (by
  direct search) not called anywhere in the `run_forest`/`run1` pipeline
  traced here; they are separate, standalone models.
- The Planck15 (`ashvini/components/reionization.py`)/Planck18 (`ashvini/utils.py`,
  `ashvini/components/black_hole_pznk11.py`) cosmology split -- a pre-existing,
  disclosed inconsistency (see `MODELS.md`); this document did not
  quantify whether it is numerically material for the redshifts/masses
  used here.
