# Worked example: one halo, by hand

## 1. Purpose and scope

This document is not an API guide and not an architecture overview. It is a
calculation-level trace of exactly what the code computes, for one concrete
halo, so that a reader can follow the model with a calculator rather than by
reading source. Every number below was obtained by running the current code
(`ashvini.main.run1`, `ashvini.main.run_forest` and the integrator's
process chain) against a real, fixed merger history -- nothing here is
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
(**CODE**: `run1`/`run_forest` are deterministic integrators; the only
stochastic step in the whole Ashvini chain is upstream tree *generation* via
`foraois`, not used here since `tests/fixtures/...` is a pre-built file).

Two steps are used as worked examples:

- **Step 0->1** (z=25.0 -> z=24.9333): the halo's very first step -- shows
  baryon accretion, the gas-and-stars step, and (as it turns out) black-hole
  seeding, all starting from an empty gas reservoir.
- **Step 269->270** (z=7.0661 -> z=6.9994): the halo has grown to
  `M_halo ~ 3.8e9 Msun` and every process is active: UV suppression, the
  delayed supernova wind, black-hole growth and the AGN wind.

## 3. Execution order

Each step runs one chain of named processes (`ashvini/integrators/grid.py`,
`GridIntegrator.build_chain`; the processes are in
`ashvini/integrators/steps.py`):

```
reservoirs at step j-1, halo mass at j-1 (from the tree), coefficients at the step's midpoint redshift
    |
    v
supply          (Omega_b/Omega_m) * halo_mass_rate * UV_suppression, both evaluated at step j-1
star_formation  k = e_ff / t_ff(z_mid)
black_hole      seed, grow (gas-supply limited, Eddington capped), AGN wind
feedback        mass loading ML; wind_sfr = star formation rate one delay ago
gas_and_stars   advance the gas (supply - k*gas - ML*wind_sfr - BH accretion - AGN wind), form the stars
metals          gas metals and the metals locked into those stars
dust            supernova dust production, destruction and wind loss
floors          no negative masses; stellar metallicity
    |
    v
state at step j  ->  sfr[j] = k(z[j]) * gas_mass[j]
```

**CODE**: the black hole runs before the gas step because the gas equation
needs this step's BH accretion rate and AGN wind rate. Metals and dust are
solved in the same per-step loop, not as a post-processing pass.

**ASSUMPTION**: coefficients that vary with redshift within a step
(`k`, mass loading `ML`) are frozen at the step's midpoint redshift, not
integrated continuously -- this is what makes the closed-form
(`linear_ode_step`, `ashvini/components/ode.py`) update possible instead of
a numerical ODE solver.
`tests/test_run1.py::test_vectorized_matches_scalar_reference` cross-checks
this against the continuously-integrated `run1_scalar()` reference and
requires agreement to 2% (3% for the black-hole mass).

## 4. Worked calculation #1: z=25.0 -> z=24.9333 (seeding, first accretion)

Inputs from the tree, at the start of the step (physical Msun,
Msun/Gyr):

```
M_halo    = 2.9325492e7
Mdot_halo = 6.8697595e6
z         = 25.0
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
*previous* step's halo mass, redshift and gas metallicity (gas has not
formed yet, so `Z_gas_prev = 0`):

```
pop3 channel:  z_min=15, M_halo_min=1e6, Z_gas_max=1e-4 Z_sun, M_seed=100

  z(25.0)          >= z_min(15)      -> True
  M_halo(2.93e7)   >= M_halo_min     -> True
  Z_gas(0)         <= Z_gas_max      -> True

  => triggered, seed_mass = 100.0 Msun
```

**Potential issue -- needs human review** (`ashvini/components/black_hole_pznk11.py`,
`seeding_mask_and_mass`, and its fiducial thresholds in `run_params.yaml`):
for *any* halo whose earliest resolved redshift is >= 15 and mass >= 1e6
Msun -- true of essentially every halo in a mass_bin=1e10 forest -- the
pop3 channel triggers on the very first resolved step, because the gas
metallicity threshold is trivially satisfied before any gas has accreted
(`Z_gas_prev = 0` by construction). Whether "seed immediately at first
resolution" is the intended behaviour for this channel, or an artefact of
evaluating the metallicity gate before any gas exists, is not something
this document resolves. **UNKNOWN**: whether other haloes in the fixture,
or at other mass bins, seed via a different channel or at a later step; not
checked here.

### 4.2 Black-hole growth this step

Gas mass is 0 at the start of the step, so the gas supply is 0:

```
A_bh = (e_bh / t_ff(z_mid)) * M_gas_prev = (0.001 / 0.027516) * 0 = 0

closed-form step (ashvini.processes.black_holes.strict_eddington_step), A_bh=0:
  M_BH[1] = 100.0 Msun

BH accretion rate = (100.0 - 100.0) / dt = 0
AGN wind          = eta_agn * 0 = 0.5 * 0 = 0
```

**PHYSICS**: a freshly seeded BH with no gas around it cannot grow or drive
a wind in the step it was seeded.

### 4.3 Baryon accretion

```
UV suppression at z=25: the correction is applied only at z <= 10, so the factor is exactly 1

A_acc = (Omega_b/Omega_m) * Mdot_halo * suppression
      = (0.04897/0.30966) * 6.8697595e6 * 1.0
      = 1.086392e6  Msun/Gyr
```

### 4.4 Gas and stars

`feedback_type = "no"` this step: less than `t_d = 0.015 Gyr` of cosmic time
has elapsed since the start of the run, so there is no delayed-feedback
history (**CODE**: `components.delay.delay_lookback_index` returns -1 here).
No SN wind, BH accretion or AGN wind enters:

```
dM_gas/dt = A_acc - k*M_gas          (forcing = A_acc, decay = k)

k = e_ff / t_ff(z_mid) = 0.015 / 0.027516 = 0.545132 /Gyr

M_gas(dt) = M_gas0*exp(-k*dt) + A_acc*(1 - exp(-k*dt))/k
          = 0 + 1.086392e6 * (1 - exp(-0.545132*0.0005010)) / 0.545132
          = 544.26 Msun
```

The stars formed follow from the same solution: whatever entered the
reservoir and is no longer there went into stars
(`components.gas.gas_and_stars_step`):

```
stars formed = M_gas0 + A_acc*dt - M_gas(dt)
             = 0 + 1.086392e6*0.0005010 - 544.26
             = 0.0743 Msun
```

**PHYSICS**: a reservoir that is empty at the start of a step but fills
during it forms a few stars in that same step.

(The code gives `gas_mass = 544.2611974`; see the precision note in
section 10.)

### 4.5 Metals

Forcing is the metals in the accreted gas, since there is no wind yet. The
IGM metallicity is `1e-3 Z_sun`, a mass fraction of `1.5e-5`:

```
forcing = Z_IGM * A_acc = 1.5e-5 * 1.086392e6 = 16.296 Msun/Gyr
decay   = k = 0.545132 /Gyr

gas_metals(dt)  = 16.296*(1 - exp(-k*dt))/k           = 0.0081639 Msun
locked in stars = forcing*dt - gas_metals(dt)         = 1.115e-6 Msun
```

The stellar metallicity is then `1.115e-6 / 0.0743 = 1.5e-5`, that of the
inflow.

### 4.6 Dust

No delayed-feedback history yet, so `wind_sfr = 0`: nothing is produced or
destroyed and `dust_mass = 0`.

### 4.7 State after step 1 (verified by direct execution)

| quantity | value |
| --- | --- |
| gas_mass | 544.26 Msun |
| stars_mass | 0.0743 Msun |
| gas_metals | 0.008164 Msun |
| stars_metals | 1.115e-6 Msun |
| dust_mass | 0 |
| bh_mass | 100.0 Msun |
| sfr | 296.12 Msun/Gyr |

## 5. Worked calculation #2: z=7.0661 -> z=6.9994 (every process active)

Inputs at the start of the step (node 269, z=7.0661):

```
M_halo    = 3.8017874e9 Msun
Mdot_halo = 1.1536088e9 Msun/Gyr

t0 = 0.751249 Gyr,  t1 = 0.760665 Gyr,  dt = 0.0094165 Gyr,  z_mid = 7.0326

gas_mass   = 2.924965e7 Msun      stars_mass   = 5.84675e5 Msun
gas_metals = 23409.5 Msun         stars_metals = 403.68 Msun
dust_mass  = 1432.37 Msun         bh_mass      = 395.275 Msun
```

### 5.1 UV suppression: the equilibrium part

`ashvini/processes/reionization.py`, evaluated at the start of the step:

```
beta(z_rei=7, gamma=15)          = 6.498426
c_omega(omega=2)                 = 0.587401
M_c(z=7.0661; z_rei=7, gamma=15) = 5.709e6 Msun
mu_c = M_halo / M_c = 3.8018e9 / 5.709e6 = 665.9
s(mu_c, omega=2) = (1 + 0.587401*665.9^-2)^(-3/2) = 0.999998
```

**PHYSICS**: this halo is ~670 times more massive than the characteristic
mass, so the equilibrium suppression is negligible.

### 5.2 The rate-dependent correction

The default form adds a term that depends on how fast the halo grows
(`uv_suppression_rate_dependent`, same module;
`components/reionization.py` supplies `H(z)` to it):

```
X(z,M)        = 3*c_omega*(M_c/M)^omega / (1 + c_omega*(M_c/M)^omega) = 3.974e-6
epsilon(z)    = 0.2280
H(z=7.0661)   = 0.8869 /Gyr        (867.2 km/s/Mpc, Planck18)
ratio_term    = 2*epsilon*M_halo*X*(1+z)*H(z) / Mdot_halo = 4.27e-5

suppression = s(mu_c,omega)*(1+X) - ratio_term
            = 0.999998*1.000004 - 0.0000427
            = 0.999959
```

`H(z)` must be in 1/Gyr, the unit of `Mdot_halo / M_halo`. It was once
passed in km/s/Mpc, which made `ratio_term` 978 times too large
(`docs/UV_SUPPRESSION_AUDIT.md`).

### 5.3 Where this enters the baryon budget

```
A_acc(UV enabled)  = (Omega_b/Omega_m) * Mdot_halo * 0.999959 = 1.82426e8 Msun/Gyr
A_acc(UV disabled) = (Omega_b/Omega_m) * Mdot_halo            = 1.82433e8 Msun/Gyr
```

UV suppression is one multiplicative factor inside
`components.inflow.gas_inflow_rate`. Over the rest of this halo's history it
stays small:

| z | mu_c | ratio_term | suppression |
| --- | --- | --- | --- |
| 6.999 | 416.1 | 0.00015 | 0.99986 |
| 6.333 | 54.6 | 0.0144 | 0.9859 |
| 5.666 | 39.2 | 0.0176 | 0.9829 |
| 5.333 | 32.9 | 0.0200 | 0.9808 |
| 5.000 | 28.2 | 0.0226 | 0.9785 |

### 5.4 Star formation, black hole and supernova wind

```
k = e_ff / t_ff(z_mid) = 0.093765 /Gyr

black hole:  supply = (0.001/t_ff(z_mid)) * M_gas = 1.83e5 Msun/Gyr
             Eddington limit = kappa*M_BH = 2.2198 * 395.275 = 877 Msun/Gyr    (the smaller, so it applies)
             M_BH[270] = 395.275 * exp(2.2198*dt) = 403.624 Msun
             accretion = 886.67 Msun/Gyr,  AGN wind = 0.5 * accretion = 443.33 Msun/Gyr

SN wind:     ML = 23.0249
             wind_sfr = sfr one delay (15 Myr) earlier = 2.69219e6 Msun/Gyr
```

### 5.5 Gas and stars

```
forcing = A_acc - ML*wind_sfr - BH accretion - AGN wind
        = 1.82426e8 - 6.1987e7 - 887 - 443 = 1.20437e8 Msun/Gyr
decay   = k

M_gas[270]   = M_gas*exp(-k*dt) + forcing*(1 - exp(-k*dt))/k = 3.035742e7 Msun
stars formed = M_gas + forcing*dt - M_gas[270] = 26315 Msun
stars_mass[270] = 584675 + 26315 = 610989 Msun
```

### 5.6 Metals and dust

```
metals:  forcing = Z_IGM*A_acc + Z_yield*wind_sfr = 2736 + 161531 = 164268 Msun/Gyr
         decay   = k + ML*wind_sfr/M_gas = 0.093765 + 2.11924 = 2.21300 /Gyr
         gas_metals[270]   = 24457.6 Msun
         locked in stars   = (k/decay) * (gas_metals + forcing*dt - gas_metals[270]) = 21.13 Msun
         stars_metals[270] = 424.81 Msun

dust:    loading = 1 - exp(-(M_gas/M_crit)^8) = 1          (M_gas >> M_crit = 1e5)
         forcing = Y_d * wind_sfr = 0.004 * 2.69219e6 = 10769 Msun/Gyr
         decay   = (nu_SN*M_swept*loading + ML) * wind_sfr/M_gas
                 = (0.0068015*1000 + 23.0249) * 0.092042 = 2.7453 /Gyr
         dust_mass[270] = 1495.92 Msun
```

The star formation rate stored for this node is
`k(z=6.9994) * M_gas[270] = 2.8289e6 Msun/Gyr`.

## 6. Model variants

### 6.1 What each variant switches

| Component | A | B | C | D | E |
| --- | -: | -: | -: | -: | -: |
| halo assembly (external, given) | Y | Y | Y | Y | Y |
| baryon accretion | Y | Y | Y | Y | Y |
| star formation | Y | Y | Y | Y | Y |
| stellar (SN) feedback | | Y | Y | Y | Y |
| metals from inflow | Y | Y | Y | Y | Y |
| stellar metal and dust yields | | Y | Y | Y | Y |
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
not a missing code path). **Metals and dust have no disable switch of their
own**: the `metals` and `dust` processes run in every step's chain. With SN
feedback off (variant A) they get no stellar yields, so the only metals are
those of the inflow and the dust mass stays 0 (section 7).

### 6.2 Final-state values, halo 0, full run (z=25 -> z=5)

Each variant below is the *entire* 301-step history for the same halo,
run to completion, with `ashvini.interface.configure.set_params` toggling
`sn_type` ("no" vs. "delayed"), `bh_enabled`, `eta_agn` and
`uv_background` as shown. Variant E is the unmodified fiducial
configuration and matches `tests/test_run1.py::REFERENCE_FINAL_VALUES`.

| quantity (final step, z=5) | A | B | C | D | E |
| --- | -: | -: | -: | -: | -: |
| gas_mass (Msun) | 1.558e8 | 1.061e8 | 1.061e8 | 1.061e8 | 1.047e8 |
| stars_mass (Msun) | 3.644e6 | 2.506e6 | 2.506e6 | 2.506e6 | 2.491e6 |
| gas_metals (Msun) | 2337 | 1.020e5 | 1.020e5 | 1.020e5 | 1.012e5 |
| stars_metals (Msun) | 54.66 | 2106 | 2106 | 2106 | 2100 |
| dust_mass (Msun) | 0 | 6168 | 6168 | 6168 | 6121 |
| bh_mass (Msun) | 0 | 0 | 1002.944 | 1002.944 | 1002.944 |
| sfr (Msun/Gyr) | 9.454e6 | 6.440e6 | 6.440e6 | 6.440e6 | 6.352e6 |

Configuration used for each column:

```
A: sn_type="no",      bh_enabled=False, eta_agn=n/a, uv_background=False
B: sn_type="delayed", bh_enabled=False, eta_agn=n/a, uv_background=False
C: sn_type="delayed", bh_enabled=True,  eta_agn=0.0, uv_background=False
D: sn_type="delayed", bh_enabled=True,  eta_agn=0.5, uv_background=False
E: sn_type="delayed", bh_enabled=True,  eta_agn=0.5, uv_background=True   (fiducial)
```

What the numbers show:

- **A -> B** (adding SN feedback): gas mass, stellar mass and SFR drop by
  31-32%. This is by far the largest effect in the table. It also switches on
  the stellar yields: in A the only metals are those of the inflow.
- **B -> C** (adding BH seeding/growth, no wind): gas mass drops by 568 Msun
  (0.0005%). The BH's final mass (~1000 Msun) is tiny next to the ~1e8 Msun
  gas reservoir.
- **C -> D** (adding the AGN wind, `eta_agn=0.5`): gas mass drops by a
  further 284 Msun.
- **D -> E** (enabling UV suppression): gas mass and SFR drop by 1.4%,
  stellar mass by 0.6%.

## 7. Metals and dust, in detail

Metals and dust are solved inside the same per-step loop as the gas mass,
with the same frozen coefficients, and (section 6.1) have no switch of their
own. Both are in `ashvini/components/chemistry.py` (`MetalsAndDust`).

**Where metals come from**: (1) `Z_IGM * A_acc`, accreted gas at the IGM
metallicity (`Z_IGM_Zsun=1e-3`, a mass fraction of `1.5e-5`), and
(2) `Z_yield * wind_sfr`, a fixed yield (`Z_yield=0.06`) from the star
formation that drives the wind. **ASSUMPTION**: a constant yield, not a
mass- or metallicity-dependent yield table.

**How metals enter stars**: stars take the gas metals in the same proportion
as they take gas mass, within the same closed-form solution, so stars form
with the metallicity of the gas they form from.

**How the wind carries metals**: the decay term `ML * wind_sfr / M_gas`
removes metals in direct proportion to the mass the wind removes, neither
enriched nor depleted.

**Dust**:

```
production    = Y_d * wind_sfr                                   (Y_d = 0.004)
destruction   = nu_SN * M_swept * f * wind_sfr * (M_dust/M_gas)  (M_swept = 1e3)
                f = 1 - exp(-(M_gas/M_crit)^alpha)               (M_crit = 1e5, alpha = 8)
wind loss     = ML * wind_sfr * (M_dust/M_gas)
```

`nu_SN` is the number of supernovae per Msun of stars formed, from the IMF
and progenitor range in `run_params.yaml` (0.0068 for Salpeter, 8-40 Msun).
Dust does not depend on the gas metal mass: the two share a star formation
history but are otherwise independent reservoirs.

**Potential issue -- needs human review**: yields are driven by `wind_sfr`,
which is zero with `sn_type="no"`. Switching supernova feedback off therefore
also switches off all stellar metal and dust production (variant A in section
6.2). With delayed feedback there are likewise no yields until one delay has
elapsed.

## 8. Validation checklist

Quantities checkable against this specific halo/example, for future
implementation changes:

| Check | Value / bound (this halo, fiducial config, z=5) | Source |
| --- | --- | --- |
| `gas_mass, stars_mass, gas_metals, stars_metals, dust_mass, bh_mass, sfr` all finite and >= 0 at every step | confirmed | `tests/test_run1.py::test_run1_output_shapes_and_validity` |
| Final-step values match pinned regression baseline | `gas_mass=104653903.57, stars_mass=2490522.62, gas_metals=101233.97, stars_metals=2100.45, dust_mass=6121.36, bh_mass=1002.944, sfr=6352086.44` | `tests/test_run1.py::REFERENCE_FINAL_VALUES` |
| No gas metals or dust when gas_mass <= 0 | enforced every step (`integrators/steps.py`, `Floors`) | `tests/test_run1.py::test_run1_output_shapes_and_validity` |
| BH mass is monotonically non-decreasing | `diff(bh_mass) >= -1e-8` | `tests/test_run1.py::test_bh_seeding_and_growth` |
| Baryon budget: `gas_mass + stars_mass + bh_mass <= cumulative accretion supply` | supply = sum of `A_acc[j-1]*dt` = 1.577e8 Msun; final `gas+stars+bh` = 1.071e8 Msun; retained fraction ~= 0.68 | computed directly; not an automated test -- see note below |
| Effect of UV suppression (section 6.2, D vs. E) | gas_mass: 1.061e8 -> 1.047e8 (-1.4%); sfr: 6.440e6 -> 6.352e6 (-1.4%) | this document, section 6.2 |
| Effect of stellar feedback (section 6.2, A vs. B) | gas_mass: 1.558e8 -> 1.061e8 (-32%); sfr: 9.454e6 -> 6.440e6 (-32%) | this document, section 6.2 |
| Effect of the AGN wind (section 6.2, C vs. D) | gas_mass: -284 Msun (-0.0003%), present but small for this halo | this document, section 6.2 |

**Note**: the baryon-budget check above is an *inequality*, not an exact
conservation identity. The supply is summed after the fact from the inflow
rate; an exact identity would require accumulating every loss term (SN wind,
BH accretion, AGN wind), which `run_forest()` does not return. This is noted
as a gap, not fixed here.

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
idx = 269  # z = 7.0661, the start of the step in section 5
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
- `ashvini/analysis/critical_seed.py`, `ashvini/analysis/seed_mass_function.py`
  and `ashvini/models/nuclear_reservoir.py` -- confirmed (by
  direct search) not called anywhere in the `run_forest`/`run1` pipeline
  traced here; they are separate, standalone models.
