# The process chain

Ashvini's model is physical processes chained together in a loop. A time integrator decides **how time advances**; a `Chain`
(`ashvini/chain.py`) says **what happens in that interval**, as an ordered list of named processes acting on a `Frame`.

Both integrators run the same slots, in the same order, with the same Frame field names. They differ in two places only: the
clock, and the feedback.

| slot | grid integrator (`integrators/grid.py`) | event integrator (`integrators/events.py`) |
|---|---|---|
| `supply` | accretion rate on to the galaxy | mass reaching the reservoir; inflow lag, stored explosion energy |
| `star_formation` | **shared** (`integrators/steps.py`) | **shared** |
| `star_formation_threshold` | none | no stars while the gas cannot cool, or with no gas |
| `black_hole` | seed, grow, AGN wind | none yet (a placeholder, so the slot can be filled) |
| `feedback` | the continuous wind: mass loading, delayed star formation | none between explosions (the explosions are the feedback, below) |
| `gas_and_stars` | **shared** | **shared** |
| `metals` | **shared** | **shared** |
| `dust` | **shared** | **shared** |
| `floors` | **shared** | **shared**, except that metals and dust stay in an empty reservoir |
| `explosion_sampling` | none | the stars formed will explode: sample and queue them |

**Clock.** The grid integrator takes one step of the merger-tree grid for all haloes at once (arrays of shape `(N,)`). The event
integrator takes one substep between explosions, for one halo (floats), and processes each explosion at its own time with a second
chain:

`recycling_return`, `halo_at_explosion`, `yields`, `dust_destruction`, `wind`, `removal`, `recycling_schedule`, `stored_energy`, `eject`

This is the event integrator's discrete `feedback`.

**Frame.** Every field is listed at the top of `integrators/steps.py`: the state at the start of the interval (`gas`, `stars`,
`gas_metals`, `stars_metals`, `dust`, `halo_mass`, `z`, `dt`), what the processes produce (`supply_rate`, `k`, `bh_accretion`,
`agn_wind`, `ML`, `wind_sfr`, `feedback_type`) and the state at the end (`gas_new`, `stars_new`, ...). If a process is removed, its
reservoir ends as it began and nothing acts on it (`steps.start_interval` sets those defaults).

```python
g = GridIntegrator(cfg)
g.edit_chain = lambda chain: chain.replace("black_hole", MyBlackHole())
state, t = g.run(halo_mass, rate, z)

e = EventIntegrator(cfg, sampler="stochastic", seed=1)
e.substep_chain.insert_after("gas_and_stars", MyProcess())
e.explosion_chain.replace("wind", MyWind())
print(e.substep_chain.describe())
```

A process is a callable with a `name`; subclass `Process`. It reads what earlier processes left on the frame, writes what later ones
need, and can end the interval early with `frame.stop = True`. Process names in a chain are unique, and `replace`, `insert_before`,
`insert_after` and `remove` address them by name. The order is the model's operator splitting, so record `chain.names` with a run.

## What differs between the integrators, and why

- **Supply.** The grid integrator uses the rate-dependent UV suppression of `ashvini.reionization` on a halo accretion rate; the
  event integrator takes the supply from the halo mass history with the equilibrium form of Okamoto et al. (2008).
- **Metals in an empty reservoir.** The grid integrator discards them; the event integrator keeps the yield of an explosion in an
  empty reservoir for the gas that arrives later (`floors(zero_without_gas=...)`).
- **Black holes.** Grid only; see below.

## What was checked

The refactor onto shared processes changed:

- the **grid integrator**: nothing. 187 arrays (five feedback and delay settings, both black-hole growth models, and the event
  options below) are bit-identical before and after.
- the **event integrator**: roundoff. In seven of the eight option sets (plain, cooling threshold, inflow lag, recycling, reachable
  fraction, coupling change, disc star formation law; smooth and stochastic sampling) the results agree with the previous code to
  better than 1e-8, and the explosion counts are identical. In the stored-energy and wind-travel-time cases, where an explosion
  is regulating a nearly empty reservoir, they differ by up to 1e-4. A 1e-13 change to the old code's supply moves the same case by
  3e-8, so these cases amplify roundoff, and the shared `gas_and_stars` computes the stars formed from the difference
  `gas_before + forcing*dt - gas_after`, which is less accurate than the closed form the event integrator used (`exact_substep`;
  up to 7e-5 relative in a random scan of corner cases). If that matters, the closed form should be the shared one, for both
  integrators; it would change grid results at about 1e-10, so it is a decision, not made here.
- The checks were made once, in this environment, and are not committed tests: stored reference values depend on the numpy and
  scipy versions (`tests/test_reference_outputs.py` already fails by about 2e-6 under current versions, with or without the chain).
  `tests/test_chain.py` tests the chain API and that both integrators use the same slots and the same shared classes.

## Next: black holes in the event integrator

The `black_hole` slot is in both chains, but only the grid fills it. The grid component (`components/blackholes.py`) seeds and looks
back at delayed growth by node index `j`, and its accretion and AGN wind are forcing terms frozen over a step, which is the form
the shared `gas_and_stars` takes. In the event integrator the substep is shorter than a grid step and the gas is advanced exactly
with a constant supply, so the black hole can be advanced over each substep from the gas at its start and its accretion and wind
passed to `gas_and_stars` as constant forcing (operator splitting). What it needs is a decision on seeding inside the event loop,
and a test against the grid integrator in the smooth limit.
