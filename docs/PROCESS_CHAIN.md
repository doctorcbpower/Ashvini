# The process chain

Ashvini's model is physical processes chained together in a loop. A time integrator decides **how time advances**; a `Chain`
(`ashvini/integrators/chain.py`) says **what happens in that interval**, as an ordered list of named processes acting on a `Frame`.

## Where things are

```
ashvini/integrators/chain.py                 Chain, Process, Frame
ashvini/integrators/steps.py     the processes of the interval chain, one section per slot, in chain order: the shared ones once, and the grid's
                                 and the event integrator's versions of a slot next to each other
ashvini/integrators/explosions.py   the event integrator's feedback: the explosion chain
ashvini/integrators/grid.py      GridIntegrator: its components, build_chain, and the clock (run)
ashvini/integrators/events.py    EventIntegrator: its components, build_chains, and the clock (evolve)
ashvini/integrators/reservoirs.py   one halo's masses and queue of pending explosions (event integrator)
```

`grid.py` and `events.py` have the same layout (module docstring listing the chain, then the integrator class), and the slot names in
their docstrings are the section headings of `steps.py`. To compare the two, read their docstrings, then the slot's section.

Both integrators run the same slots, in the same order, with the same Frame field names. They differ in two places only: the
clock, and the feedback.

| slot | grid integrator (`integrators/grid.py`) | event integrator (`integrators/events.py`) |
|---|---|---|
| `supply` | accretion rate on to the galaxy | mass reaching the reservoir; inflow lag, stored explosion energy |
| `star_formation` | **shared** (`integrators/steps.py`) | **shared** |
| `star_formation_threshold` | none | no stars while the gas cannot cool, or with no gas |
| `black_hole` | seed, grow, AGN wind | **the same component** (`components/blackholes.py`), over each substep |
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

- **Supply.** The grid integrator uses the rate-dependent UV suppression of `ashvini.components.reionization` on a halo accretion rate; the
  event integrator takes the supply from the halo mass history with the equilibrium form of Okamoto et al. (2008).
- **Metals in an empty reservoir.** The grid integrator discards them; the event integrator keeps the yield of an explosion in an
  empty reservoir for the gas that arrives later (`floors(zero_without_gas=...)`).
- **The AGN wind delay** (`black_holes.feedback_delay_time`). The grid looks back by node; the event integrator looks back by time, to
  the accretion rate of the latest substep that ended at least one delay ago (the same rule, on irregular substeps).

## What was checked

The refactor onto shared processes changed:

- the **grid integrator**: nothing. 187 arrays (five feedback and delay settings, both black-hole growth models, and the event
  options below) are bit-identical before and after.
- the **event integrator**: roundoff (compared with black-hole seeding switched off, the only configuration in which the old and new
  event integrators solve the same problem). In seven of the eight option sets (plain, cooling threshold, inflow lag, recycling, reachable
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

## Black holes in the event integrator

The event integrator uses the grid integrator's black-hole component: `_BlackHole.advance` (seed, grow, accretion rate) and `wind` are the
same code, and `EventBlackHole` applies them over each substep between explosions. The black hole is advanced operator-split: it grows
over the substep from the gas at the start, and its accretion and AGN wind enter `gas_and_stars` as constant forcing, as in the grid
integrator. Substeps are at most 1 Myr. A seed forms at the start of the first substep in which a channel of Config section `bh.seeding`
is satisfied. The AGN wind's gas is counted in `ejected_mass` with the explosions', so `gas + stars + ejected - returned + (M_BH -
M_seed)` equals the gas supplied (checked to 1e-5 in `tests/test_event_black_hole.py`).

**This changes the default.** The seeding channels are on by default (`run_params.yaml`), so an event run with the default Config now
forms a black hole where the grid integrator does, and the gas it accretes and the wind it drives change the galaxy. To get the
previous event results, switch the three channels off (`bh.seeding.pop3.enabled`, `bh.seeding.direct_collapse.enabled`,
`bh.seeding.halo_mass_threshold.enabled` = False), which is what `tests/stochocc_comparison.py` does. With them off, results are those
of the event integrator before black holes were added.

What was not checked: that a long event run and a grid run of the same halo agree on the black hole mass. They cannot be expected to,
because the two integrators have different gas supply and feedback (above), and the default seed (1e3 Msun, at 1e10 Msun) barely grows.
The tests check the step against the grid's, the delay lookup, the gas budget and the slim-disc model.
