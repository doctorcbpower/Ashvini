# The process chain

Ashvini's model is physical processes chained together in a loop. A time integrator decides **how time advances**; a `Chain`
(`ashvini/chain.py`) says **what happens in that interval**, as an ordered list of named processes acting on a `Frame` (the
quantities of the interval).

| | grid integrator (`integrators/grid.py`) | event integrator (`integrators/events.py`) |
|---|---|---|
| interval | one step of the merger-tree redshift grid, all haloes at once | a substep between explosions, and each explosion |
| chain | `rates`, `black_hole`, `supernova_delay`, `gas_and_stars`, `metals`, `dust`, `floors` | substep: `interval`, `supply`, `cooling_gate`, `gas_and_stars`, `metals`, `explosion_sampling`<br>explosion: `recycling_return`, `halo_at_explosion`, `yields`, `dust_destruction`, `wind`, `removal`, `recycling_schedule`, `stored_energy`, `eject` |
| where | `GridIntegrator.build_chain(...)`; `integrator.edit_chain = fn` edits each chain it builds | `integrator.substep_chain`, `integrator.explosion_chain` |

```python
g = GridIntegrator(cfg)
g.edit_chain = lambda chain: chain.replace("black_hole", MyBlackHole())
state, t = g.run(halo_mass, rate, z)

e = EventIntegrator(cfg, sampler="stochastic", seed=1)
e.substep_chain.insert_after("gas_and_stars", MyProcess())
print(e.substep_chain.describe())
```

A process is a callable with a `name`; subclass `Process`. It reads what earlier processes left on the frame, writes what later ones
need, and can end the interval early with `frame.stop = True`. The Frame attributes each chain provides are listed in
`GridIntegrator.build_chain` and `EventIntegrator.build_chains`. The order is the model's operator splitting, so record
`chain.names` with a run.

## What is shared and what is not

Shared: the chain mechanism, the component objects (star formation law, wind model, chemistry yields), and the process names for the
same physics.

Not shared, deliberately, so that results did not change: the arithmetic of the two schemes. The grid integrator freezes rates over
a step and uses `gas_and_stars_step`; the event integrator uses `exact_substep` with a consumption-weighted time offset, and the
UV suppression differs (rate-dependent in the grid integrator, equilibrium form in the event integrator).

## What was checked

The refactor changed no number: 187 arrays (grid: five feedback and delay settings and both black-hole growth models; events: eight
option sets, smooth and stochastic, plus the disc star formation law) are bit-identical before and after. That comparison was made
once, in this environment; it is not a committed test, because stored reference values depend on the numpy/scipy versions
(`tests/test_reference_outputs.py` already fails by about 2e-6 under current versions, with or without the chain).
`tests/test_chain.py` tests the chain API and the two integrators' use of it.

## Next: black holes in the event integrator

The slot is there (`black_hole` in the grid chain), but the grid black-hole component (`components/blackholes.py`) is written for the
grid: it seeds and looks back at delayed growth by node index `j`, and its accretion and AGN wind are forcing terms frozen over a
step. In the event integrator the gas equation is solved exactly between explosions with a constant supply and a loss proportional
to the gas, which a wind that depends on the black hole (and so on the gas) breaks. Two designs fit: split the operators (black hole
grows over each substep from the gas at its start, its accretion and wind enter `exact_substep` as constant forcing), or give the
black hole its own clock. Either needs a decision on seeding inside the event loop, and a test against the grid integrator in the
smooth limit.
