"""
Physical processes of the reservoir model, one module per process.

Units. Every function here works in CGS: masses in g, times in s, lengths in cm, rates in g/s and 1/s, velocities in cm/s.
The conversion to and from solar masses, Gyr and parsecs happens once, where a run starts (``reservoir.world``) and where its
results are returned (``reservoir.model``). A few functions still wrap older helpers that work in Msun and Gyr; each does the
conversion visibly at the call and says so.

Every function here is a pure function of arrays: it reads its arguments, returns new arrays and keeps no state of its own.
The equation each one implements is in its docstring. How the processes are ordered within a step, and which reservoir each
one draws from, is decided in ``ashvini.reservoir`` and not here, so a process can be read, tested and replaced on its own.

    accretion         baryon inflow onto the halo: UV suppression, the cold-mode fraction (step or Correa+18)
    halo_structure    NFW dark matter inside a radius, the galaxy radius
    angular_momentum  which infalling gas is captured by the galaxy and which reaches the nucleus
    free_fall         free-fall time of the gas within a radius
    star_formation    star formation demand of a reservoir
    black_holes       Eddington-limited growth, the two ways of feeding the black hole
    feedback          supernova and AGN winds, and how they are taken from the gas
    cooling           optional cooling threshold on halo mass
    budget            sharing a reservoir between competing demands

Several of these functions are also in the frozen module ``ashvini.reservoir_stock``. That file is not modified, so the
functions are repeated here with identical arithmetic, and tests/test_reservoir_refactor.py checks that the two agree.
"""
