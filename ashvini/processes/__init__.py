"""
Physical processes, one module per process.

Units. Every function here works in CGS: masses in g, times in s, lengths in cm, rates in g/s and 1/s, velocities in cm/s.
The conversion to and from solar masses, Gyr and parsecs happens once, where a run starts (``models.nuclear_reservoir.run``) and where its
results are returned. A few functions still wrap older helpers that work in Msun and Gyr; each does the
conversion visibly at the call and says so.

Every function here is a pure function of arrays: it reads its arguments, returns new arrays and keeps no state of its own.
The equation each one implements is in its docstring. How the processes are ordered within a step, and which reservoir each
one draws from, is decided in the model (``ashvini.models``) and not here, so a process can be read, tested and replaced on its own.

    accretion         baryon inflow onto the halo: UV suppression, the cold-mode fraction (step or Correa+18)
    halo_growth       how a halo's mass grows: the smooth (Fakhouri+10) rate and a tree's smoothed rate (Kravtsov & Manwadkar 2022)
    reionization      the UV background filtering mass and the equilibrium suppression of accretion (Okamoto+08)
    halo_structure    NFW dark matter inside a radius, the galaxy radius
    angular_momentum  which infalling gas is captured by the galaxy and which reaches the nucleus
    free_fall         free-fall time of the gas within a radius
    star_formation    star formation demand of a reservoir
    black_holes       Eddington-limited growth, the two ways of feeding the black hole
    halo              halo scales (virial radius, temperature, escape speed) from the mass and redshift
    imf               initial mass function and the number of supernova progenitors per Msun of stars
    stellar_lifetimes main-sequence lifetimes of the stars that explode as supernovae
    hot_halo_correa18 hot-halo suppression of baryonic inflow (Correa+18)
    spin              black hole spin to radiative efficiency (Novikov & Thorne)
    feedback          supernova and AGN winds, and how they are taken from the gas
    cooling           optional cooling threshold on halo mass
    budget            sharing a reservoir between competing demands

"""
