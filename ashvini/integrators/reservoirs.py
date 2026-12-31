"""The masses of one halo's baryons and the queue of pending explosions, in the event integrator."""
import heapq
import itertools


class Reservoirs:
    """Mutable masses of one halo's baryons and the queue of pending explosions."""

    def __init__(self, t, gas, stars):
        self.t = t
        self.gas, self.stars, self.ejected, self.returned = gas, stars, 0.0, 0.0
        self.gas_metals = self.stars_metals = self.dust = 0.0
        self.metals_ejected = self.dust_ejected = self.dust_destroyed = 0.0
        self.queue, self._count = [], itertools.count()
        self.n_explosions = 0
        self.bank = 0.0               # erg, explosion energy kept for unbinding later gas (events.stored_energy_loss_time_myr)
        self.bh = 0.0                 # Msun, central black hole
        self.bh_times, self.bh_rates = [], []     # end time and accretion rate of every substep, for the delayed AGN wind
        self.in_transit = 0.0         # gas on its way to the reservoir (events.inflow_delay_in_crossing_times)
        self.unsmoothed = 0.0         # halo growth not yet released by the smoothing store (accretion.smoothing_t_dyn)

    def push(self, t, mass, weight, ret=None, ret_Z=0.0, ret_d=0.0, eject=None):
        """Queue an explosion (mass, weight); or, with `ret`, the return of that much gas (and ret_Z metals, ret_d dust); or, with `eject`, the delivery of a wind that removes that much gas."""
        heapq.heappush(self.queue, (t, next(self._count), mass, weight, ret, ret_Z, ret_d, eject))

    def next_time(self):
        return self.queue[0][0] if self.queue else None
