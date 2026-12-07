"""
What the model keeps: the record of the run, and the memory of the gas that has arrived.

Reservoirs in the model (all in g, one value per halo; the model works in CGS and ``run`` converts the results)
    gas_gal      gas captured by the galaxy, outside the nucleus
    gas_nuc      gas in the nucleus (inside R_nuc)
    gas_un       gas that arrived but has too much angular momentum to be captured (it stays in the halo)
    stars_gal    stars formed from the galaxy gas
    stars_nuc    stars formed from the nuclear gas
    bh           the black hole
    ejected      gas expelled by winds (tracked as the running total ``cum_out``)
"""
from __future__ import annotations

import numpy as np


class History:
    """
    The record of a run. Every attribute is an array of shape (n_halos, n_nodes) with one column per grid node, written as the
    run advances, or a flag array of the same shape. ``as_dict`` returns them under the names the analysis scripts use.
    """

    _FLOAT = ("bh", "gas_gal", "gas_nuc", "gas_un", "stars_gal", "stars_nuc",
              "mdot_in", "mdot_out", "mdot_out_sn", "A_bh", "sfr_gal", "sfr_nuc", "t_ff_gal", "t_ff_nuc",
              "wind_demand", "wind_taken_agn", "wind_taken_sn", "transfer_nuc")
    _FLAG = ("limiter_nuc", "limiter_gal", "wind_cap")

    def __init__(self, n_halos: int, n_nodes: int):
        shape = (n_halos, n_nodes)
        for name in self._FLOAT:
            setattr(self, name, np.zeros(shape))
        for name in self._FLAG:
            setattr(self, name, np.zeros(shape, dtype=bool))


class Cohorts:
    """
    Memory of the gas that has arrived, one column per arrival step (the cohort).

    m          gas of each cohort still in the galaxy reservoir
    ln_jmed    ln of the median specific angular momentum of the cohort when it arrived
    F_up       fraction of the cohort's j distribution below the galaxy threshold (the upper edge of what it holds)
    F_cur      fraction below the nuclear cut reached so far (the lower edge of what it still holds)
    cut        the nuclear cut itself, ln j; it never decreases
    """

    def __init__(self, n_halos: int, n_nodes: int):
        shape = (n_halos, n_nodes)
        self.m = np.zeros(shape)
        self.ln_jmed = np.zeros(shape)
        self.F_up = np.zeros(shape)
        self.F_cur = np.zeros(shape)
        self.cut = np.full(shape, -np.inf)


class Totals:
    """Running totals over the whole run, per halo (g)."""

    def __init__(self, n_halos: int):
        self.inflow = np.zeros(n_halos)          # baryons delivered to the halo
        self.outflow = np.zeros(n_halos)         # gas removed by winds and unretained torque inflow
        self.halo_gain = np.zeros(n_halos)       # sum of the positive halo mass increments on the grid
        self.halo_clipped = np.zeros(n_halos)    # sum of the halo mass decreases that are not delivered
