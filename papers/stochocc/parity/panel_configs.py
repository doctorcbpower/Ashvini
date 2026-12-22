"""
The configurations of Stochastic_Occupation's multi-panel set (analysis/panel_run.py), written once for both sides of the comparison.

Each entry is name -> (gate, options); gate 'H2' is the mass threshold M_h >= 7e5 Msun, 'HI' is T_vir >= 1e4 K. Options (defaults in brackets):
eps_fb [0.1], rei [True: reionisation at z = 8 with the supply suppressed and the gate also needing T_vir >= 1e4 K below it], f [1: top-heavy event size
factor; the energy per explosion is f * 1e51 erg and the number per Msun of stars is divided by f], rec_frac and rec_kappa [recycling], rec_frac_Z [metals
returned], Z_IGM [mass fraction of accreted gas], closure and f_p [momentum], M_eps_cut and eps_fb_hi [coupling change above a halo mass], f_direct.
"""


def _mk(sets):
    out = {}
    for gate in ("H2", "HI"):
        for name, kw in sets:
            out[f"{gate}_{name}"] = (gate, kw)
    return out


MAIN = _mk([("base", {}), ("norei", dict(rei=False)), ("return", dict(rec_frac=0.5, rec_kappa=1.0)), ("weak", dict(eps_fb=0.01)),
            ("strong", dict(eps_fb=0.5)), ("tophv", dict(f=10.0)), ("zfloor", dict(Z_IGM=1.5e-5))])
COUPLING = {"H2_e005": ("H2", dict(eps_fb=0.05)), "H2_e03": ("H2", dict(eps_fb=0.3)),
            "H2_cut3e6_e03": ("H2", dict(eps_fb=0.3, M_eps_cut=3e6)), "H2_cut1e7_e01": ("H2", dict(eps_fb=0.1, M_eps_cut=1e7)),
            "H2_cut1e7_e03": ("H2", dict(eps_fb=0.3, M_eps_cut=1e7)), "H2_cut3e7_e03": ("H2", dict(eps_fb=0.3, M_eps_cut=3e7))}
MOMENTUM = {"H2_mom": ("H2", dict(closure="momentum", f_p=0.7625)), "HI_mom": ("HI", dict(closure="momentum", f_p=0.7625))}
METALS = {"H2_fZ50": ("H2", dict(rec_frac=0.0, rec_frac_Z=0.5, rec_kappa=1.0)), "H2_fZ100fast": ("H2", dict(rec_frac=0.0, rec_frac_Z=1.0, rec_kappa=0.3)),
          "H2_zig1e4": ("H2", dict(Z_IGM=1.5e-6)), "H2_fd100": ("H2", dict(f_direct=1.0))}
ALL = {**MAIN, **COUPLING, **MOMENTUM, **METALS}
