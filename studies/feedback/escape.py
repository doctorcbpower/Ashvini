"""
Predicted escape fractions (processes/escape.py) for two isolated-disc tests, made before the discs are simulated.

    python -m studies.feedback.escape

Each disc takes its gas mass and metallicity from the model (default configuration with reion.form "equilibrium", trees narrow_40):
the median of the haloes within 0.25 dex of the mass. Run `python -m studies.feedback.ladder isolate` first if the trees are not cached. Writes
OUT/escape_discs.json.
"""
import json
import warnings

import numpy as np

from ashvini import config, utils
from ashvini.components.escape import HALF_MASS_IN_SCALE_LENGTHS, EscapeDiagnostic
from ashvini.components.disc import scale_length_kpc
from ashvini.constants import Z_SUN, pc_cm
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes import escape, halo

from .common import OUT

DISCS = ((4.0, 8.6), (0.0, 10.0))                        # (z, log10 halo mass)
# name: (turbulent sigma_1D km/s, sound speed km/s, forcing b)
CASES = {"warm (fiducial)": (10, 10, 0.5), "warm, compressive": (10, 10, 1.0), "cold, solenoidal": (10, 1, 1 / 3),
         "cold": (10, 1, 0.5), "cold, compressive": (10, 1, 1.0)}
WIDTHS = (0.5, 1.0, 1.5, 2.0)


def disc_inputs(cfg):
    """[(z, log M_h, gas mass, gas metal mass)] from a run of the model on the narrow_40 trees."""
    d = np.load(OUT / "trees" / "narrow_40.npz")
    hm, z = d["hm"], d["z"]
    rate = np.maximum(np.gradient(hm, utils.time_at_z(z), axis=1), 0.0)
    state, _ = GridIntegrator(cfg).run(hm, rate, z)
    out = []
    for z_disc, log_mass in DISCS:
        j = int(np.argmin(np.abs(z - z_disc)))
        k = (np.abs(np.log10(np.maximum(hm[:, j], 1.0)) - log_mass) < 0.25) & (state.gas_mass[:, j] > 0)
        if k.sum() < 5:
            raise SystemExit(f"fewer than 5 haloes at z = {z_disc}, log M = {log_mass}")
        gas = np.median(state.gas_mass[k, j])
        out.append((z_disc, log_mass, gas, gas * np.median(state.gas_metals[k, j] / state.gas_mass[k, j])))
    return out


def main():
    warnings.filterwarnings("ignore")
    cfg = config.override(**{"reion.form": "equilibrium"})
    results = []
    for z, log_mass, gas, metals in disc_inputs(cfg):
        M = 10.0 ** log_mass
        base = EscapeDiagnostic(cfg).evaluate(M, z, gas, metals)
        disc = {"z": z, "log_halo_mass": log_mass, "gas_mass_Msun": float(gas), "metallicity_Zsun": float(metals / gas / Z_SUN),
                "half_mass_radius_kpc": float(HALF_MASS_IN_SCALE_LENGTHS * scale_length_kpc(M, z, cfg)),
                "v_esc_kms": float(halo.v_esc_cms(M, z) / 1e5), "n_H": float(base["n_H"]),
                "half_height_pc": float(base["column"] / base["n_H"] / pc_cm), "column_cm2": float(base["column"]),
                "critical_column_cm2": float(base["critical_column"]), "eta_momentum": float(base["eta_momentum"]),
                "eta_energy": float(base["eta_energy"])}
        disc["cases"] = {}
        for name, (sigma, c_s, b) in CASES.items():
            r = EscapeDiagnostic(cfg, sigma_turb_kms=sigma, sound_speed_kms=c_s, b=b).evaluate(M, z, gas, metals)
            disc["cases"][name] = {"mach": float(escape.mach_number(sigma, c_s)), "width": float(r["width"]),
                                   "f_esc": float(r["f_esc"]), "eta": float(r["eta"])}
        disc["f_esc_at_width"] = {str(s): float(escape.escape_fraction(base["critical_column"], base["column"], s)) for s in WIDTHS}
        results.append(disc)

        print(f"\nz = {z:g}, log M_h = {log_mass}")
        for key, value in disc.items():
            if key not in ("z", "log_halo_mass", "cases", "f_esc_at_width"):
                print(f"  {key:24s} {value:.3g}")
        for name, c in disc["cases"].items():
            print(f"  {name:20s} Mach {c['mach']:5.1f}  s {c['width']:.2f}  f_esc {c['f_esc']:.2g}  eta {c['eta']:.3g}")
        print("  f_esc at s =", {k: f"{v:.2g}" for k, v in disc["f_esc_at_width"].items()})
    (OUT / "escape_discs.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
