"""
Halo histories for Menon & Power 2024: PCH08 main-progenitor trees, 100 per halo mass, over 5 <= z <= 25.

The paper (Sec. 2.2) samples each history at redshifts equally spaced in ln a, fits a smooth interpolant and differentiates it for the
accretion rate. The same here: the trees (ashvini.trees.pch08_main_branch, adaptive step, seeded) are read at ``n_nodes_log_a``
redshifts, a monotone cubic (PCHIP) of ln m_h against ln a joins them, and it is sampled on a grid of ``n_steps`` uniform time steps. The rate
of a step is the mass it adds divided by its length. The number of ln a nodes is not stated in the paper.

The published Figure 1 appears to show not this rate but the mass added per unit redshift, |dm_h/dz|, labelled Msun/Gyr (it is about
0.2 m_h at z = 5, several times below dm_h/dt). ``rate_is="per_redshift"`` gives that quantity; "per_time" is the accretion rate.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

from ashvini import utils
from ashvini.paths import foraois_config, foraois_root, output_dir
from ashvini.trees import pch08_main_branch
from paper_drivers.provenance import git_state, sha256_obj


def raw_trees(M0, settings):
    """(halo_masses (n_trees, n), redshifts (n,), chronological), built once and cached under the output root."""
    m_res = max(settings["m_res_over_M0"] * M0, settings["m_res_floor_msun"])
    build = dict(M0=float(M0), n_trees=settings["n_trees"], z0=settings["z0"], z_max=settings["z_max"], m_res_msun=m_res,
                 dz_grid=settings["dz_tree"], seed0=settings["seed0"], target_nupper=settings["target_nupper"])
    commit = git_state(foraois_root(), ("src", "config"))["commit"]
    path = output_dir("menon2024", "trees") / f"trees_{sha256_obj(dict(build, config=settings['config'], foraois=commit))[:16]}.npz"
    if not path.is_file():
        hm, z, stats = pch08_main_branch.build_main_branches(
            foraois_config(settings["config"]), build["M0"], build["n_trees"], z0=build["z0"], z_max=build["z_max"],
            m_res_msun=m_res, dz_grid=build["dz_grid"], seed0=build["seed0"], target_nupper=build["target_nupper"])
        np.savez_compressed(path, halo_masses=hm, redshifts=z, stats=stats)
    with np.load(path) as f:
        return f["halo_masses"], f["redshifts"]


def histories(M0, settings, n_steps, rate_is="per_time"):
    """(halo_mass, halo_mass_rate, redshift) on the model's time grid; the rate is per Gyr, or per unit redshift (see above)."""
    hm, z = raw_trees(M0, settings)
    a = np.exp(np.linspace(-np.log1p(settings["z_max"]), -np.log1p(settings["z0"]), settings["n_nodes_log_a"]))
    z_nodes = 1.0 / a - 1.0
    z_nodes[0], z_nodes[-1] = settings["z_max"], settings["z0"]
    t_tree, t_nodes = utils.time_at_z(z), utils.time_at_z(z_nodes)
    at_nodes = np.array([np.interp(t_nodes, t_tree, row) for row in hm])
    t = np.linspace(t_nodes[0], t_nodes[-1], n_steps)
    z_t = utils.z_at_time(t)
    x_nodes, x = -np.log1p(z_nodes), -np.log1p(z_t)                                   # ln a
    mass = np.zeros((len(hm), n_steps))
    for i, row in enumerate(at_nodes):
        first = int(np.argmax(row > 0))                                                 # zero until the main branch is resolved
        born = x >= x_nodes[first]
        mass[i, born] = np.exp(PchipInterpolator(x_nodes[first:], np.log(row[first:]))(x[born]))
    step = {"per_time": np.diff(t), "per_redshift": -np.diff(z_t)}[rate_is]
    rate = np.where(mass[:, :-1] > 0, np.diff(mass, axis=1), 0.0) / step               # no spike as a halo first appears
    rate = np.concatenate([rate, rate[:, -1:]], axis=1)
    return mass, np.maximum(rate, 0.0), z_t
