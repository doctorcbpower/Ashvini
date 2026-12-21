"""
The result sets of the manuscript, one entry each.

``engine``  who makes the published numbers today: "stochocc" (the original engine) or "ashvini".
``parity``  how far Ashvini reproduces them: "verified" (compared, inside the gates of verify_panel.py), "partial" (some configurations
            compared), "none" (no Ashvini equivalent yet; see ``needs``).
``reads``   the stochocc results directory (relative to the stochocc repository) that holds the published data.
``items``   the manuscript figures, tables and sections that read it (numbering as in docs/manuscript_reproduction.md of stochocc).

Moving a result set from engine "stochocc" to "ashvini" is the hybrid's one-way step: it needs parity "verified" first.
"""
from __future__ import annotations

RESULT_SETS = [
    dict(id="P1_main", reads="results/P1_main", items=["Fig. 1", "Fig. 2", "Table 2", "Sec. 4.1"], engine="stochocc", parity="partial",
         command="python analysis/prod.py main <shard> <nshards>",
         note="Atomic-gate production set. Ashvini reproduces the presets main_Z014, scan_kroupa, scan_chabrier, scan_salp_nuK, scan_wind0.5, "
              "scan_wind2.0, scan_rei8 and scan_rei6 (docs/STOCHOCC_PARITY.md). The stored P1 results reproduce bit for bit under stochocc's "
              "start-of-substep supply rule.",
         needs=["main_texp: compare at scale on OzSTAR (submit_presets_p1.sbatch); smooth control already agrees to 0.04% on 3 histories"]),
    dict(id="P1_variants", reads="results/P1_clipoff, results/P1_linear, results/P1_scan_kscale{2,4,8}", items=["Fig. 2", "Table 2"],
         engine="stochocc", parity="partial", command="python analysis/prod.py <preset> <shard> <nshards>",
         note="Implemented in Ashvini as events.clip_reservoir (clipoff), events.linear_signed (linear) and sn.event_size_factor with sn.E_SN_erg (kscale). "
              "Smooth controls agree with stochocc to 0.01-0.04% for clipoff, kscale4 and linear at eps 0.1 and 0.01, but linear at eps 0.5 on history 4009 is 5% high "
              "(3.20e6 against 3.04e6 Msun, both converged in the step); the cause is not found.",
         needs=["compare clipoff, scan_kscale{2,4,8} and linear at scale on OzSTAR (submit_presets_p1.sbatch)", "linear control at eps 0.5"]),
    dict(id="panel_hpc2", reads="results_hpc2", items=["Fig. 3", "Table 3", "Table 4", "Table 5", "Sec. 4.2", "Sec. 4.3", "Sec. 4.4"],
         engine="stochocc", parity="verified",
         command="PANEL_MFACTOR=1.4663 PANEL_OUT=results_hpc2 python analysis/panel_run.py <shard> <nshards> 48 8 17",
         note="14 configurations, H2 and HI gates. Verified on the 48-tree Ashvini panel (7 configurations per gate), which uses the same trees and configurations but 16 masses per redshift against the published 17.",
         needs=[]),
    dict(id="panel_coupling", reads="results_coupling", items=["Fig. 3", "Table 3", "Sec. 4.3"], engine="stochocc", parity="verified",
         command="PANEL_SET=coupling PANEL_MFACTOR=1.4663 PANEL_OUT=results_coupling python analysis/panel_run.py <shard> <nshards> 24 8 17",
         note="Couplings 0.05, 0.3 and the mass-dependent coupling cut-off. Verified on the 48-tree panel, not on the published 24-tree set.", needs=[]),
    dict(id="panel_momentum", reads="results_mom", items=["Table 4", "Sec. 4.4"], engine="stochocc", parity="verified",
         command="PANEL_SET=momentum PANEL_OUT=results_mom python analysis/panel_run.py <shard> <nshards> 12 6 8",
         note="Verified on the 48-tree panel (H2_mom, HI_mom); the published momentum set uses a smaller grid (12 trees, 6 realisations), which was not run.", needs=[]),
    dict(id="panel_metals", reads="results_metals, results_zig2e5", items=["Sec. 4.5", "Table 6"], engine="stochocc", parity="verified",
         command="PANEL_SET=metals PANEL_MFACTOR=1.4663 PANEL_OUT=results_metals python analysis/panel_run.py <shard> <nshards> 24 8 17",
         note="Metal retention variants. Ashvini's stellar metallicity agrees with stochocc's to 0.15% in the median; the heavy-tailed fZ100fast "
              "control differs by up to 31% on one tree (H2_fZ100fast), unexplained. Verified on the 48-tree panel, not on the published tree set.", needs=[]),
    dict(id="event_collapse", reads="results_evt", items=["Fig. 4", "Sec. 4.3"], engine="stochocc", parity="none",
         command="python analysis/event_collapse.py <shard> <nshards>", note="", needs=["event-level outputs (N_act)"]),
    dict(id="ablation", reads="results_abl", items=["Sec. 5.4"], engine="stochocc", parity="none",
         command="python analysis/ablation_ladder.py <shard> <nshards>", note="", needs=["ablation switches"]),
    dict(id="toy", reads="results_toy", items=["Sec. 5.1"], engine="stochocc", parity="none",
         command="python analysis/toy_model.py results_toy toy", note="", needs=["constant-supply toy reservoir"]),
    dict(id="occupation_shmr", reads="results/OCC, OCCV, SHMR, MGATE, CHEMSHMR", items=["Sec. 4.4", "Table 6"], engine="stochocc",
         parity="none", command="analysis/occupation_run.py, shmr_run.py, mgate_run.py", note="",
         needs=["occupation, scatter and SHMR outputs"]),
    dict(id="tree_tests", reads="results/ZH, MRES, BDTRACK", items=["Sec. 2.1"], engine="stochocc", parity="none",
         command="analysis/zh_run.py, mres_test.py, median_track_run.py", note="", needs=["Zhang & Hui tree adapter"]),
]


def by_id(i):
    return next(r for r in RESULT_SETS if r["id"] == i)


def summary():
    """Counts by parity status, for the status line of REPRODUCE.md."""
    out = {}
    for r in RESULT_SETS:
        out[r["parity"]] = out.get(r["parity"], 0) + 1
    return out
