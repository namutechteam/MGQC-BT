"""The experiments the manuscript reports, one module each.

`REGISTRY` maps the name used on the command line to the module that runs it,
what it does, and which manuscript items its output feeds. It is the index for
`python -m mgqc list`, and it is the list a reader should work from when
checking that a number in the paper came from somewhere.

Modules are imported lazily so that a missing optional dependency -- torch, for
instance, which only the classical baselines need -- cannot stop the rest from
running.
"""
import importlib
from collections import namedtuple

Experiment = namedtuple("Experiment", "module summary produces manuscript")

REGISTRY = {
    "accuracy": Experiment(
        "accuracy",
        "Main comparison across the seven configurations",
        "E1_sevenconfig_*.csv, E1_alpha_learned_*.csv",
        "Table 1, Table 2, Figs 2-4, Supp. Tables 8, 9, 14"),
    "classical": Experiment(
        "classical",
        "Parameter-matched classical message-passing models",
        "E2_classical_equivalent_*.csv",
        "Methods, Supp. Table 7, Fig. 7"),
    "schnet": Experiment(
        "schnet",
        "SchNet reference at 61,697 parameters",
        "H3_gnn_baseline.csv",
        "Supp. Table 7, Fig. 7"),
    "isomer": Experiment(
        "isomer",
        "Within-isomer-group discrimination and top-1 selection",
        "H4_stratified.csv",
        "Fig. 5, Supp. Table 5"),
    "targets": Experiment(
        "targets",
        "HOMO-LUMO gap and dipole moment",
        "N1_alt_targets_*.csv",
        "Fig. 6, Supp. Tables 6, 12"),
    "entanglement": Experiment(
        "entanglement",
        "Concurrence and mutual information of the trained circuit",
        "I1_entanglement_signal.csv",
        "Supp. Table 11"),
    "bondcut": Experiment(
        "bondcut",
        "Bond-order threshold sensitivity, with a randomized control at each cut",
        "N2_bondcut_sensitivity.csv",
        "Supp. Table 10"),
    "bondcut-cv": Experiment(
        "bondcut_cv",
        "Threshold selected by cross-validation inside the training split",
        "N2b_cut_cv.csv",
        "Methods, bond typing"),
    "tuning": Experiment(
        "tuning",
        "Hyper-parameter grids for the circuit and both baselines",
        "N3_baseline_tuning_*.csv",
        "Supp. Table 13"),
    "optimizer": Experiment(
        "optimizer",
        "Adjoint + Adam against the simultaneous-perturbation loop",
        "G0_training_recovery.csv",
        "Discussion, training"),
    "entangler": Experiment(
        "entangler",
        "Alternative entangling generators: XY, XXZ, Trotterized transverse field",
        "G1_entangler.csv",
        "Results, contribution of the quantum structure"),
    "angles": Experiment(
        "angles",
        "Distribution of the coupling angle actually applied to each bond",
        "R5_theta_summary.csv",
        "Supp. Table 15"),
    "angle-scan": Experiment(
        "angle_scan",
        "Coupling angle scaled out of the perturbative regime",
        "R7_theta_scan_*.csv",
        "Discussion, Supp. Table 16"),
    "chemistry": Experiment(
        "chemistry",
        "Do the learned coefficients line up with electronegativity and bond enthalpy",
        "R11_chemistry.csv",
        "Results, Fig. 4b, Supp. Table 18"),
    "grouping": Experiment(
        "grouping",
        "What the parameter-sharing groups are indexed by",
        "R10_grouping_*.csv",
        "Results, Supp. Table 17"),
    "grouping-verdict": Experiment(
        "grouping_verdict",
        "Pre-registered decision rules for the grouping experiment",
        "R10_verdict.txt",
        "Results, chemical alignment"),
}


def load(name):
    """Import the module behind a registry name."""
    if name not in REGISTRY:
        raise KeyError(name)
    return importlib.import_module(f".{REGISTRY[name].module}", __name__)
