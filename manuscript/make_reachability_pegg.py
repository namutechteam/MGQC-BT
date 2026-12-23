#!/usr/bin/env python3
"""The scaling test of Fig. 1b applied to the circuit of Pegg, Okadome Valencia
and Wu (arXiv:2607.13737, Sec. II-B1), re-implemented from the paper's text:

    RY(theta_atom[A]) on every heavy-atom qubit            (4 shared angles)
    for every bond (i, j) of type T:  CZ(i, j); RZ(theta_bond[T]) on i and on j
    RX(phi1_q) RY(phi2_q) on every qubit                   (learnable)
    <Z_q> on every qubit -> LayerNorm -> linear classifier

The bond layer (CZ and RZ) is diagonal in the computational basis.  Freezing
everything except theta_bond, scaling theta_bond over nine orders of magnitude
and recording the largest change in any <Z_q> shows whether the bond
parameters can reach the readout, and through which gate.  Nothing is fitted.

    python3 make_reachability_pegg.py > ../results/reachability_pegg.json
"""
import json, sys
import numpy as np
import pennylane as qml

# the five-node graph of Fig. 1a, read as a heavy-atom graph: C, C, O, N, N
N = 5
ATOM = [0, 0, 1, 2, 2]                          # index into theta_atom (C, O, N, F)
BONDS = [(0, 1, 0), (1, 2, 1), (0, 3, 0), (0, 4, 2)]   # (i, j, bond type: single, double, aromatic)
SCALES = np.logspace(-4.5, 4.5, 25)
rng = np.random.default_rng(7)
THETA_ATOM = rng.uniform(0, 2 * np.pi, 4)       # the paper's initialisation, U[0, 2pi]
THETA_BOND = rng.normal(0, 0.01, 4)             # the paper's initialisation, N(0, 0.01)
PHI = rng.normal(0, 0.01, (N, 2))               # the paper's initialisation, N(0, 0.01)
PHI_TRAINED = rng.uniform(-np.pi, np.pi, (N, 2))  # a generic trained-scale draw

dev = qml.device("default.qubit", wires=N)


def circuit(scale, phi, tail=None):
    for q in range(N):
        qml.RY(THETA_ATOM[ATOM[q]], wires=q)
    for (i, j, t) in BONDS:
        qml.CZ(wires=[i, j])
        qml.RZ(THETA_BOND[t] * scale, wires=i)
        qml.RZ(THETA_BOND[t] * scale, wires=j)
    if phi is not None:
        for q in range(N):
            qml.RX(phi[q, 0], wires=q)
            qml.RY(phi[q, 1], wires=q)
    if tail == "cnot":
        for q in range(N - 1):
            qml.CNOT(wires=[q, q + 1])
    return [qml.expval(qml.PauliZ(q)) for q in range(N)]


qnode = qml.QNode(circuit, dev)


def sweep(phi, tail=None):
    vals = np.array([qnode(s, phi, tail) for s in SCALES])
    return float(np.max(np.abs(vals - vals[0])))


out = {
    "paper": "Pegg, Okadome Valencia & Wu, arXiv:2607.13737, Sec. II-B1 (Iso-QGNN)",
    "test": "max |d<Z_q>| over theta_bond scaled across 10^-4.5 .. 10^4.5, everything else frozen",
    "scales": [float(SCALES[0]), float(SCALES[-1])],
    "arrangements": {
        "bond layer only, no RX/RY (phi absent)":                     sweep(None),
        "bond layer, RX/RY at the paper's init N(0, 0.01)":            sweep(PHI),
        "bond layer, RX/RY at a trained-scale draw U(-pi, pi)":        sweep(PHI_TRAINED),
        "bond layer, no RX/RY, CNOT chain before measurement":         sweep(None, "cnot"),
    },
}
# how the response grows with the rotation the circuit applies after the bond layer
resp = {}
for amp in (0.01, 0.1, 0.5, 1.0):
    resp[amp] = sweep(PHI_TRAINED * amp / np.pi)
out["response_vs_rotation_amplitude(rad)"] = {str(k): v for k, v in resp.items()}
print(json.dumps(out, indent=2))
for k, v in out["arrangements"].items():
    print(f"  {k:62s} {v:.3e}", file=sys.stderr)
for k, v in out["response_vs_rotation_amplitude(rad)"].items():
    print(f"  RX/RY amplitude {k:>5s} rad -> max |d<Z>| {v:.3e}", file=sys.stderr)
