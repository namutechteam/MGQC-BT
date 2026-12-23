#!/usr/bin/env python3
"""
=============================================================================
R7 -- how many orders does the readout respond to the coupling in?
=============================================================================
Measuring MAE at a larger theta_scale does not by itself show that the circuit
left the perturbative regime.  This module measures the response directly:
freeze the trained var and alpha, sweep ONLY a global multiplier on the
coupling, and read the log-log slope of how far the readout features move.

Why not "departure from a linear extrapolation": at n_rounds = 1 the state
reaching the coupling layer is real and the readout is diagonal, so the
first-order term vanishes by symmetry and the exponent is 2 even at tiny
angles.  A local power-law exponent handles both cases without assuming which
one applies.

MEASURED on a 5-qubit toy (`selftest` below), asymptotically as s -> 0:

    rounds   variational RZ   exponent
    1        no               2.000
    1        yes              2.000
    3        no               2.000
    3        yes              1.000

So the first-order term survives only when a PHASE is already present when the
coupling layer acts -- which needs both an RZ and at least two rounds, since in
round 1 the coupling still sees a real state.  The production circuit has both
(Layer C applies RY and RZ every round, n_rounds = 3), so its asymptotic order
is 1.

TWO EXPONENTS ARE REPORTED, and they answer different questions:

  `exponent_asymptotic`  measured at s = 0.01, far inside the perturbative
                         regime.  This is the STRUCTURAL order of the response
                         (1 or 2) and should not move with theta_scale.
  `response_exponent`    measured at the circuit's own operating point, s = 1.
                         This is the one the R7 bands apply to.  It falls below
                         the asymptotic value as the response bends over: on
                         the toy, 1.000 -> 0.991 -> 0.936 -> 0.789 -> 0.465 as
                         the multiplier goes 0.001 -> 0.1 -> 0.5 -> 1 -> 2.

  exponent ~ 1     linear response -- performance differences here are NOT
                   caused by non-linearity
  1.3 .. 1.8       leaving the perturbative regime
  < 0.9            saturating; information starting to fold

theta = factor * alpha is linear in alpha, so multiplying the per-type vector
by k multiplies every entangling angle by k.  The probe therefore needs no
recompilation -- and it must bypass `alpha_vec`'s RMS normalisation, which is
what `Trainer.features_vec` is for.
=============================================================================
"""
import numpy as np


def response_exponent(feats_fn, s=1.0, ratio=2.0):
    """Local power-law exponent of |f(s) - f(0)| in s.

    feats_fn(mult) -> array : readout features with the coupling scaled by
    `mult` (mult = 1 is the circuit as trained).
    """
    f0 = np.asarray(feats_fn(0.0), float)
    d_lo = np.linalg.norm(np.asarray(feats_fn(s / ratio), float) - f0)
    d_hi = np.linalg.norm(np.asarray(feats_fn(s), float) - f0)
    if d_lo <= 0 or d_hi <= 0:
        return float("nan")
    return float(np.log(d_hi / (d_lo + 1e-300)) / np.log(ratio))


def perturbative_strength(feats_fn, s=1.0):
    """How large the coupling's effect is, relative to the uncoupled output."""
    f0 = np.asarray(feats_fn(0.0), float)
    return float(np.linalg.norm(np.asarray(feats_fn(s), float) - f0)
                 / (np.linalg.norm(f0) + 1e-12))


def probe(trainer, idx, ratio=2.0):
    """Both diagnostics for one trained circuit, at its own operating point.

    `idx` should be the test split -- the probe must not read training labels,
    and it reads no labels at all, only <Z>.
    """
    base = trainer.comp.alpha_vec(trainer.alpha)      # what the circuit uses

    def feats_fn(mult):
        return trainer.features_vec(idx, base * float(mult))

    return dict(response_exponent=response_exponent(feats_fn, 1.0, ratio),
                exponent_asymptotic=response_exponent(feats_fn, 0.01, ratio),
                perturbative_strength=perturbative_strength(feats_fn, 1.0),
                perturbative_strength_lo=perturbative_strength(feats_fn, 0.5),
                exponent_ratio=ratio)


def selftest():
    """The four asymptotic orders the docstring tabulates, on a 5-qubit toy.

    Measured at s = 0.01, inside the perturbative regime, where the structural
    order is exposed.  At the operating point s = 1 the same circuits read
    lower (2.000 and 0.789) because the response has already begun to bend --
    which is the effect R7 exists to detect, not an error.
    """
    import pennylane as qml
    NQ, EDGES = 5, [(0, 1), (1, 2), (0, 3), (0, 4)]
    ENC = np.array([0.7, 1.3, 2.1, 0.4, 1.8])
    dev = qml.device("default.qubit", wires=NQ)
    rng = np.random.default_rng(7)
    var = rng.normal(size=(NQ, 2)) * 0.4

    def make(rounds, with_rz):
        @qml.qnode(dev)
        def f(mult):
            for q in range(NQ):
                qml.RY(ENC[q], wires=q)
            for _ in range(rounds):
                for (i, j) in EDGES:
                    qml.IsingZZ(0.05 * mult, wires=[i, j])
                for q in range(NQ):
                    qml.RY(var[q, 0], wires=q)
                    if with_rz:
                        qml.RZ(var[q, 1], wires=q)
            return [qml.expval(qml.PauliZ(q)) for q in range(NQ)]
        return lambda m: np.array(f(m))

    cases = [("1 round,  no RZ", 1, False, 2.0),
             ("1 round,  RZ   ", 1, True,  2.0),
             ("3 rounds, no RZ", 3, False, 2.0),
             ("3 rounds, RZ   ", 3, True,  1.0)]
    ok = True
    print("  asymptotic (s = 0.01):")
    for lbl, r, rz, want in cases:
        e = response_exponent(make(r, rz), 0.01)
        good = abs(e - want) < 0.05
        ok &= good
        print(f"    {lbl}  exponent = {e:.3f}   expect {want:.1f}   "
              f"{'ok' if good else 'FAIL'}")
    print("  at the operating point (s = 1), for contrast:")
    for lbl, r, rz, _ in cases[::3]:
        print(f"    {lbl}  exponent = {response_exponent(make(r, rz), 1.0):.3f}")
    print("  selftest:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if selftest() else 1)
