#!/usr/bin/env python3
"""
=============================================================================
I1 (alpha) -- is there entanglement, and does it carry the signal?
=============================================================================
Eight interventions aimed at making entanglement matter have failed: raising
the coupling, rotating the basis, XY, XXZ, Trotter alternation, two-body
Z-string readout, one-body X/Y readout, and a complete graph.  Every one of
them asked the same question -- how do we make entanglement work?

The question never asked is the other one:

    is entanglement failing to help, or does this task not need it?

Nothing measured so far separates those.  This script does, by leaving circuit
accuracy alone and quantifying the entanglement itself.  The trained circuit is
run once per molecule with `qml.state()`, and from the statevector we take

  per-qubit von Neumann entropy      how entangled each wire is with the rest
  per-bond concurrence (Wootters)    genuine two-qubit entanglement on a bond
  per-bond quantum mutual information total correlation, classical + quantum

and then ask whether those quantities predict the target at all -- a ridge on
the entanglement features against the composition residual, fitted on the
training split.

Four arms, same splits and seeds:

  E1  the trained final circuit                            the measurement
  E0  identical but alpha = 0                              Layer B removed
  E2  XY entangler, trained                                non-diagonal
  E3  var_weights = 0, zz, untrained     a reference point, not a self-test

A correction to the self-test.  Roadmap v4 section 1-2 proposes
checking that E3 has zero concurrence, "because Layer A leaves a product state
and a diagonal ZZ cannot entangle it".  That premise is false on both halves:

  * A diagonal gate can entangle.  IsingZZ(phi) = exp(-i phi Z(x)Z / 2) applied
    to a product state is entangled for generic phi -- CZ is diagonal and
    maximally entangling.  the diagonal-entangler invariance is a statement about OBSERVABLES: a diagonal
    unitary commutes with every Z-string, so it cannot move <Z-string>.  It is
    not a statement about the state.
  * Even at var_weights = 0, Layer C's CNOT chain is still there and entangles.

Measured E3 concurrence is ~0.15, which is real entanglement, not a bug.  The
self-tests actually run are S1-S3 below: a genuine product state (no entangler,
no CNOT chain, var = 0) must give exactly zero; a Bell state must give exactly
one; every reduced density matrix must have unit trace.

That correction sharpens the question rather than weakening it.  The circuit
DOES build entanglement.  What has to be established is whether that
entanglement carries anything about the target.

Reading it (the pre-registered rule):
  delta_ent ~ 0                Layer B does not even change the entanglement
  r2_ent <= 0.02               entanglement is uncorrelated with the target
  r2_ent ~ r2_ent_off          the molecule-dependent part contributes nothing
  r2_ent > 0.1 and > off       there IS signal and the readout cannot reach it
=============================================================================
"""
import argparse, os, sys
import numpy as np

from .. import core as C
import pennylane as qml


# =============================================================================
# entanglement measures
# =============================================================================

def two_qubit_rdm(psi, n, i, j):
    """Reduced density matrix of qubits (i, j).  PennyLane orders the
    statevector with wire 0 as the most significant bit, which is the same
    convention as reshaping into [2]*n and indexing axis k for wire k."""
    t = np.asarray(psi).reshape([2] * n)
    rest = [k for k in range(n) if k not in (i, j)]
    t = np.transpose(t, [i, j] + rest).reshape(4, -1)
    return t @ t.conj().T


def vn_entropy(rho):
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-12]
    return float(-(ev * np.log2(ev)).sum()) if len(ev) else 0.0


def concurrence(rho):
    """Wootters concurrence of a two-qubit state, 0 (separable) to 1."""
    Y = np.array([[0, -1j], [1j, 0]])
    YY = np.kron(Y, Y)
    R = rho @ YY @ rho.conj() @ YY
    # eigenvalues of R are real and non-negative up to numerical noise
    ev = np.sort(np.real(np.linalg.eigvals(R)))[::-1]
    ev = np.sqrt(np.clip(ev, 0.0, None))
    return float(max(0.0, ev[0] - ev[1] - ev[2] - ev[3]))


def single_qubit_entropy(psi, n, q):
    t = np.asarray(psi).reshape([2] * n)
    rest = [k for k in range(n) if k != q]
    t = np.transpose(t, [q] + rest).reshape(2, -1)
    return vn_entropy(t @ t.conj().T)


def entanglement_features(psi, n, bonds, max_bonds=30):
    """Fixed-length feature vector.  Absent bonds are padded with zeros, which
    is the right filler here: no bond means no entanglement on that slot."""
    ent = np.array([single_qubit_entropy(psi, n, q) for q in range(n)])
    con = np.zeros(max_bonds)
    mi = np.zeros(max_bonds)
    for k, b in enumerate(bonds[:max_bonds]):
        i, j = int(b[0]), int(b[1])
        rij = two_qubit_rdm(psi, n, i, j)
        con[k] = concurrence(rij)
        r4 = rij.reshape(2, 2, 2, 2)
        ri = np.trace(r4, axis1=1, axis2=3)
        rj = np.trace(r4, axis1=0, axis2=2)
        mi[k] = vn_entropy(ri) + vn_entropy(rj) - vn_entropy(rij)
    nb = max(len(bonds), 1)
    scal = np.array([ent.mean(), ent.max(), ent.sum(),
                     con.sum() / nb, con.max(), con.sum(),
                     mi.sum() / nb, mi.max(), mi.sum()])
    return np.concatenate([ent, con, mi, scal]), scal, dict(
        mean_entropy=float(ent.mean()), total_entropy=float(ent.sum()),
        max_concurrence=float(con.max()), mean_concurrence=float(con.sum() / nb),
        max_mutual_info=float(mi.max()), mean_mutual_info=float(mi.sum() / nb))


# =============================================================================
# running the trained circuit for its statevector
# =============================================================================

def state_features(tr, idx, max_bonds=30):
    """One statevector per molecule from the trained circuit."""
    dev = qml.device("default.qubit", wires=tr.arch.n_qubits)
    av = tr.comp.alpha_vec(tr.alpha)
    feats, aggs, scal = [], [], []
    for i in idx:
        tape = tr.comp.tape(i, tr.var, av, [qml.state()])
        psi = np.asarray(dev.execute((tape,))[0]).ravel()
        f, agg, s = entanglement_features(psi, tr.arch.n_qubits,
                                          tr.ds.bonds[i], max_bonds)
        feats.append(f); aggs.append(agg); scal.append(s)
    return np.array(feats), np.array(aggs), scal


def selftest(nq=6):
    """S1 product state -> 0, S2 Bell state -> 1, S3 unit-trace RDMs."""
    out, ok = [], True
    rng = np.random.default_rng(0)
    ang = rng.random(nq) * np.pi
    dev = qml.device("default.qubit", wires=nq)

    ops = [qml.RY(float(a), wires=q) for q, a in enumerate(ang)]   # product state
    psi = np.asarray(dev.execute((qml.tape.QuantumScript(ops, [qml.state()]),))[0]).ravel()
    cs = [concurrence(two_qubit_rdm(psi, nq, i, j))
          for i in range(nq) for j in range(i + 1, nq)]
    s1 = max(cs)
    # Concurrence is defined through a SQUARE ROOT of eigenvalues, so a state
    # that is a product to machine precision (amplitude error ~1e-16) shows a
    # concurrence of order sqrt(1e-16) = 1e-8.  the 1e-12 threshold
    # is not numerically reachable for this quantity; 1e-7 is.
    out.append(f"  S1 product state (RY only)      max concurrence {s1:.3e}"
               f"   {'PASS' if s1 < 1e-7 else 'FAIL'}   (sqrt of eigenvalues:"
               f" 1e-8 is the floor)")
    ok = ok and s1 < 1e-7

    ops = ([qml.Hadamard(wires=0), qml.CNOT(wires=[0, 1])]
           + [qml.Identity(wires=q) for q in range(2, nq)])
    psi = np.asarray(dev.execute((qml.tape.QuantumScript(ops, [qml.state()]),))[0]).ravel()
    c = concurrence(two_qubit_rdm(psi, nq, 0, 1))
    m = vn_entropy(two_qubit_rdm(psi, nq, 0, 1))
    out.append(f"  S2 Bell state on (0,1)          concurrence {c:.6f}"
               f"   entropy of the pair {m:.3e}   {'PASS' if abs(c - 1) < 1e-9 else 'FAIL'}")
    ok = ok and abs(c - 1) < 1e-9

    tr = abs(np.trace(two_qubit_rdm(psi, nq, 0, 2)) - 1.0)
    out.append(f"  S3 reduced density matrix trace  |tr - 1| = {tr:.3e}"
               f"   {'PASS' if tr < 1e-10 else 'FAIL'}")
    ok = ok and tr < 1e-10
    return ok, out


ARMS = [
    ("E1_zz_trained",  dict(entangler="zz", alpha=0.1, alpha_mode="bytype")),
    ("E0_alpha0",      dict(entangler="none", alpha=0.0, alpha_mode="fixed")),
    ("E2_xy_trained",  dict(entangler="xy", alpha=0.1, alpha_mode="bytype")),
    ("E3_untrained_zz", dict(entangler="zz", alpha=0.1, alpha_mode="fixed",
                             train_var=False)),
]


def job(config, seed, split, epochs, rounds):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    nq = C.qubits_for(config)
    cache, rows, feats = {}, [], {}
    for name, kw in ARMS:
        ep = 0 if kw.get("train_var") is False else epochs
        arch = C.Arch(n_qubits=nq, n_rounds=rounds, epochs=ep,
                      readout_scaler=True, canonical_order=True,
                      types_from_train=True, **kw)
        row, tr, _ = C.run_arm(config, arch, seed=seed, split_level=split,
                               ds_cache=cache, extra=dict(arm=name))
        ds = tr.ds
        F, A, scal = state_features(tr, np.arange(len(ds.mols)))
        feats[name] = F

        trn, te = ds.train_idx, ds.test_idx

        def ridge_r2(X):
            """Held-out R^2 of a ridge on the given entanglement features.

            Columns that are constant on the TRAINING split are dropped first.
            The per-bond block is padded to a fixed 30 slots, so a slot only
            some molecules reach is constant in train and non-constant in test;
            standardising such a column divides by a scale of 1 and hands the
            ridge an arbitrarily large input, which is what produced R^2 of
            -7 to -122 before this guard."""
            keep = X[trn].std(0) > 1e-6 * max(X[trn].std(0).max(), 1e-12)
            if keep.sum() == 0:
                return np.nan, np.nan
            Xk = X[:, keep]
            sc = StandardScaler().fit(Xk[trn])
            Xtr, Xte = sc.transform(Xk[trn]), sc.transform(Xk[te])
            from sklearn.linear_model import Ridge
            a1 = float(r2_score(ds.y_target[te],
                                Ridge(alpha=1.0).fit(Xtr, ds.y_target[trn]).predict(Xte)))
            acv = float(r2_score(ds.y_target[te],
                                 RidgeCV(alphas=np.logspace(-3, 3, 13))
                                 .fit(Xtr, ds.y_target[trn]).predict(Xte)))
            return a1, acv

        r2fix, r2cv = ridge_r2(F)
        # The number the entanglement R^2 has to be read against: what the
        # circuit's OWN readout features (<Z_q>) explain on the same split.
        # r2_ent alone is not evidence that entanglement carries signal -- the
        # entanglement is a function of the same encoding angles that already
        # predict the target.  What matters is whether it carries MORE than the
        # readout already reaches.
        Zf = tr.features(np.arange(len(ds.mols)))
        r2_readout, _ = ridge_r2(Zf)
        # the scalar block is permutation invariant and needs no padding, so it
        # is the cleaner test of "do the entanglement magnitudes predict?"
        r2agg, r2agg_cv = ridge_r2(A)

        from scipy import stats
        rho = 0.0
        for k in range(F.shape[1]):
            if F[trn, k].std() > 1e-10:
                rr = stats.spearmanr(F[trn, k], ds.resid[trn]).statistic
                if np.isfinite(rr):
                    rho = max(rho, abs(rr))
        agg = {k: float(np.mean([s[k] for s in scal])) for k in scal[0]}
        r2 = max(r2fix, r2agg)
        rows.append(dict(config=config, seed=seed, arm=name, mae=row["mae"],
                         n_train=len(trn), n_test=len(te),
                         r2_ent=r2, r2_ent_ridge1=r2fix, r2_ent_cv=r2cv,
                         r2_ent_agg=r2agg, r2_ent_agg_cv=r2agg_cv,
                         r2_readout=r2_readout,
                         max_abs_spearman=float(rho), **agg))
        print(f"    {config} s{seed} {name:16s} MAE {row['mae']:.3f}  "
              f"r2(all) {r2fix:+.3f} r2(agg) {r2agg:+.3f} "
              f"r2(readout) {r2_readout:+.3f} |rho| {rho:.3f}  "
              f"maxC {agg['max_concurrence']:.3e}",
              flush=True)

    for r in rows:
        base = feats["E0_alpha0"]
        r["delta_ent"] = float(np.abs(feats[r["arm"]] - base).mean())
        r["r2_ent_off"] = [x["r2_ent"] for x in rows if x["arm"] == "E0_alpha0"][0]
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="B5,B3,A1")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--split", default="molecule")
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)

    configs = a.configs.split(",")
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    args = [(c, s, a.split, a.epochs, a.rounds) for c in configs for s in seeds]

    print("=" * 78)
    print(f"  I1 -- entanglement quantified, and regressed on the target")
    print(f"  configs {configs}   seeds {len(seeds)}")
    print("=" * 78)
    rows = C.parallel_jobs(job, args, a.jobs, desc="I1")
    C.write_csv(os.path.join(a.out, "I1_entanglement_signal.csv"), rows)

    # ---- self-test ----
    ok, lines = selftest()
    txt = ["I1 self-test -- the entanglement measurement code", "",
           "An earlier protocol proposed checking that the untrained circuit with a",
           "diagonal entangler has zero concurrence.  That premise is wrong:",
           "IsingZZ is diagonal but still entangling (so is CZ), and Layer C's",
           "CNOT chain is present even at var_weights = 0.  the diagonal-entangler invariance constrains the",
           "OBSERVABLE, not the state.  The tests below are the ones that must",
           "hold.", ""] + lines
    e3 = [r for r in rows if r["arm"] == "E3_untrained_zz"]
    if e3:
        txt += ["",
                f"  reference: untrained zz circuit, max concurrence "
                f"{max(r['max_concurrence'] for r in e3):.3e}",
                "  (real entanglement from IsingZZ and the CNOT chain, not a bug)"]
    txt += ["", f"  -> {'PASS' if ok else 'FAIL -- the measurement code is wrong'}"]
    print("\n" + "\n".join(txt))
    with open(os.path.join(a.out, "I1_selftest.txt"), "w") as fh:
        fh.write("\n".join(txt) + "\n")
    if not ok:
        print("\n  Everything below is meaningless until this passes.")

    by = {}
    for r in rows:
        by.setdefault((r["config"], r["arm"]), []).append(r)
    print("\n" + "=" * 78)
    print("  I1 -- does Layer B change the entanglement, and does it predict?")
    print("=" * 78)
    print(f"  {'config':<8}{'arm':<17}{'MAE':>8}{'delta_ent':>11}{'r2_ent':>9}"
          f"{'r2 agg':>9}{'r2 readout':>12}{'max C':>11}{'|rho|':>8}")
    for c in configs:
        for name, _ in ARMS:
            rs = by.get((c, name), [])
            if not rs:
                continue
            g = lambda k: np.mean([r[k] for r in rs])
            print(f"  {c:<8}{name:<17}{g('mae'):>8.3f}{g('delta_ent'):>11.2e}"
                  f"{g('r2_ent_ridge1'):>9.3f}{g('r2_ent_agg'):>9.3f}"
                  f"{g('r2_readout'):>12.3f}{g('max_concurrence'):>11.2e}"
                  f"{g('max_abs_spearman'):>8.3f}")
        print()

    print("=" * 78)
    print("  Verdict (the pre-registered rule)")
    print("=" * 78)
    for c in configs:
        e1 = by.get((c, "E1_zz_trained"), []); e0 = by.get((c, "E0_alpha0"), [])
        e2 = by.get((c, "E2_xy_trained"), [])
        if not (e1 and e0):
            continue
        d = np.mean([r["delta_ent"] for r in e1])
        r1 = np.mean([r["r2_ent_agg"] for r in e1])
        r0 = np.mean([r["r2_ent_agg"] for r in e0])
        r2x = np.mean([r["r2_ent_agg"] for r in e2]) if e2 else np.nan
        rro = np.mean([r["r2_readout"] for r in e1])
        if d < 1e-12:
            v = "Layer B does not change the entanglement at all"
        elif r1 <= 0.02:
            v = "entanglement is UNCORRELATED with the target -> section 4-a"
        elif abs(r1 - r0) < 0.02:
            v = "entanglement present, but its molecule-dependent part adds nothing"
        elif r1 > rro:
            v = ("entanglement carries MORE than the readout reaches "
                 "-> experiment beta")
        else:
            v = ("entanglement carries real but LESS information than the "
                 "readout already extracts -> no headroom in the observable")
        print(f"  {c:<6} delta_ent {d:.2e}   r2_ent(zz) {r1:+.3f}   "
              f"r2_ent(off) {r0:+.3f}   r2_ent(xy) {r2x:+.3f}   "
              f"r2_readout {rro:+.3f}\n         -> {v}")


if __name__ == "__main__":
    main()
