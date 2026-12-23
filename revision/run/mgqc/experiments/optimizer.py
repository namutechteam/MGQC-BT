#!/usr/bin/env python3
"""
=============================================================================
G0 -- training recovery
=============================================================================
the inoperative SPSA loop (the circuit audit) measured that 100 epochs of SPSA leave the
model indistinguishable from one whose variational parameters were never moved
off zero: B3 0.782 vs 0.785, B5 0.690 vs 0.688.  Every encoding and readout
experiment so far therefore ran on top of a circuit that does not learn.

This script re-measures that with analytic gradients in place.  Five arms per
(config, seed):

  zero      | published   var_weights = 0, no optimiser        (control)
  spsa      | published   the published loop, faithfully reproduced
  adam      | published   adjoint gradients + Adam             (the fix)
  zero      | scaled      control, with the readout standardised
  adam      | scaled      the fix, with the readout standardised

The scaled pair is run because §7 of the protocol requires the baseline to be
updated BEFORE G1/G2 are judged -- otherwise the standardisation gain would be
misread as an entanglement gain.

Gate (the pre-registered rule):
  (1) loss falls by >= 5% from epoch 1
  (2) parameters move by >= 10% of their initial norm
  (3) trained vs var=0 differ significantly (paired over seeds, p < 0.05)

If (3) still fails while (1) and (2) pass, the optimiser is not the problem --
the loss surface is flat, and the cause is G1 (the information path).
=============================================================================
"""
import argparse, os, sys
import numpy as np

from .. import core as C

ARMS = [
    ("zero_published", dict(optimizer="none", train_var=False, readout_scaler=False)),
    ("spsa_published", dict(optimizer="spsa", train_var=True,  readout_scaler=False)),
    ("adam_published", dict(optimizer="adam", train_var=True,  readout_scaler=False)),
    ("zero_scaled",    dict(optimizer="none", train_var=False, readout_scaler=True)),
    ("adam_scaled",    dict(optimizer="adam", train_var=True,  readout_scaler=True)),
]


def job(config, seed, epochs, nq, split):
    rows, traj = [], []
    cache = {}
    for name, kw in ARMS:
        arch = C.Arch(n_qubits=nq, epochs=(0 if kw["optimizer"] == "none" else epochs),
                      **kw)
        row, tr, _ = C.run_arm(config, arch, seed=seed, split_level=split,
                               ds_cache=cache, extra=dict(arm=name))
        rows.append(row)
        for t in tr.traj:
            traj.append(dict(config=config, seed=seed, arm=name, **t))
        print(f"    {config} s{seed} {name:16s} MAE {row['mae']:.3f}  "
              f"loss {row['loss_first']:.4f}->{row['loss_last']:.4f}  "
              f"shift_rel {row['param_shift_rel']:.3f}  ({row['time_s']:.0f}s)",
              flush=True)
    return [("row", r) for r in rows] + [("traj", t) for t in traj]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="B3,B5")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--n-qubits", type=int, default=13)
    p.add_argument("--split", default="molecule")
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)

    configs = a.configs.split(",")
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    args = [(c, s, a.epochs, a.n_qubits, a.split) for c in configs for s in seeds]

    print("=" * 78)
    print(f"  G0 -- training recovery   configs {configs}   seeds {seeds}   "
          f"epochs {a.epochs}")
    print("=" * 78)

    tagged = C.parallel_jobs(job, args, a.jobs, desc="G0")
    rows = [r for k, r in tagged if k == "row"]
    traj = [r for k, r in tagged if k == "traj"]

    C.write_csv(os.path.join(a.out, "G0_training_recovery.csv"), rows,
                C.COMMON_COLUMNS + ["arm"])
    C.write_csv(os.path.join(a.out, "G0_trajectory.csv"), traj,
                ["config", "seed", "arm", "epoch", "loss", "grad_norm",
                 "param_shift", "var_std", "alpha_mean"])

    # ---------------- gate ----------------
    print("\n" + "=" * 78)
    print("  G0 gate")
    print("=" * 78)
    by = {}
    for r in rows:
        by.setdefault((r["config"], r["arm"]), []).append(r)

    print(f"\n  {'config':<8}{'arm':<18}{'MAE mean+-std':>20}{'loss drop':>12}"
          f"{'shift/|init|':>14}")
    for c in configs:
        for name, _ in ARMS:
            rs = by.get((c, name), [])
            if not rs:
                continue
            mae = np.array([r["mae"] for r in rs])
            ld = np.nanmean([r["loss_drop"] for r in rs])
            sh = np.nanmean([r["param_shift_rel"] for r in rs])
            print(f"  {c:<8}{name:<18}{mae.mean():>12.3f} +-{mae.std():<6.3f}"
                  f"{ld:>12.1%}{sh:>14.1%}")

    print(f"\n  {'config':<8}{'comparison':<34}{'rel':>9}{'wins':>7}{'p':>10}  gate")
    gate_pass = True
    for c in configs:
        for tr_arm, base_arm in [("adam_published", "zero_published"),
                                 ("adam_scaled", "zero_scaled"),
                                 ("spsa_published", "zero_published")]:
            A = [r["mae"] for r in by.get((c, tr_arm), [])]
            B = [r["mae"] for r in by.get((c, base_arm), [])]
            if not A or not B:
                continue
            st = C.paired_test(A, B)
            sig = st["p"] < 0.05
            mark = "OK" if sig else "--"
            if tr_arm.startswith("adam") and not sig:
                gate_pass = False
            print(f"  {c:<8}{tr_arm + ' vs ' + base_arm:<34}{st['rel']:>+8.1%}"
                  f"{st['wins']:>5}/{st['n']}{st['p']:>10.4f}  {mark}")

    for c in configs:
        rs = by.get((c, "adam_published"), []) + by.get((c, "adam_scaled"), [])
        if not rs:
            continue
        ld = np.nanmean([r["loss_drop"] for r in rs])
        sh = np.nanmean([r["param_shift_rel"] for r in rs])
        c1, c2 = ld >= 0.05, sh >= 0.10
        print(f"\n  {c}: (1) loss drop {ld:.1%} {'>= 5% OK' if c1 else '< 5% FAIL'}"
              f"   (2) param shift {sh:.1%} {'>= 10% OK' if c2 else '< 10% FAIL'}")
        gate_pass = gate_pass and c1 and c2

    print("\n  G0 " + ("PASSED -- learning is live; G1 may proceed."
                       if gate_pass else
                       "NOT fully passed -- see condition (3) note in the header."))
    print("=" * 78)


if __name__ == "__main__":
    main()
