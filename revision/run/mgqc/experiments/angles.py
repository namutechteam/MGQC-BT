#!/usr/bin/env python3
"""
=============================================================================
R5-B -- the distribution of the ANGLE that actually enters the circuit
=============================================================================
Referee point (§8): reporting the learned alpha_tau alone is not enough.
alpha is a dimensionless multiplier on a fixed prefactor; what the gate sees is

    theta_ij = J_ij * alpha_tau(i,j),      J_ij = Z_i Z_j / (Z_i + Z_j) / sqrt(m)

and J varies by an order of magnitude across bonds (H-C against C-S) and shrinks
as 1/sqrt(m) with the bond count.  Two molecules with the same bond type can
therefore sit at very different angles.

No new training.  The learned alpha come from the E1 dumps; the bonds and their
J come from rebuilding the same Dataset with the same seed and split.

TWO ANGLES, both reported -- they differ by n_rounds and it matters:

  theta_total = J * alpha            the sum of the angles this bond receives
                                     over the whole circuit (the instruction
                                     sheet's definition)
  theta_gate  = theta_total/n_rounds what ONE IsingZZ actually applies in one
                                     round -- `mgqc_core.Dataset.angle_max`
                                     uses this one

The rounds are separated by variational RY/RZ layers, which do NOT commute with
the coupling, so theta_total is a budget, not a single coherent rotation.  Wrap
fractions are therefore computed on theta_gate, with theta_total shown alongside.

WRAP.  IsingZZ(theta) puts a relative phase exp(i*theta) between the even- and
odd-parity subspaces, so the circuit cannot distinguish theta from theta + 2pi.
|theta| > pi is past the half-period where the response starts folding back;
|theta| > 2pi is fully aliased.  If either fraction is not negligible it is
itself the finding -- angle saturation caps what the coupling can express.

LINEARITY.  The opposite failure mode is just as informative and turns out to be
the one that applies here.  IsingZZ(theta) = cos(theta/2) I - i sin(theta/2) ZZ,
so the coupling enters through sin(theta/2).  Expanding, the relative departure
from a linear response is (theta/2)^2/6, which stays under 1% for
|theta| < 0.49 rad (LINEAR_1PCT) and under 5% for |theta| < 1.10 rad.  A bond
below that threshold is being coupled essentially linearly: the gate is
I - i(theta/2)ZZ to within the stated tolerance, and nothing about it needs a
quantum device.  The fraction of bonds in that regime is reported per type.
=============================================================================
"""
import argparse, os, sys
import numpy as np

from .. import core as C

ALPHA_FILES = ["E1_alpha_learned_tft.csv", "E1_alpha_learned_A2tft.csv"]
ARM = "zz_bytype_r3"
N_ROUNDS = 3
ALPHA_INIT = 0.1          # the fallback slot keeps its initial value
LINEAR_1PCT = 2 * np.sqrt(0.06)    # 0.4899 rad -- |sin(x)-x|/x < 1% for x=theta/2
LINEAR_5PCT = 2 * np.sqrt(0.30)    # 1.0954 rad -- same bound at 5%


def load_alpha(results):
    """(config, seed) -> {type_id: (alpha, label)}"""
    import csv
    out = {}
    for fn in ALPHA_FILES:
        p = os.path.join(results, fn)
        if not os.path.exists(p):
            print("  (missing, skipped)", fn); continue
        for r in csv.DictReader(open(p)):
            if r.get("arm") != ARM:
                continue
            k = (r["config"], int(r["seed"]))
            out.setdefault(k, {})[int(r["type_id"])] = (
                float(r["alpha_learned"]), r["type"])
    return out


def q(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="molecule")
    ap.add_argument("--out", default=None)
    ap.add_argument("--per-bond-out", default=None)
    a = ap.parse_args(argv)

    alphas = load_alpha(C.RESULTS)
    keys = sorted(alphas, key=lambda k: (k[0], k[1]))
    print(f"{len(keys)} (config, seed) pairs with learned alpha for arm {ARM}")

    rows, bond_rows, ds_cache = [], [], {}
    for (config, seed) in keys:
        amap = alphas[(config, seed)]
        nq = C.qubits_for(config)
        if (config, seed) not in ds_cache:
            arch = C.Arch(n_qubits=nq, epochs=0, train_var=False,
                          canonical_order=True, types_from_train=True)
            ds_cache[(config, seed)] = C.Dataset(config, arch, a.split, seed)
        ds = ds_cache[(config, seed)]

        by_type, n_fallback = {}, 0
        for rec in ds.bonds:
            for (i, j, J, t, _ts) in rec:
                if t in amap:
                    al, lab = amap[t]
                else:
                    al, lab, n_fallback = ALPHA_INIT, "OTHER", n_fallback + 1
                by_type.setdefault((t, lab), []).append(J * al)

        all_theta = []
        for (t, lab), th in sorted(by_type.items()):
            th = np.asarray(th, float)
            g = th / N_ROUNDS
            all_theta.append(th)
            rows.append(dict(
                config=config, seed=seed, type_id=t, type=lab, n_bonds=len(th),
                alpha=amap.get(t, (ALPHA_INIT, lab))[0],
                J_median=q(np.abs(th) / abs(amap.get(t, (ALPHA_INIT, lab))[0] or 1), 50),
                theta_total_median=q(np.abs(th), 50),
                theta_total_q25=q(np.abs(th), 25), theta_total_q75=q(np.abs(th), 75),
                theta_gate_median=q(np.abs(g), 50),
                theta_gate_q25=q(np.abs(g), 25), theta_gate_q75=q(np.abs(g), 75),
                theta_gate_max=float(np.abs(g).max()),
                frac_gate_gt_pi=float((np.abs(g) > np.pi).mean()),
                frac_gate_gt_2pi=float((np.abs(g) > 2 * np.pi).mean()),
                frac_total_gt_pi=float((np.abs(th) > np.pi).mean()),
                frac_total_gt_2pi=float((np.abs(th) > 2 * np.pi).mean()),
                frac_gate_linear_1pct=float((np.abs(g) < LINEAR_1PCT).mean()),
                frac_gate_linear_5pct=float((np.abs(g) < LINEAR_5PCT).mean()),
                n_fallback_bonds=n_fallback))
        at = np.abs(np.concatenate(all_theta)); ag = at / N_ROUNDS
        bond_rows.append(dict(
            config=config, seed=seed, n_bonds=len(at), n_types=ds.n_types,
            n_fallback_bonds=n_fallback,
            theta_total_median=q(at, 50), theta_total_q25=q(at, 25),
            theta_total_q75=q(at, 75), theta_total_q95=q(at, 95),
            theta_total_max=float(at.max()),
            theta_gate_median=q(ag, 50), theta_gate_q95=q(ag, 95),
            theta_gate_max=float(ag.max()),
            frac_gate_gt_pi=float((ag > np.pi).mean()),
            frac_gate_gt_2pi=float((ag > 2 * np.pi).mean()),
            frac_total_gt_pi=float((at > np.pi).mean()),
            frac_total_gt_2pi=float((at > 2 * np.pi).mean()),
            frac_gate_linear_1pct=float((ag < LINEAR_1PCT).mean()),
            frac_gate_linear_5pct=float((ag < LINEAR_5PCT).mean()),
            frac_total_linear_1pct=float((at < LINEAR_1PCT).mean()),
            frac_total_linear_5pct=float((at < LINEAR_5PCT).mean())))
        print(f"  {config} s{seed}: {len(at):6d} bonds  "
              f"theta_gate med {q(ag,50):.4f}  max {ag.max():.4f}  "
              f"wrap(>pi) {(ag>np.pi).mean():.4f}  "
              f"linear<1% {(ag<LINEAR_1PCT).mean():.4f}  fallback {n_fallback}")

    out = a.out or os.path.join(C.RESULTS, "R5_theta_dist.csv")
    out2 = a.per_bond_out or os.path.join(C.RESULTS, "R5_theta_summary.csv")
    C.write_csv(out, rows); C.write_csv(out2, bond_rows)

    # ---- what goes in the Supplementary column: pooled over seeds, per type
    from collections import defaultdict
    pool = defaultdict(list)
    for r in rows:
        pool[(r["config"], r["type"])].append(r)
    print("\npooled per (config, type), median over seeds of the per-type median:")
    print(f"  {'config':7s} {'type':8s} {'n_bond':>7s} {'alpha':>8s} "
          f"{'th_gate':>8s} {'th_tot':>8s} {'>pi':>7s} {'lin1%':>7s}")
    for (cfg, lab), rs in sorted(pool.items()):
        print(f"  {cfg:7s} {lab:8s} {int(np.median([x['n_bonds'] for x in rs])):7d} "
              f"{np.median([x['alpha'] for x in rs]):8.3f} "
              f"{np.median([x['theta_gate_median'] for x in rs]):8.4f} "
              f"{np.median([x['theta_total_median'] for x in rs]):8.4f} "
              f"{np.median([x['frac_gate_gt_pi'] for x in rs]):7.4f} "
              f"{np.median([x['frac_gate_linear_1pct'] for x in rs]):7.4f}")
    print("\nwrote", out, "and", out2)


if __name__ == "__main__":
    main()
