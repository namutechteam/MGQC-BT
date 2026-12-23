#!/usr/bin/env python3
"""
=============================================================================
R10 -- what is the shuffled control actually destroying?
=============================================================================
The published control redraws a fake bond type for EVERY BOND independently,
so two C-C bonds in the same molecule get different coefficients.  It removes
chemical alignment and consistent parameter sharing at once, and a referee can
ask which of the two the 14-48% degradation comes from.

ARMS (all keep "same type -> always the same coefficient"):
  chem        the published vocabulary, element pair + bond order
  elem        merged to the element pair -- chemistry kept, coarser
  arb         merged into groups with the SAME SIZE DISTRIBUTION as `elem`,
              members drawn at random -- sharing equally consistent, grouping
              not chemical                                  <- the decisive arm
  lenq        indexed by reduced-length quantile only, no element identity
  bijection   1:1 relabelling of the full vocabulary -- the hypothesis space is
              unchanged, so it MUST reproduce `chem`.  Null control; run first.

The decisive comparison is `elem` vs `arb`: identical coefficient count,
identical group-size distribution, identical consistency.  Only the chemistry
of the grouping differs.

The published `true` and `shuffled` arms are NOT re-run; their values come from
the existing E1 / R6 CSVs (protocol §3).
=============================================================================
"""
import argparse, os, sys, time
import numpy as np

from .. import core as C

MODE = {"chem": "chem", "elem": "elem", "arb": "arb", "lenq": "lenq",
        "bijection": "bijection"}


def job(config, seed, arms, epochs, rounds, split, lenq_bins):
    nq = C.qubits_for(config)
    rows = []
    for arm in arms:
        t0 = time.time()
        arch = C.Arch(n_qubits=nq, entangler="zz", alpha=0.1,
                      alpha_mode="bytype", n_rounds=rounds, epochs=epochs,
                      readout_scaler=True, canonical_order=True,
                      types_from_train=True, group_mode=MODE[arm],
                      lenq_bins=lenq_bins)
        row, tr, _ = C.run_arm(config, arch, seed=seed, split_level=split,
                               readouts=("ridge", "krr"),
                               extra=dict(arm=arm, kind="quantum"))
        ds = tr.ds
        row.update(group_mode=MODE[arm], n_groups=ds.n_types_train,
                   group_size_dist=ds.group_size_dist,
                   lenq_bins=int(arch.lenq_bins),
                   group_seed_offset=int(arch.group_seed_offset),
                   n_len_cuts=(0 if ds.len_cuts is None else len(ds.len_cuts)))
        rows.append(row)
        print(f"    {config} s{seed} {arm:<10} MAE {row['mae']:.4f}  "
              f"groups {ds.n_types_train:3d}  sizes {ds.group_size_dist[:34]:<34} "
              f"drop {row['loss_drop']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="A1,A2,B1,B2,B3,B4,B5")
    p.add_argument("--arms", default="elem,arb")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--split", default="molecule")
    p.add_argument("--lenq-bins", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)
    arms = a.arms.split(",")
    bad = [x for x in arms if x not in MODE]
    if bad:
        raise SystemExit(f"unknown arm(s) {bad}; choose from {list(MODE)}")
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    args = [(c, s, arms, a.epochs, a.rounds, a.split, a.lenq_bins)
            for c in a.configs.split(",") for s in seeds]
    print("=" * 78)
    print(f"  R10 -- grouping control   configs {a.configs}   arms {arms}   "
          f"seeds {len(seeds)}   {len(args)} jobs")
    print("=" * 78)
    rows = C.parallel_jobs(job, args, a.jobs, desc="R10")
    out = os.path.join(a.out, f"R10_grouping{a.tag}.csv")
    C.write_csv(out, rows)
    print("\nwrote", out, len(rows), "rows")


if __name__ == "__main__":
    main()
