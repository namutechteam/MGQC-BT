#!/usr/bin/env python3
"""
=============================================================================
N2 -- does the bond-order threshold make the result?
=============================================================================
QM7-X carries no bond orders, so the bond TYPE key uses a length proxy:
r = d_ij / (r_cov,i + r_cov,j), cut at 0.84 and 0.95.  Those two numbers are
the midpoints between C-C single (r = 1.01), double (0.88) and triple (0.79)
geometries, chosen before any result was seen -- but a referee cannot verify
that from the manuscript.  What can be shown is that the conclusion does not
depend on them.

The cuts matter because they define what a "chemical bond type" IS, and
condition (4) -- the gain dies when the type labels are shuffled -- is the
paper's evidence that chemistry is being used.  If a different cut changed the
answer, condition (4) would be an artefact of the binning.

Six settings, same splits and seeds:

  (0.84, 0.95)   the published cut
  (0.81, 0.92)   -0.03      (0.87, 0.98)   +0.03
  (0.78, 0.89)   -0.06      (0.90, 1.01)   +0.06
  elem           no bond order at all, element pair only

`elem` is the interesting one.  If dropping the bond-order proxy costs nothing,
the model gets simpler and the weakest assumption in the design disappears.
=============================================================================
"""
import argparse, os, sys
import numpy as np

from .. import core as C

CUTS = [("m06", (0.78, 0.89)), ("m03", (0.81, 0.92)), ("base", (0.84, 0.95)),
        ("p03", (0.87, 0.98)), ("p06", (0.90, 1.01))]


def job(config, seed, split, epochs, rounds):
    nq = C.qubits_for(config)
    rows = []
    settings = [(n, cut, "elem_order") for n, cut in CUTS] + \
               [("elem_only", (0.84, 0.95), "elem")]
    for name, cut, scheme in settings:
        C._ORDER_CUTS = cut
        cache = {}
        got = {}
        for arm, mode in (("bytype", "bytype"), ("shuffled", "bytype_shuffled"),
                          ("none", "fixed")):
            arch = C.Arch(n_qubits=nq, n_rounds=rounds, epochs=epochs,
                          entangler=("none" if arm == "none" else "zz"),
                          alpha=(0.0 if arm == "none" else 0.1),
                          alpha_mode=mode, readout_scaler=True,
                          canonical_order=True, types_from_train=True,
                          bond_type_scheme=scheme)
            row, tr, _ = C.run_arm(config, arch, seed=seed, split_level=split,
                                   ds_cache=cache,
                                   extra=dict(arm=arm, cut_name=name,
                                              cut_lo=cut[0], cut_hi=cut[1],
                                              scheme=scheme))
            rows.append(row); got[arm] = row["mae"]
            n_types = row["n_types_train"]
        print(f"    {config} s{seed} {name:10s} {scheme:10s} types {n_types:>3} "
              f"bytype {got['bytype']:.3f}  shuffled {got['shuffled']:.3f}  "
              f"none {got['none']:.3f}", flush=True)
    C._ORDER_CUTS = (0.84, 0.95)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="B5,B3,A1")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--split", default="molecule")
    p.add_argument("--jobs", type=int, default=15)
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)

    configs = a.configs.split(",")
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    args = [(c, s, a.split, a.epochs, a.rounds) for c in configs for s in seeds]

    print("=" * 78)
    print(f"  N2 -- bond-order threshold sensitivity   configs {configs}   "
          f"seeds {len(seeds)}")
    print("=" * 78)
    rows = C.parallel_jobs(job, args, a.jobs, desc="N2")
    C.write_csv(os.path.join(a.out, "N2_bondcut_sensitivity.csv"), rows,
                C.COMMON_COLUMNS + ["arm", "cut_name", "cut_lo", "cut_hi",
                                    "scheme"])

    by = {}
    for r in rows:
        by.setdefault((r["config"], r["cut_name"], r["arm"]), []).append(r)
    names = [n for n, _ in CUTS] + ["elem_only"]
    print("\n" + "=" * 78)
    print("  N2 -- MAE and condition (4) under each threshold")
    print("=" * 78)
    for c in configs:
        base = np.array([r["mae"] for r in by.get((c, "base", "bytype"), [])])
        print(f"\n  [{c}]  {'cut':<11}{'n_types':>9}{'bytype MAE':>14}"
              f"{'vs base':>10}{'(4) vs shuffled':>18}{'p':>9}")
        for n in names:
            v = np.array([r["mae"] for r in by.get((c, n, "bytype"), [])])
            sh = np.array([r["mae"] for r in by.get((c, n, "shuffled"), [])])
            if not len(v):
                continue
            nt = int(np.mean([r["n_types_train"] for r in by[(c, n, "bytype")]]))
            rel = (v.mean() - base.mean()) / base.mean() if len(base) else np.nan
            st = C.paired_test(v, sh) if len(sh) else None
            flag = " *" if (st and st["p"] < 0.05 and st["rel"] < 0) else ""
            print(f"  {'':<6}{n:<11}{nt:>9}{v.mean():>9.3f} +-{v.std():<4.3f}"
                  f"{rel:>+10.1%}{st['rel']:>+18.1%}{st['p']:>9.4f}{flag}")

    print("\n" + "=" * 78)
    print("  Verdict")
    print("=" * 78)
    for c in configs:
        vals = {n: np.mean([r["mae"] for r in by.get((c, n, "bytype"), [np.nan])])
                for n in names}
        cutvals = [vals[n] for n, _ in CUTS if np.isfinite(vals[n])]
        spread = (max(cutvals) - min(cutvals)) / np.mean(cutvals)
        ok4 = all((C.paired_test(
            np.array([r["mae"] for r in by.get((c, n, "bytype"), [])]),
            np.array([r["mae"] for r in by.get((c, n, "shuffled"), [])]))["rel"] < 0)
            for n in names if by.get((c, n, "bytype")) and by.get((c, n, "shuffled")))
        elem = vals.get("elem_only", np.nan); b = vals.get("base", np.nan)
        print(f"  {c:<5} MAE spread over the five cuts: {spread:.1%}"
              f"   condition (4) holds at every cut: {'yes' if ok4 else 'NO'}")
        print(f"        elem-only {elem:.3f} vs base {b:.3f}  "
              f"({(elem - b) / b:+.1%}) -> "
              f"{'the bond-order proxy is not needed' if abs(elem - b) / b < 0.05 else 'the bond-order proxy matters'}")


if __name__ == "__main__":
    main()
