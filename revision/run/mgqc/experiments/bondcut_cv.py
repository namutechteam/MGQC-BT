#!/usr/bin/env python3
"""
=============================================================================
N2b -- choose the bond-order threshold by cross-validation, not by hand
=============================================================================
N2 set out to show that the result does not depend on the bond-order cut.  It
half succeeded: condition (4) holds at every threshold tried (14 of 15 cells
significant), but the ABSOLUTE error does depend on the cut, strongly so on A1
(+49% to +59% at +-0.06, p < 0.0001).  So "the result is insensitive to the
threshold" cannot be written.

That leaves a better answer to the referee's actual question -- "did you pick
0.84 / 0.95 because it looked good?" -- which is to stop picking it at all.
Here the cut is a hyper-parameter selected by cross-validation INSIDE the
training split, exactly like every other hyper-parameter in the paper, and the
test split is touched once by the selected value.

This also removes a temptation.  Across N2, the (0.87, 0.98) cut was better
than the published one in all three configurations, two of them significantly.
Switching to it on the strength of test MAE would be precisely the
selection-on-test that the sensitivity analysis exists to rule out.  Selecting
it by inner CV is legitimate; noticing it on the test set is not.

Reported per (config, seed): which cut the inner CV chose, its test MAE, and
the test MAE of the published cut for comparison.
=============================================================================
"""
import argparse, os, sys, time
import numpy as np

from .. import core as C

CUTS = {"m06": (0.78, 0.89), "m03": (0.81, 0.92), "base": (0.84, 0.95),
        "p03": (0.87, 0.98), "p06": (0.90, 1.01)}


def inner_split(mols, train_idx, seed, frac=0.75):
    """A validation fold carved out of the TRAINING molecules only."""
    from sklearn.model_selection import GroupShuffleSplit
    tr = np.asarray(train_idx)
    g = C.group_labels([mols[i] for i in tr], "molecule")
    gss = GroupShuffleSplit(n_splits=1, test_size=1 - frac, random_state=seed)
    a, b = next(gss.split(np.arange(len(tr)), groups=g))
    return tr[a], tr[b]


def fit_score(config, seed, split, cut, nq, epochs, rounds,
              train_idx=None, eval_idx=None):
    from sklearn.metrics import mean_absolute_error
    C._ORDER_CUTS = cut
    arch = C.Arch(n_qubits=nq, n_rounds=rounds, epochs=epochs, entangler="zz",
                  alpha=0.1, alpha_mode="bytype", readout_scaler=True,
                  canonical_order=True, types_from_train=True)
    ds = C.Dataset(config, arch, split, seed)
    if train_idx is not None:
        ds.train_idx, ds.test_idx = train_idx, eval_idx
    t = C.Trainer(ds, arch, seed=seed).fit()
    idx = ds.test_idx
    pred = t.predict_eV(idx)
    return float(mean_absolute_error(ds.y_raw[idx], pred)), ds


def job(config, seed, split, epochs, rounds):
    nq = C.qubits_for(config)
    base = C.Arch(n_qubits=nq, n_rounds=rounds, epochs=epochs, entangler="zz",
                  alpha=0.1, alpha_mode="bytype", readout_scaler=True,
                  canonical_order=True, types_from_train=True)
    ds0 = C.Dataset(config, base, split, seed)
    tr_in, va = inner_split(ds0.mols, ds0.train_idx, seed)

    t0 = time.time()
    inner = {}
    for name, cut in CUTS.items():
        try:
            v, _ = fit_score(config, seed, split, cut, nq, epochs, rounds,
                             tr_in, va)
        except Exception:
            continue
        inner[name] = v
    chosen = min(inner, key=inner.get)

    test_sel, _ = fit_score(config, seed, split, CUTS[chosen], nq, epochs, rounds)
    test_base, _ = fit_score(config, seed, split, CUTS["base"], nq, epochs, rounds)
    C._ORDER_CUTS = CUTS["base"]

    print(f"    {config} s{seed}  inner picks {chosen:<5} "
          f"(inner MAE {inner[chosen]:.3f})   test {test_sel:.3f}   "
          f"published cut {test_base:.3f}   ({time.time() - t0:.0f}s)", flush=True)
    return [dict(config=config, seed=seed, chosen=chosen,
                 cut_lo=CUTS[chosen][0], cut_hi=CUTS[chosen][1],
                 inner_mae=inner[chosen], mae_cv_selected=test_sel,
                 mae_published_cut=test_base,
                 **{f"inner_{k}": v for k, v in inner.items()})]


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
    print(f"  N2b -- bond-order cut selected by inner CV   configs {configs}   "
          f"seeds {len(seeds)}")
    print("=" * 78)
    rows = C.parallel_jobs(job, args, a.jobs, desc="N2b")
    C.write_csv(os.path.join(a.out, "N2b_cut_cv.csv"), rows)

    from collections import Counter
    print("\n" + "=" * 78)
    print("  N2b -- CV-selected cut vs the published cut")
    print("=" * 78)
    print(f"  {'config':<8}{'CV-selected':>14}{'published':>12}{'rel':>9}"
          f"{'wins':>8}{'p':>9}   choices")
    for c in configs:
        rs = [r for r in rows if r["config"] == c]
        if not rs:
            continue
        sel = np.array([r["mae_cv_selected"] for r in rs])
        pub = np.array([r["mae_published_cut"] for r in rs])
        st = C.paired_test(sel, pub)
        cnt = Counter(r["chosen"] for r in rs)
        flag = " *" if st["p"] < 0.05 and st["rel"] < 0 else ""
        print(f"  {c:<8}{sel.mean():>9.3f} +-{sel.std():<4.3f}"
              f"{pub.mean():>8.3f} +-{pub.std():<4.3f}{st['rel']:>+9.1%}"
              f"{st['wins']:>6}/{st['n']}{st['p']:>9.4f}{flag}   "
              + "  ".join(f"{k}:{v}" for k, v in cnt.most_common()))

    print("\n  The point is not that CV selection wins -- it is that the")
    print("  threshold is no longer a free choice made by the authors.")
    print("  Report whichever way it comes out.")


if __name__ == "__main__":
    main()
