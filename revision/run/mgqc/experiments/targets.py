#!/usr/bin/env python3
"""
=============================================================================
I3 (gamma-1) -- does the circuit behave differently on a non-additive target?
=============================================================================
Every result so far is on the atomization energy, where a linear model in atom
counts already explains 83-99% of the variance depending on configuration.  The
circuit is handed the remainder.  If that near-additivity is why eight
entanglement interventions failed, a target the composition model CANNOT
explain should behave differently.

The gamma-0 scan (Ithe target scan) ranked every scalar property in the QM7-X
file by how much the composition model leaves behind.  Two candidates are
available for every configuration because they are already cached:

  target   composition R^2 (7 configs)   residual std / total std
  eAT      0.829 - 0.987                 0.119 - 0.422     <- everything so far
  HLgap    0.018 - 0.635                 0.638 - 0.996
  DIP      0.025 - 0.255                 0.877 - 0.981

The rest of the 34 scanned properties need the raw HDF5, and only 8000.hdf5 is
present here -- that file builds configuration B5 alone.  So the wider scan is
B5-only, while HLgap and DIP run everywhere.

`--no-residual` matters here.  With composition R^2 near zero there is nothing
to subtract, and the two-stage design that every earlier result relies on stops
making sense.  Both settings are run so the choice is measured, not assumed.

Arms, all on the same splits and seeds: the final circuit, its alpha = 0
control (condition 2), a diagonal-vs-nondiagonal pair (condition 5), the
shuffled-label control (condition 4), the parameter-matched classical
equivalents, KRR-res, and the composition model.
=============================================================================
"""
import argparse, os, sys
import numpy as np

from .. import core as C
from . import classical as E2

QUANTUM = [
    ("zz_bytype_r3",   dict(entangler="zz", alpha=0.1, alpha_mode="bytype")),
    ("xy_bytype_r3",   dict(entangler="xy", alpha=0.1, alpha_mode="bytype")),
    ("none_r3",        dict(entangler="none", alpha=0.0, alpha_mode="fixed")),
    ("xy_shuffled_r3", dict(entangler="xy", alpha=0.1,
                            alpha_mode="bytype_shuffled")),
]


def classical(ds, config, seed, nq, budget, rounds, epochs, target, residual):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_absolute_error, r2_score
    tr, te = ds.train_idx, ds.test_idx
    rows = []
    cm = np.zeros((len(ds.mols), nq))
    for i, m in enumerate(ds.mols):
        e = np.asarray(m["cm_eig"], float)
        cm[i, :min(len(e), nq)] = e[:nq]
    sc = StandardScaler().fit(cm[tr])
    k = KernelRidge(alpha=0.001, kernel="rbf", gamma=0.01)
    k.fit(sc.transform(cm[tr]), ds.y_target[tr])
    pz = k.predict(sc.transform(cm[te]))
    pred = ds.y_comp[te] + pz * ds.res_std + ds.res_mean
    base = dict(config=config, seed=seed, target=target,
                residual=int(residual), n_train=len(tr), n_test=len(te))
    r = dict(base, arm="krr_res", n_params=len(tr),
             mae=float(mean_absolute_error(ds.y_raw[te], pred)),
             r2=float(r2_score(ds.y_raw[te], pred)))
    r.update(C.isomer_metrics(ds, te, pred)); rows.append(r)

    pred = ds.y_comp[te] if residual else np.full(len(te), ds.y_raw[tr].mean())
    r = dict(base, arm="composition", n_params=0,
             mae=float(mean_absolute_error(ds.y_raw[te], pred)),
             r2=float(r2_score(ds.y_raw[te], pred)))
    r.update(C.isomer_metrics(ds, te, pred)); rows.append(r)

    for nf, name in (("eig", "C3_eigfeat"), ("atom", "C3_msgpass")):
        rr = E2.c3_message_passing(ds, config, seed, nq, budget=budget,
                                   rounds=rounds, epochs=epochs, node_feat=nf)
        rr.update(base); rr["arm"] = name
        rows.append(rr)
    return rows


def job(config, seed, target, residual, split, epochs, rounds, tft=False):
    nq = C.qubits_for(config)
    cache, rows = {}, []
    budget, ds = None, None
    for name, kw in QUANTUM:
        arch = C.Arch(n_qubits=nq, n_rounds=rounds, epochs=epochs,
                      readout_scaler=True, canonical_order=True,
                      types_from_train=tft, target=target, residual=residual,
                      **kw)
        row, tr, _ = C.run_arm(config, arch, seed=seed, split_level=split,
                               ds_cache=cache, readouts=("ridge", "krr"),
                               extra=dict(arm=name))
        rows.append(row)
        if name == "zz_bytype_r3":
            budget, ds = row["n_params"], tr.ds
        print(f"    {config} s{seed} {target:6s} res{int(residual)} "
              f"{name:15s} MAE {row['mae']:.4f}  iso {row['isomer_mae']:.4f} "
              f"({row['time_s']:.0f}s)", flush=True)
    rows += classical(ds, config, seed, nq, budget, rounds, epochs, target,
                      residual)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="B5,B3,A1")
    p.add_argument("--targets", default="HLgap,DIP")
    p.add_argument("--residual", default="1,0",
                   help="1 = subtract a composition model, 0 = predict directly")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--split", default="molecule")
    p.add_argument("--jobs", type=int, default=15)
    p.add_argument("--types-from-train", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)

    configs = a.configs.split(",")
    targets = a.targets.split(",")
    resids = [bool(int(x)) for x in a.residual.split(",")]
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    args = [(c, s, t, r, a.split, a.epochs, a.rounds, a.types_from_train)
            for t in targets for r in resids for c in configs for s in seeds]

    print("=" * 78)
    print(f"  I3 gamma-1 -- targets {targets}   residual {resids}   "
          f"configs {configs}   seeds {len(seeds)}")
    print("=" * 78)
    rows = C.parallel_jobs(job, args, a.jobs, desc="I3")
    C.write_csv(os.path.join(a.out, f"N1_alt_targets{a.tag}.csv"), rows,
                C.COMMON_COLUMNS + ["arm", "mae_krr", "isomer_mae_krr"])

    by = {}
    for r in rows:
        by.setdefault((r["target"], int(r["residual"]), r["config"], r["arm"]),
                      []).append(r["mae"])

    def v(t, rs, c, arm):
        return np.array(by.get((t, rs, c, arm), []), float)

    for t in targets:
        for rs in [int(x) for x in a.residual.split(",")]:
            print("\n" + "=" * 78)
            print(f"  target {t}   residual={rs}")
            print("=" * 78)
            arms = [x[0] for x in QUANTUM] + ["krr_res", "C3_eigfeat",
                                              "C3_msgpass", "composition"]
            print(f"  {'arm':<17}" + "".join(f"{c:>11}" for c in configs))
            for arm in arms:
                cells = [f"{v(t,rs,c,arm).mean():.4f}" if len(v(t,rs,c,arm))
                         else "-" for c in configs]
                print(f"  {arm:<17}" + "".join(f"{x:>11}" for x in cells))
            print(f"\n  {'config':<8}{'comparison':<34}{'rel':>9}{'wins':>8}{'p':>10}")
            for c in configs:
                for x, y, lab in (("zz_bytype_r3", "none_r3", "(2) vs alpha = 0"),
                                  ("xy_bytype_r3", "zz_bytype_r3", "(5) xy vs zz"),
                                  ("zz_bytype_r3", "xy_shuffled_r3", "(4) vs shuffled"),
                                  ("zz_bytype_r3", "krr_res", "  * vs KRR-res"),
                                  ("zz_bytype_r3", "C3_eigfeat", "(6b) vs C3_eigfeat"),
                                  ("zz_bytype_r3", "C3_msgpass", "(6a) vs C3_msgpass")):
                    A, B = v(t, rs, c, x), v(t, rs, c, y)
                    n = min(len(A), len(B))
                    if n < 3:
                        continue
                    st = C.paired_test(A[:n], B[:n])
                    flag = " *" if (st["p"] == st["p"] and st["p"] < 0.05
                                    and st["rel"] < 0) else ""
                    print(f"  {c:<8}{lab:<34}{st['rel']:>+9.1%}"
                          f"{st['wins']:>6}/{n}{st['p']:>10.4f}{flag}")
    paired = []
    for t in targets:
        for rs in [int(x) for x in a.residual.split(",")]:
            for c in configs:
                for x, y, lab in (("zz_bytype_r3", "none_r3", "cond2_alpha0"),
                                  ("xy_bytype_r3", "zz_bytype_r3", "cond5_xy_vs_zz"),
                                  ("zz_bytype_r3", "xy_shuffled_r3", "cond4_shuffled"),
                                  ("zz_bytype_r3", "krr_res", "vs_krr_res"),
                                  ("zz_bytype_r3", "C3_eigfeat", "cond6b_C3_eigfeat"),
                                  ("zz_bytype_r3", "C3_msgpass", "cond6a_C3_msgpass")):
                    A, B = v(t, rs, c, x), v(t, rs, c, y)
                    n = min(len(A), len(B))
                    if n < 3:
                        continue
                    st = C.paired_test(A[:n], B[:n])
                    paired.append(dict(target=t, residual=rs, config=c,
                                       comparison=lab, arm_a=x, arm_b=y,
                                       mae_a=float(A[:n].mean()),
                                       mae_b=float(B[:n].mean()),
                                       rel=st["rel"], wins=st["wins"],
                                       n_seeds=n, p=st["p"]))
    C.write_csv(os.path.join(a.out, f"N1_paired{a.tag}.csv"), paired)

    print("\n  Compare against the same conditions on eAT (verdict_final_v4.txt):")
    print("    (2) 7/7 significant   (5) 0/7   (6a) 0/7   (6b) 2/7")
    print("  If (2) and (5) both pass here, entanglement is task dependent and")
    print("  the paper's conclusion changes.  If the pattern repeats, the cause")
    print("  is the architecture, not the target.")


if __name__ == "__main__":
    main()
