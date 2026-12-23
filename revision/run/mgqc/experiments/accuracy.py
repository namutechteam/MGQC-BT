#!/usr/bin/env python3
"""
=============================================================================
E1 -- KRR-res head to head, seven configurations
=============================================================================
This is the number the paper's form turns on.  In the audit
 MGQC went 0-7 against KRR on composition
residuals; with the readout fixed it went 1-6 (readout standardisation).  The G2c circuit --
per-type couplings, three message-passing rounds, standardised readout -- beat
it on both configurations it was run on (B5 0.438 vs 0.487, B3 0.517 vs 0.576),
but with no paired p value and on 2 of 7 configurations.

Arms, all on the SAME split and the SAME seeds so every comparison is paired:

  quantum   zz_bytype_r3      the published IsingZZ entangler, per-type alpha
            xy_bytype_r3      the excitation-preserving alternative
  control   none_r3           alpha = 0, same depth, same parameter count   -> (2)
            zz_fixed_r3       one hardcoded alpha, same depth               -> (5)
            xy_shuffled_r3    type ids randomised, same parameter count     -> (4)
  classical krr_res           KRR on composition residuals    <- the contest
            krr_cos_cl        KRR on cos of the CL spectrum                 -> (3)
            ridge_raw_eig     ridge on the raw CL spectrum                  -> (1)
            composition       composition model alone

zz is a headline arm, not a control, because G2c found zz_bytype and xy_bytype
indistinguishable (B5 0.463 vs 0.438, p = 0.68) and zz AHEAD on B3 (0.485 vs
0.517).  If the win survives here it is a win for per-type learned couplings,
and the entangler can stay exactly as the manuscript already has it.

Both readouts (ridge and RBF kernel ridge) are evaluated off one trained
circuit -- the readout is fitted on finished features, so this costs one extra
fit rather than one extra training run.

No qubit cap: n_qubits = the configuration's atom limit (A1 -> 11, rest -> 13).
=============================================================================
"""
import argparse, os, sys
import numpy as np

from .. import core as C

QUANTUM = [
    ("zz_bytype_r3",   dict(entangler="zz", alpha=0.1, alpha_mode="bytype")),
    ("xy_bytype_r3",   dict(entangler="xy", alpha=0.1, alpha_mode="bytype")),
    ("none_r3",        dict(entangler="none", alpha=0.0, alpha_mode="fixed")),
    ("zz_fixed_r3",    dict(entangler="zz", alpha=0.1, alpha_mode="fixed")),
    ("xy_shuffled_r3", dict(entangler="xy", alpha=0.1, alpha_mode="bytype_shuffled")),
    # R6-A.  The original control shuffled the type ids AND swapped the
    # entangler, so "zz_bytype vs xy_shuffled" moved two things at once.  ZZ
    # genuinely beats XY on A1 (-12.2%) and B1 (-9.1%), and that difference was
    # being charged to the bond-type effect.  This arm closes the comparison
    # inside ZZ.  t_sh is untouched: `Dataset` draws it from
    # default_rng(10_000 + seed) with the same arch, so this arm sees exactly
    # the same random regrouping xy_shuffled_r3 saw.
    ("zz_shuffled_r3", dict(entangler="zz", alpha=0.1, alpha_mode="bytype_shuffled")),
]

# Every comparison the verdict needs, as (quantum arm, reference).
COMPARISONS = [
    ("krr_res",        "the contest -- condition on which the paper's form turns"),
    ("none_r3",        "condition (2): entanglement vs its own alpha = 0"),
    ("zz_fixed_r3",    "condition (5) decomposed: per-type vs one fixed alpha"),
    ("zz_shuffled_r3", "condition (4), matched: same entangler, random groups"),
    ("xy_shuffled_r3", "condition (4), confounded: also swaps ZZ -> XY"),
    ("krr_cos_cl",     "condition (3): best classical feature transform"),
    ("ridge_raw_eig",  "condition (1): the stated classical equivalent"),
]


def classical_rows(ds, config, seed, nq):
    """Classical references on this exact split.  Hyper-parameters are either
    fixed or chosen by CV inside the training split only."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV
    from sklearn.metrics import mean_absolute_error, r2_score

    tr, te = ds.train_idx, ds.test_idx
    eig = np.zeros((len(ds.mols), nq)); cm = np.zeros((len(ds.mols), nq))
    for i, m in enumerate(ds.mols):
        e = np.asarray(m["lap_eig_coulomb"], float)
        eig[i, :min(len(e), nq)] = e[:nq]
        e2 = np.asarray(m["cm_eig"], float)
        cm[i, :min(len(e2), nq)] = e2[:nq]
    gmax = np.max(np.abs(eig[tr])) + 1e-10
    cos_eig = np.cos(eig * np.pi / gmax)

    out = []

    def record(name, X, model, n_params):
        sc = StandardScaler().fit(X[tr])
        model.fit(sc.transform(X[tr]), ds.y_target[tr])
        pz = model.predict(sc.transform(X[te]))
        pred = ds.y_comp[te] + pz * ds.res_std + ds.res_mean
        r = dict(config=config, seed=seed, arm=name, kind="classical",
                 n_qubits=nq, n_params=n_params,
                 n_train=len(tr), n_test=len(te),
                 mae=float(mean_absolute_error(ds.y_raw[te], pred)),
                 r2=float(r2_score(ds.y_raw[te], pred)))
        r.update(C.isomer_metrics(ds, te, pred))
        # A classical arm has one number; it is carried under both readout
        # keys so the quantum-with-KRR-readout table pairs against the same
        # reference rather than a differently-sized subset.
        for k in ("ridge", "krr"):
            r[f"mae_{k}"] = r["mae"]
            r[f"isomer_mae_{k}"] = r["isomer_mae"]
            r[f"isomer_rho_{k}"] = r["isomer_rho"]
        out.append(r)

    # KRR-res: the published baseline's hyper-parameters, unchanged.
    record("krr_res", cm, KernelRidge(alpha=0.001, kernel="rbf", gamma=0.01),
           len(tr))
    # Best classical transform of the same spectrum the circuit encodes.
    grid = {"alpha": [1e-3, 1e-2, 1e-1, 1.0], "gamma": [1e-3, 1e-2, 5e-2, 1e-1, 1.0]}
    record("krr_cos_cl", cos_eig,
           GridSearchCV(KernelRidge(kernel="rbf"), grid, cv=5,
                        scoring="neg_mean_absolute_error"), len(tr))
    record("ridge_raw_eig", eig, Ridge(alpha=1.0), nq + 1)

    from sklearn.metrics import mean_absolute_error as mae_f
    pred = ds.y_comp[te]
    r = dict(config=config, seed=seed, arm="composition", kind="classical",
             n_qubits=nq, n_params=0, n_train=len(tr), n_test=len(te),
             mae=float(mae_f(ds.y_raw[te], pred)),
             r2=float(r2_score(ds.y_raw[te], pred)))
    r.update(C.isomer_metrics(ds, te, pred))
    for k in ("ridge", "krr"):
        r[f"mae_{k}"] = r["mae"]
        r[f"isomer_mae_{k}"] = r["isomer_mae"]
        r[f"isomer_rho_{k}"] = r["isomer_rho"]
    out.append(r)
    return out


def job(config, seed, epochs, split, rounds, only_arm=None, canonical=False,
        tft=False):
    """One (config, seed).  `only_arm` narrows it to a single arm so that a
    large configuration can be spread over arm-level jobs instead of being
    limited to one worker per seed -- A2 is 2,639 training molecules, where
    five arms in series is ~3 h on one core and ~1 h spread out."""
    nq = C.qubits_for(config)
    cache, rows, alph = {}, [], []
    arms = QUANTUM if only_arm is None else [x for x in QUANTUM
                                             if x[0] == only_arm]
    for name, kw in arms:
        arch = C.Arch(n_qubits=nq, n_rounds=rounds, epochs=epochs,
                      readout_scaler=True, canonical_order=canonical,
                      types_from_train=tft, **kw)
        row, tr, _ = C.run_arm(config, arch, seed=seed, split_level=split,
                               ds_cache=cache, readouts=("ridge", "krr"),
                               extra=dict(arm=name, kind="quantum"))
        rows.append(row)
        if kw["alpha_mode"] == "bytype":
            for t, key in enumerate(tr.ds.type_keys):
                alph.append(dict(config=config, seed=seed, arm=name,
                                 n_qubits=nq, type_id=t,
                                 type=C.type_label(key),
                                 n_bonds=tr.ds.type_count[key],
                                 alpha_learned=float(tr.alpha[t])))
        print(f"    {config} s{seed} {name:16s} MAE {row['mae']:.3f} "
              f"(krr {row.get('mae_krr', float('nan')):.3f})  "
              f"iso {row['isomer_mae']:.3f}  np {row['n_params']}  "
              f"({row['time_s']:.0f}s)", flush=True)
        ds = tr.ds
    # The classical references are seconds; attach them to one arm only so
    # they are not recomputed once per arm-level job.
    if only_arm in (None, QUANTUM[0][0]):
        rows += classical_rows(ds, config, seed, nq)
        print(f"    {config} s{seed} classical: " +
              "  ".join(f"{r['arm']} {r['mae']:.3f}" for r in rows[-4:]),
              flush=True)
    return [("row", r) for r in rows] + [("alpha", r) for r in alph]


def report(rows, configs, out_dir, readout_key="mae"):
    by = {}
    for r in rows:
        by.setdefault((r["config"], r["arm"]), []).append(r)

    def vals(cfg, arm):
        rs = by.get((cfg, arm), [])
        return np.array([r[readout_key] for r in rs
                         if r.get(readout_key) is not None
                         and r.get(readout_key) == r.get(readout_key)], float)

    print("\n" + "=" * 78)
    print(f"  E1 -- MAE by configuration and arm   [{readout_key}]")
    print("=" * 78)
    all_arms = [a for a, _ in QUANTUM] + ["krr_res", "krr_cos_cl",
                                          "ridge_raw_eig", "composition"]
    print(f"  {'arm':<17}" + "".join(f"{c:>11}" for c in configs))
    for a in all_arms:
        cells = []
        for c in configs:
            v = vals(c, a)
            cells.append(f"{v.mean():.3f}" if len(v) else "-")
        print(f"  {a:<17}" + "".join(f"{x:>11}" for x in cells))

    paired = []
    print("\n" + "=" * 78)
    print("  E1 -- paired comparisons, per configuration")
    print("=" * 78)
    for ref, why in COMPARISONS:
        print(f"\n  vs {ref}   ({why})")
        print(f"    {'config':<8}{'arm':<17}{'quantum':>9}{'ref':>9}"
              f"{'rel':>9}{'wins':>8}{'p':>9}")
        for c in configs:
            for q, _ in QUANTUM[:2]:
                A, B = vals(c, q), vals(c, ref)
                n = min(len(A), len(B))
                if n < 2:
                    continue
                st = C.paired_test(A[:n], B[:n])
                flag = " *" if (st["p"] == st["p"] and st["p"] < 0.05
                                and st["rel"] < 0) else ""
                print(f"    {c:<8}{q:<17}{A[:n].mean():>9.3f}{B[:n].mean():>9.3f}"
                      f"{st['rel']:>+9.1%}{st['wins']:>6}/{n}{st['p']:>9.4f}{flag}")
                paired.append(dict(config=c, quantum=q, reference=ref,
                                   readout=readout_key,
                                   mae_quantum=float(A[:n].mean()),
                                   mae_reference=float(B[:n].mean()),
                                   rel=st["rel"], wins=st["wins"], n_seeds=n,
                                   p=st["p"], reason=why))

    print("\n" + "=" * 78)
    print("  E1 -- seven-configuration tally (sign test over configurations)")
    print("=" * 78)
    from scipy import stats
    for ref, _ in COMPARISONS:
        for q, _ in QUANTUM[:2]:
            wins = sig = tot = 0
            for c in configs:
                A, B = vals(c, q), vals(c, ref)
                n = min(len(A), len(B))
                if n < 2:
                    continue
                tot += 1
                st = C.paired_test(A[:n], B[:n])
                if st["rel"] < 0:
                    wins += 1
                    if st["p"] < 0.05:
                        sig += 1
            if tot:
                sp = stats.binomtest(wins, tot, 0.5).pvalue
                print(f"  {q:<17} vs {ref:<17}  {wins}/{tot} configs won "
                      f"({sig} significant)   sign-test p={sp:.4f}")
    return paired


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="B5,B2,B3,A1,B1,B4")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--split", default="molecule")
    p.add_argument("--jobs", type=int, default=28)
    p.add_argument("--canonical", action="store_true",
                   help="deterministic atom -> qubit map (F1 arm F)")
    p.add_argument("--split-arms", action="store_true",
                   help="one job per (config, seed, arm) -- use for A2")
    p.add_argument("--tag", default="")
    p.add_argument("--arms", default=None,
                   help="comma-separated subset of the quantum arms to run "
                        "(default: all).  Each named arm becomes its own job.")
    p.add_argument("--types-from-train", action="store_true",
                   help="build the bond-type vocabulary from the training "
                        "molecules only (removes the support leak)")
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)

    configs = a.configs.split(",")
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    if a.arms:
        known = dict(QUANTUM)
        sel = a.arms.split(",")
        bad = [x for x in sel if x not in known]
        if bad:
            raise SystemExit(f"unknown arm(s) {bad}; choose from {list(known)}")
        args = [(c, s, a.epochs, a.split, a.rounds, q, a.canonical,
                 a.types_from_train)
                for c in configs for s in seeds for q in sel]
    elif a.split_arms:
        args = [(c, s, a.epochs, a.split, a.rounds, q, a.canonical,
                 a.types_from_train)
                for c in configs for s in seeds for q, _ in QUANTUM]
    else:
        args = [(c, s, a.epochs, a.split, a.rounds, None, a.canonical,
                 a.types_from_train)
                for c in configs for s in seeds]

    print("=" * 78)
    print(f"  E1 -- seven-configuration head to head")
    print(f"  configs {configs}   seeds {len(seeds)}   rounds {a.rounds}   "
          f"epochs {a.epochs}")
    print("=" * 78)
    tagged = C.parallel_jobs(job, args, a.jobs, desc="E1")
    rows = [r for k, r in tagged if k == "row"]
    alph = [r for k, r in tagged if k == "alpha"]

    C.write_csv(os.path.join(a.out, f"E1_sevenconfig{a.tag}.csv"), rows,
                ["config", "arm", "kind", "seed", "n_qubits", "n_params",
                 "n_train", "n_test", "mae", "mae_ridge", "mae_krr", "r2",
                 "isomer_mae", "isomer_mae_krr", "isomer_rho", "isomer_rho_krr",
                 "n_isomer_groups", "loss_drop", "param_shift_rel", "time_s"])
    C.write_csv(os.path.join(a.out, f"E1_alpha_learned{a.tag}.csv"), alph)

    paired = report(rows, configs, a.out, "mae")
    paired += report(rows, configs, a.out, "mae_krr")
    C.write_csv(os.path.join(a.out, f"E1_paired{a.tag}.csv"), paired)


if __name__ == "__main__":
    main()
