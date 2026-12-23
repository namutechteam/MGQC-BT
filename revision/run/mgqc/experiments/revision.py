#!/usr/bin/env python3
"""
=============================================================================
Revision experiments (Scientific Reports, December 2025 reviews)
=============================================================================
  check            unit check of the stratified shuffle (no training)
  bondtype-counts  bond-type vocabulary with occurrence counts per configuration   (Reviewer 2, item 3)
  krr-tuned        KRR-res with alpha x gamma selected by 5-fold CV inside training (Reviewer 3, Q3)
  isomer-groupings per-molecule predictions of the element-pair-only and
                   length-quantile groupings, for within-group metrics and top-1  (Reviewer 1, item 4)
  curves           per-epoch loss and gradient norm, alpha = 0 control vs circuit (Reviewer 2, item 1)
  stratified       randomization inside a stratum: keep the element pair and
                   redraw the order proxy, or the converse                         (Reviewer 2 / Reviewer 3, Q4)
All arms use the published circuit settings (zz, alpha 0.1, three rounds,
100 epochs, canonical order, readout scaler, vocabulary from training).
=============================================================================
"""
import argparse, os, sys, time, json
import numpy as np

from .. import core as C

BASE = dict(entangler="zz", alpha=0.1, alpha_mode="bytype", n_rounds=3, epochs=100,
            readout_scaler=True, canonical_order=True, types_from_train=True)
SEEDS = {"A2": 10, "B5": 40}


def seeds_for(config, n, seed0=42):
    return list(range(seed0, seed0 + (n or SEEDS.get(config, 20))))


def circuit_arch(config, **kw):
    a = dict(BASE); a.update(kw)
    return C.Arch(n_qubits=C.qubits_for(config), **a)


# ----------------------------------------------------------------------------
def check(a):
    for mode in ("within_elem", "within_order"):
        arch = circuit_arch("B5", alpha_mode="bytype_shuffled", shuffle_mode=mode)
        ds = C.Dataset("B5", arch, "molecule", 42)
        keys = ds.type_keys
        n_same = n_tot = 0
        for rec in ds.bonds:
            for (i, j, J, t, t_sh) in rec:
                if t == ds.other_type:
                    continue
                n_tot += 1; n_same += int(t == t_sh)
                k, ks = keys[t], keys[t_sh]
                if mode == "within_elem":
                    assert k[:2] == ks[:2], (k, ks)
                else:
                    assert k[2] == ks[2], (k, ks)
        print(f"  {mode:13s} ok: {n_tot} bonds, {n_same/n_tot:.1%} keep their own type")


# ----------------------------------------------------------------------------
def bondtype_counts(a):
    rows = {}
    for config in a.configs.split(","):
        nq = C.qubits_for(config)
        arch = circuit_arch(config)
        ds = C.Dataset(config, arch, "molecule", 42)
        idx_all, cnt_all = C.build_bond_types(ds.mols, nq, arch.bond_type_scheme)
        mols_tr = [ds.mols[i] for i in ds.train_idx]
        idx_tr, cnt_tr = C.build_bond_types(mols_tr, nq, arch.bond_type_scheme)
        for k, n in cnt_all.items():
            rows.setdefault(C.type_label(k), {})[config] = (n, cnt_tr.get(k, 0))
        print(f"  {config}: {len(cnt_all)} types over all molecules, {len(cnt_tr)} in the seed-42 training split")
    out = []
    for lab in sorted(rows, key=lambda l: -sum(v[0] for v in rows[l].values())):
        r = dict(bond_type=lab)
        for c in a.configs.split(","):
            n, ntr = rows[lab].get(c, (0, 0))
            r[f"{c}_all"] = n; r[f"{c}_train42"] = ntr
        out.append(r)
    path = os.path.join(a.out, "REV_bondtype_counts.csv")
    C.write_csv(path, out); print("wrote", path, len(out), "types")


# ----------------------------------------------------------------------------
def _cm_features(ds, nq):
    cm = np.zeros((len(ds.mols), nq))
    for k, m in enumerate(ds.mols):
        e = np.asarray(m["cm_eig"], float)
        cm[k, :min(len(e), nq)] = e[:nq]
    return cm


GRIDS = {"paper": {"alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0], "gamma": [1e-3, 1e-2, 1e-1, 1.0]},
         "wide":  {"alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
                   "gamma": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]}}


def krr_job(config, seed, grid_name="paper"):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GridSearchCV
    from sklearn.metrics import mean_absolute_error
    nq = C.qubits_for(config)
    ds = C.Dataset(config, circuit_arch(config), "molecule", seed)
    tr, te = ds.train_idx, ds.test_idx
    cm = _cm_features(ds, nq)
    sc = StandardScaler().fit(cm[tr])
    Xtr, Xte = sc.transform(cm[tr]), sc.transform(cm[te])
    grid = GRIDS[grid_name]
    rows, preds = [], []
    for name, model in [("krr_res", KernelRidge(alpha=0.001, kernel="rbf", gamma=0.01)),
                        ("krr_res_cv", GridSearchCV(KernelRidge(kernel="rbf"), grid, cv=5,
                                                    scoring="neg_mean_absolute_error"))]:
        model.fit(Xtr, ds.y_target[tr])
        pz = model.predict(Xte)
        pred = ds.y_comp[te] + pz * ds.res_std + ds.res_mean
        best = model.best_params_ if hasattr(model, "best_params_") else dict(alpha=0.001, gamma=0.01)
        r = dict(config=config, seed=seed, arm=name, alpha=best["alpha"], gamma=best["gamma"],
                 n_train=len(tr), n_test=len(te),
                 mae=float(mean_absolute_error(ds.y_raw[te], pred)))
        r.update(C.isomer_metrics(ds, te, pred))
        rows.append(r)
        groups = {}
        for k in te:
            groups.setdefault(ds.formula_key[k], []).append(k)
        for pos, k in enumerate(te):
            preds.append(dict(config=config, seed=seed, arm=name, mol_index=int(k),
                              formula=ds.mols[k]["formula"], y_true=float(ds.y_raw[k]),
                              pred=float(pred[pos]),
                              in_isomer_grp=int(len(groups[ds.formula_key[k]]) > 1),
                              isomer_grp_size=len(groups[ds.formula_key[k]])))
    print(f"  {config} s{seed}  fixed {rows[0]['mae']:.3f}  cv {rows[1]['mae']:.3f} "
          f"(alpha {best['alpha']}, gamma {best['gamma']})", flush=True)
    return [("row", r) for r in rows] + [("pred", p) for p in preds]


def krr_tuned(a):
    args = [(c, s, a.grid) for c in a.configs.split(",") for s in seeds_for(c, a.seeds)]
    res = C.parallel_jobs(krr_job, args, a.jobs, desc="REV-krr")
    C.write_csv(os.path.join(a.out, f"REV_krr_tuned{a.tag}.csv"), [r for k, r in res if k == "row"])
    C.write_csv(os.path.join(a.out, f"REV_krr_tuned_pred{a.tag}.csv"), [r for k, r in res if k == "pred"])
    print("wrote REV_krr_tuned.csv / REV_krr_tuned_pred.csv")


# ----------------------------------------------------------------------------
def grouping_job(config, seed, arms):
    out = []
    for arm in arms:
        t0 = time.time()
        arch = circuit_arch(config, group_mode=arm)
        row, tr, pred = C.run_arm(config, arch, seed=seed, split_level="molecule",
                                  extra=dict(arm=arm, kind="quantum", group_mode=arm))
        ds = tr.ds; te = ds.test_idx
        groups = {}
        for k in te:
            groups.setdefault(ds.formula_key[k], []).append(k)
        for pos, k in enumerate(te):
            out.append(("pred", dict(config=config, seed=seed, arm=arm, mol_index=int(k),
                                     formula=ds.mols[k]["formula"], y_true=float(ds.y_raw[k]),
                                     pred=float(pred[pos]),
                                     in_isomer_grp=int(len(groups[ds.formula_key[k]]) > 1),
                                     isomer_grp_size=len(groups[ds.formula_key[k]]))))
        out.append(("row", row))
        print(f"  {config} s{seed} {arm:5s} MAE {row['mae']:.4f}  groups {ds.n_types_train:3d} "
              f"({time.time()-t0:.0f}s)", flush=True)
    return out


def isomer_groupings(a):
    arms = a.arms.split(",")
    args = [(c, s, arms) for c in a.configs.split(",") for s in seeds_for(c, a.seeds)]
    res = C.parallel_jobs(grouping_job, args, a.jobs, desc="REV-iso")
    tag = a.tag
    C.write_csv(os.path.join(a.out, f"REV_isomer_groupings{tag}.csv"), [r for k, r in res if k == "row"])
    C.write_csv(os.path.join(a.out, f"REV_isomer_groupings_pred{tag}.csv"), [r for k, r in res if k == "pred"])
    print("wrote REV_isomer_groupings*.csv")


# ----------------------------------------------------------------------------
def curves_job(config, seed):
    out = []
    for arm, kw in [("zz_bytype_r3", dict()),
                    ("none_r3", dict(entangler="none", alpha=0.0, alpha_mode="fixed"))]:
        arch = circuit_arch(config, **kw)
        row, tr, _ = C.run_arm(config, arch, seed=seed, split_level="molecule",
                               extra=dict(arm=arm))
        for t in tr.traj:
            out.append(dict(config=config, seed=seed, arm=arm, **t))
        print(f"  {config} s{seed} {arm:13s} MAE {row['mae']:.4f}  loss {row['loss_first']:.4f} -> "
              f"{row['loss_last']:.4f}  |g|_last {row['grad_norm_last']:.2e}", flush=True)
    return out


def curves(a):
    args = [(c, s) for c in a.configs.split(",") for s in seeds_for(c, a.seeds)]
    rows = C.parallel_jobs(curves_job, args, a.jobs, desc="REV-curves")
    C.write_csv(os.path.join(a.out, "REV_curves.csv"), rows); print("wrote REV_curves.csv")


# ----------------------------------------------------------------------------
def stratified_job(config, seed, modes):
    out = []
    for mode in modes:
        t0 = time.time()
        arch = circuit_arch(config, alpha_mode="bytype_shuffled", shuffle_mode=mode)
        row, tr, _ = C.run_arm(config, arch, seed=seed, split_level="molecule",
                               extra=dict(arm=f"zz_shuffled_{mode}", kind="quantum",
                                          shuffle_mode=mode))
        out.append(row)
        print(f"  {config} s{seed} {mode:13s} MAE {row['mae']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    return out


def stratified(a):
    modes = a.arms.split(",")
    args = [(c, s, modes) for c in a.configs.split(",") for s in seeds_for(c, a.seeds)]
    rows = C.parallel_jobs(stratified_job, args, a.jobs, desc="REV-strat")
    C.write_csv(os.path.join(a.out, f"REV_stratified{a.tag}.csv"), rows); print("wrote REV_stratified.csv")


# ----------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "bondtype-counts", "krr-tuned", "isomer-groupings",
                                   "curves", "stratified"])
    p.add_argument("--configs", default="A1,A2,B1,B2,B3,B4,B5")
    p.add_argument("--seeds", type=int, default=0, help="0 = the published count per configuration")
    p.add_argument("--arms", default="")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--tag", default="")
    p.add_argument("--grid", default="paper", choices=list(GRIDS))
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)
    if a.cmd == "isomer-groupings" and not a.arms:
        a.arms = "elem,lenq"
    if a.cmd == "stratified" and not a.arms:
        a.arms = "within_elem,within_order"
    {"check": check, "bondtype-counts": bondtype_counts, "krr-tuned": krr_tuned,
     "isomer-groupings": isomer_groupings, "curves": curves, "stratified": stratified}[a.cmd](a)


if __name__ == "__main__":
    main()
