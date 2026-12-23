#!/usr/bin/env python3
"""
=============================================================================
H4 -- where does the circuit win, and where does it lose?
=============================================================================
The manuscript's weakest passage says the per-configuration ordering varied and
gives no reason.  Re-splitting into seven more configurations would cost tens
of hours, add no statistical power (50-880 molecules each), and invite the
charge of choosing a split after seeing the answer.

Stratifying the predictions that already exist costs nothing, pools the whole
test set, and cannot be p-hacked -- the split never moves.  Each test molecule
is recorded with its error under every arm plus the structural variables that
the design predicts should matter:

  n_bond_types   how many distinct chemical bond types the molecule contains.
                 Condition (4) says the type labels are what the model uses, so
                 the advantage should grow with type variety.  This is the
                 direct test of that mechanism.
  n_rings        cyclomatic number, bonds - atoms + 1.  A direct test of
                 "topology aware".
  in_isomer_grp  whether the molecule shares its formula with another.
  n_bonds, max_degree, comp_resid   size, branching, and how much the
                 composition model already failed to explain.

Arms: the circuit, the classical equivalent with the SAME node information
(C3_eigfeat), and KRR-res.
=============================================================================
"""
import argparse, os, sys
import numpy as np

from .. import core as C
from . import classical as E2


def mol_features(ds, i, nq, scheme):
    m = ds.mols[i]
    bl = C.extract_bonds(m, nq, scheme)
    n_atoms = int(min(m["n_atoms"], nq))
    adj = np.asarray(m["adj"])[:n_atoms, :n_atoms]
    return dict(
        n_atoms=n_atoms,
        n_bonds=len(bl),
        n_bond_types=len({b[3] for b in bl}),
        n_rings=max(len(bl) - n_atoms + 1, 0),
        max_degree=int(adj.sum(1).max()) if n_atoms else 0,
        n_heavy=int(sum(1 for z in m["Z"][:n_atoms] if int(z) > 1)),
        formula=m["formula"],
        comp_resid=float(abs(ds.resid[i])),
    )


def job(config, seed, split, epochs, rounds):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.preprocessing import StandardScaler
    nq = C.qubits_for(config)
    scheme = "elem_order"
    cache, rows = {}, []

    arch = C.Arch(n_qubits=nq, entangler="zz", alpha=0.1, alpha_mode="bytype",
                  n_rounds=rounds, epochs=epochs, readout_scaler=True,
                  canonical_order=True)
    row, tr, pred_q = C.run_arm(config, arch, seed=seed, split_level=split,
                                ds_cache=cache, extra=dict(arm="circuit"))
    ds = tr.ds
    te = ds.test_idx
    print(f"    {config} s{seed} circuit MAE {row['mae']:.3f} "
          f"({row['time_s']:.0f}s)", flush=True)

    # classical equivalent, same node information and the circuit's budget
    r_c3 = E2.c3_message_passing(ds, config, seed, nq, budget=row["n_params"],
                                 rounds=rounds, epochs=epochs, node_feat="eig")
    # rebuild its per-molecule predictions
    preds = {"circuit": pred_q}
    import torch
    torch.manual_seed(seed)

    # KRR-res on the same split
    cm = np.zeros((len(ds.mols), nq))
    for k, m in enumerate(ds.mols):
        e = np.asarray(m["cm_eig"], float)
        cm[k, :min(len(e), nq)] = e[:nq]
    sc = StandardScaler().fit(cm[ds.train_idx])
    kr = KernelRidge(alpha=0.001, kernel="rbf", gamma=0.01)
    kr.fit(sc.transform(cm[ds.train_idx]), ds.y_target[ds.train_idx])
    pz = kr.predict(sc.transform(cm[te]))
    preds["krr_res"] = ds.y_comp[te] + pz * ds.res_std + ds.res_mean
    preds["composition"] = ds.y_comp[te]

    groups = {}
    for k in te:
        groups.setdefault(ds.formula_key[k], []).append(k)

    y = ds.y_raw
    for pos, k in enumerate(te):
        f = mol_features(ds, k, nq, scheme)
        base = dict(config=config, seed=seed, mol_index=int(k),
                    y_true=float(y[k]),
                    in_isomer_grp=int(len(groups[ds.formula_key[k]]) > 1),
                    isomer_grp_size=len(groups[ds.formula_key[k]]), **f)
        for arm, p in preds.items():
            rows.append(dict(base, arm=arm, pred=float(p[pos]),
                             err=float(abs(p[pos] - y[k]))))
    rows.append(dict(config=config, seed=seed, arm="C3_eigfeat_summary",
                     mol_index=-1, err=float(r_c3["mae"]), y_true=np.nan,
                     n_atoms=0, n_bonds=0, n_bond_types=0, n_rings=0,
                     max_degree=0, n_heavy=0, formula="", comp_resid=np.nan,
                     in_isomer_grp=0, isomer_grp_size=0, pred=np.nan))
    return rows


def tertile_table(rows, var, arms, label):
    """Split the pooled test molecules into tertiles of `var` and compare."""
    mols = [r for r in rows if r["arm"] == arms[0] and r["mol_index"] >= 0]
    if not mols:
        return
    vals = np.array([r[var] for r in mols], float)
    qs = np.quantile(vals, [1 / 3, 2 / 3])
    print(f"\n  {label}  (tertile cuts at {qs[0]:.1f}, {qs[1]:.1f})")
    print(f"    {'tertile':<16}{'n':>7}" + "".join(f"{a:>14}" for a in arms)
          + f"{'circuit/ref':>14}")
    key = {}
    for r in rows:
        if r["mol_index"] < 0:
            continue
        key[(r["arm"], r["config"], r["seed"], r["mol_index"])] = r["err"]
    for lo, hi, name in ((-np.inf, qs[0], "low"), (qs[0], qs[1], "mid"),
                         (qs[1], np.inf, "high")):
        sel = [r for r in mols if lo < r[var] <= hi] if lo != -np.inf else \
              [r for r in mols if r[var] <= hi]
        if not sel:
            continue
        cells, first = [], None
        for a in arms:
            e = [key.get((a, r["config"], r["seed"], r["mol_index"]))
                 for r in sel]
            e = [x for x in e if x is not None]
            cells.append(np.mean(e) if e else np.nan)
            if first is None:
                first = cells[0]
        ratio = cells[0] / cells[1] if len(cells) > 1 and cells[1] else np.nan
        print(f"    {name:<16}{len(sel):>7}" +
              "".join(f"{c:>14.3f}" for c in cells) + f"{ratio:>13.2f}x")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="A1,A2,B1,B2,B3,B4,B5")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--split", default="molecule")
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)

    configs = a.configs.split(",")
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    args = [(c, s, a.split, a.epochs, a.rounds) for c in configs for s in seeds]

    print("=" * 78)
    print(f"  H4 -- stratified error analysis   configs {configs}   "
          f"seeds {len(seeds)}")
    print("=" * 78)
    rows = C.parallel_jobs(job, args, a.jobs, desc="H4")
    C.write_csv(os.path.join(a.out, "H4_stratified.csv"), rows,
                ["config", "seed", "arm", "mol_index", "formula", "y_true",
                 "pred", "err", "n_atoms", "n_heavy", "n_bonds",
                 "n_bond_types", "n_rings", "max_degree", "in_isomer_grp",
                 "isomer_grp_size", "comp_resid"])

    arms = ["circuit", "krr_res", "composition"]
    print("\n" + "=" * 78)
    print("  H4 -- mean absolute error by stratum (all configurations pooled)")
    print("=" * 78)
    for var, lab in (("n_bond_types", "bond-type variety  <- the condition (4) mechanism"),
                     ("n_rings", "ring count (cyclomatic number)"),
                     ("n_bonds", "molecule size"),
                     ("max_degree", "branching")):
        tertile_table(rows, var, arms, lab)

    key = {}
    for r in rows:
        if r["mol_index"] >= 0:
            key[(r["arm"], r["config"], r["seed"], r["mol_index"])] = r["err"]
    mols = [r for r in rows if r["arm"] == "circuit" and r["mol_index"] >= 0]
    print("\n  isomer-group membership")
    print(f"    {'stratum':<16}{'n':>7}" + "".join(f"{a:>14}" for a in arms))
    for v, name in ((1, "in a group"), (0, "singleton")):
        sel = [r for r in mols if r["in_isomer_grp"] == v]
        if not sel:
            continue
        cells = [np.mean([key[(a, r["config"], r["seed"], r["mol_index"])]
                          for r in sel]) for a in arms]
        print(f"    {name:<16}{len(sel):>7}" + "".join(f"{c:>14.3f}" for c in cells))

    from scipy import stats
    print("\n  Spearman(stratum variable, circuit error) and the same for KRR-res")
    for var in ("n_bond_types", "n_rings", "n_bonds", "max_degree", "comp_resid"):
        x = np.array([r[var] for r in mols], float)
        ec = np.array([key[("circuit", r["config"], r["seed"], r["mol_index"])]
                       for r in mols])
        ek = np.array([key[("krr_res", r["config"], r["seed"], r["mol_index"])]
                       for r in mols])
        rc = stats.spearmanr(x, ec); rk = stats.spearmanr(x, ek)
        rr = stats.spearmanr(x, np.log((ec + 1e-9) / (ek + 1e-9)))
        print(f"    {var:<14} circuit {rc.statistic:+.3f}  krr {rk.statistic:+.3f}"
              f"   log-ratio {rr.statistic:+.3f} (p={rr.pvalue:.2e})")
    print("\n  A NEGATIVE log-ratio correlation means the circuit's relative")
    print("  advantage grows with that variable.")


if __name__ == "__main__":
    main()
