#!/usr/bin/env python3
"""
=============================================================================
H3 -- SchNet / PaiNN baseline on the circuit's own splits
=============================================================================
A deep graph network trained on the circuit's own splits is the reference the
parameter-efficiency claim is read against, so its error has to be measured
rather than quoted from elsewhere.

`mgqc/experiments/_gnn.py` already implements SchNet and PaiNN, but its `main()`
reads the train/test split out of the benchmark cache, which is the published
STRUCTURE-level split -- conformers of the same molecule land on both sides.
Every number in `improvement/` uses the molecule-level split instead, so the
model code is imported and handed the same split and the same seeds the circuit
saw.  Nothing else is changed.

`residual=True` matches the circuit's setup: the composition model is fitted on
the training split and the network learns the structural residual.

The parameter count is reported next to the MAE, because that is the axis the
paper's C5 claim lives on: ~10^5 parameters against the circuit's ~10^2.
=============================================================================
"""
import argparse, os, sys, time
import numpy as np

from .. import core as C
sys.path.append(C.PAPER)


def count_params(model_name, hidden, n_basis, n_inter, cutoff):
    import torch
    from . import _gnn as G
    cls = G.SchNet if model_name == "schnet" else G.PaiNN
    m = cls(hidden=hidden, n_basis=n_basis, n_inter=n_inter, cutoff=cutoff)
    return int(sum(p.numel() for p in m.parameters()))


def job(config, seed, model_name, epochs, hidden, n_inter, split, device):
    import torch
    from . import _gnn as G
    from sklearn.metrics import mean_absolute_error, r2_score

    mols = C.load_config(config)
    tr, te = C.make_split(mols, split, seed)
    # Checkpoint selection on a validation split carved from the TRAINING molecules
    # (10 %, molecule level, seeded), so that the test set is seen once.  The
    # original release selected the checkpoint on the test set.
    sub = [mols[i] for i in tr]
    tr_in, va_in = C.make_split(sub, split, seed, test_size=0.10)
    tr_fit, va = np.asarray(tr)[np.asarray(tr_in)], np.asarray(tr)[np.asarray(va_in)]
    np.random.seed(seed); torch.manual_seed(seed)

    t0 = time.time()
    preds, _ = G.train_gnn(mols, tr_fit, te, model_name=model_name, epochs=epochs,
                           batch_size=32, lr=1e-3, hidden=hidden, n_basis=32,
                           n_inter=n_inter, cutoff=5.0, residual=True,
                           device=device, verbose=False, val_idx=va)
    el = time.time() - t0

    y = np.array([m["eAT"] for m in mols])
    arch = C.Arch(n_qubits=C.qubits_for(config), epochs=0, train_var=False)
    ds = C.Dataset(config, arch, split, seed)   # only for the isomer metrics
    row = dict(config=config, seed=seed, arm=f"{model_name}_h{hidden}_l{n_inter}",
               model=model_name, hidden=hidden, n_inter=n_inter, epochs=epochs,
               split=split, n_train=len(tr), n_test=len(te),
               n_params=count_params(model_name, hidden, 32, n_inter, 5.0),
               mae=float(mean_absolute_error(y[te], preds)),
               r2=float(r2_score(y[te], preds)), time_s=round(el, 1))
    row.update(C.isomer_metrics(ds, te, preds))
    print(f"    {config} s{seed} {row['arm']:16s} MAE {row['mae']:.3f}  "
          f"iso {row['isomer_mae']:.3f}  np {row['n_params']}  ({el:.0f}s)",
          flush=True)
    return [row]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="A1,A2,B1,B2,B3,B4,B5")
    p.add_argument("--models", default="schnet")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--n-inter", type=int, default=3)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--split", default="molecule")
    p.add_argument("--device", default=None)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", default=C.RESULTS)
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)

    configs = a.configs.split(",")
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    args = [(c, s, m, a.epochs, a.hidden, a.n_inter, a.split, a.device)
            for m in a.models.split(",") for c in configs for s in seeds]

    print("=" * 78)
    print(f"  H3 -- GNN baseline on the circuit's molecule-level splits")
    print(f"  models {a.models}  hidden {a.hidden}  layers {a.n_inter}  "
          f"epochs {a.epochs}  seeds {len(seeds)}")
    print("=" * 78)
    rows = C.parallel_jobs(job, args, a.jobs, desc="H3")
    C.write_csv(os.path.join(a.out, f"H3_gnn_baseline{a.tag}.csv"), rows)

    import csv, glob
    from collections import defaultdict
    Q = defaultdict(dict)
    for f in glob.glob(os.path.join(a.out, "E1_sevenconfig*canon*.csv")):
        for r in csv.DictReader(open(f)):
            if r.get("mae") and r["arm"] == "zz_bytype_r3":
                Q[r["config"]][int(r["seed"])] = float(r["mae"])
                if r.get("isomer_mae"):
                    Q[r["config"] + "|iso"][int(r["seed"])] = float(r["isomer_mae"])
                if r.get("n_params"):
                    Q[r["config"] + "|np"][int(r["seed"])] = float(r["n_params"])

    by = defaultdict(list)
    for r in rows:
        by[(r["config"], r["arm"])].append(r)
    print("\n" + "=" * 78)
    print("  H3 -- GNN vs the circuit, same splits and seeds")
    print("=" * 78)
    print(f"  {'config':<8}{'GNN MAE':>10}{'circuit':>10}{'ratio':>9}"
          f"{'GNN iso':>10}{'circ iso':>10}{'GNN np':>10}{'circ np':>9}")
    for c in configs:
        for k in sorted({k[1] for k in by if k[0] == c}):
            rs = by[(c, k)]
            g = np.mean([r["mae"] for r in rs])
            gi = np.nanmean([r["isomer_mae"] for r in rs])
            gp = int(np.mean([r["n_params"] for r in rs]))
            q = np.mean(list(Q.get(c, {}).values())) if Q.get(c) else np.nan
            qi = np.nanmean(list(Q.get(c + "|iso", {}).values())) if Q.get(c + "|iso") else np.nan
            qp = int(np.mean(list(Q.get(c + "|np", {}).values()))) if Q.get(c + "|np") else 0
            print(f"  {c:<8}{g:>10.3f}{q:>10.3f}{q / g:>9.2f}x"
                  f"{gi:>10.3f}{qi:>10.3f}{gp:>10d}{qp:>9d}")
    print("\n  'ratio' is circuit MAE / GNN MAE -- how many times the GNN's error")
    print("  the circuit makes, at 1/1000 the parameters.  Report both numbers.")


if __name__ == "__main__":
    main()
