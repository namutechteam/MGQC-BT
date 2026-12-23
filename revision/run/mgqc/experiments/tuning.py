#!/usr/bin/env python3
"""
=============================================================================
N3 -- tune the classical baselines, and the circuit, on the same footing
=============================================================================
Neither the matched classical model nor SchNet had its hyper-parameters
searched in the first pass: C3 was pinned to the circuit's lr, epochs, hop count
and parameter budget, and SchNet ran at the existing code's defaults.  That
makes conditions (6) and (7) CONSERVATIVE -- the circuit loses to untuned
classical models, and tuning them can only widen the gap.

Conservative is not the problem.  The problem is that a referee who reads
"we did not tune the baselines" concludes the controlled comparison was sloppy,
and that comparison is this paper's main asset.

So both sides are searched over comparable grids, and -- this is the half that
keeps it honest -- THE CIRCUIT IS SEARCHED TOO.  Tuning only the classical side
would be unfair in the opposite direction and would invite the mirror-image
objection.

Every selection is made by cross-validation INSIDE the training split.  The
test split is touched once, by the selected configuration.
=============================================================================
"""
import argparse, itertools, os, sys, time
import numpy as np

from .. import core as C
from . import classical as E2


def inner_split(ds, frac=0.75, seed=0):
    """A validation fold carved out of the TRAINING molecules only."""
    tr = np.asarray(ds.train_idx)
    g = C.group_labels([ds.mols[i] for i in tr], "molecule")
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=1 - frac, random_state=seed)
    a, b = next(gss.split(np.arange(len(tr)), groups=g))
    return tr[a], tr[b]


def circuit_grid():
    return [dict(n_rounds=r, lr=lr, epochs=ep)
            for r in (3, 4, 5) for lr in (0.02, 0.05, 0.1) for ep in (100, 300)]


def c3_grid():
    return [dict(rounds=r, lr=lr, epochs=ep)
            for r in (2, 3, 4) for lr in (0.02, 0.05, 0.1) for ep in (100, 300)]


def _trainer(ds, arch, seed, device):
    """CPU adjoint path or the batched GPU path.  selftest T8/T9 require the
    two to agree to 1e-14 on gradients and ~1e-10 on the reported MAE, so the
    choice is a speed decision, not a numerical one."""
    if device == "cuda":
        from .. import _gpu as gpu_sim
        return gpu_sim.GPUTrainer(ds, arch, seed=seed)
    return C.Trainer(ds, arch, seed=seed)


def eval_circuit(config, seed, split, hp, tr_idx, va_idx, nq, device="cpu"):
    """Fit on tr_idx, score on va_idx, without touching the real test split."""
    from sklearn.metrics import mean_absolute_error
    arch = C.Arch(n_qubits=nq, entangler="zz", alpha=0.1, alpha_mode="bytype",
                  readout_scaler=True, canonical_order=True,
                  types_from_train=True, **hp)
    ds = C.Dataset(config, arch, split, seed)
    ds.train_idx, ds.test_idx = tr_idx, va_idx
    t = _trainer(ds, arch, seed, device).fit()
    pred = t.predict_eV(va_idx)
    return float(mean_absolute_error(ds.y_raw[va_idx], pred)), arch


def run_circuit(config, seed, split, arch, device="cpu"):
    """Train on the real training split and score on the real test split."""
    from sklearn.metrics import mean_absolute_error
    ds = C.Dataset(config, arch, split, seed)
    t = _trainer(ds, arch, seed, device).fit()
    pred = t.predict_eV(ds.test_idx)
    n_par = (arch.n_var_params() * int(arch.train_var)
             + (ds.n_types if arch.alpha_mode != "fixed" else 0)
             + arch.n_features() + 1)
    return float(mean_absolute_error(ds.y_raw[ds.test_idx], pred)), n_par


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="B5,B3,A1")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--split", default="molecule")
    p.add_argument("--models", default="circuit,c3,schnet")
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--tag", default="")
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)

    models = a.models.split(",")
    configs = a.configs.split(",")
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    args = [(c, s, a.split, models, a.device) for c in configs for s in seeds]

    print("=" * 78)
    print(f"  N3 -- matched hyper-parameter search, selection by inner CV only")
    print(f"  models {models}   configs {configs}   seeds {len(seeds)}")
    print("=" * 78)
    rows = C.parallel_jobs(job, args, a.jobs, desc="N3")
    C.write_csv(os.path.join(a.out, f"N3_baseline_tuning{a.tag}.csv"), rows)

    by = {}
    for r in rows:
        by.setdefault((r["config"], r["model"]), []).append(r)
    print("\n" + "=" * 78)
    print("  N3 -- selected configuration and its test MAE")
    print("=" * 78)
    print(f"  {'config':<8}{'model':<10}{'test MAE (tuned)':>19}"
          f"{'test MAE (default)':>21}{'change':>10}")
    for c in configs:
        for m in models:
            rs = by.get((c, m), [])
            if not rs:
                continue
            t_ = np.mean([r["mae_tuned"] for r in rs])
            d_ = np.mean([r["mae_default"] for r in rs])
            print(f"  {c:<8}{m:<10}{t_:>13.3f} +-{np.std([r['mae_tuned'] for r in rs]):<4.3f}"
                  f"{d_:>15.3f} +-{np.std([r['mae_default'] for r in rs]):<4.3f}"
                  f"{(t_ - d_) / d_:>+10.1%}")
        print()
    print("=" * 78)
    print("  Conditions (6) and (7) with BOTH sides tuned")
    print("=" * 78)
    for c in configs:
        q = {r["seed"]: r["mae_tuned"] for r in by.get((c, "circuit"), [])}
        for m, lab in (("c3", "(6b) vs C3_eigfeat"), ("schnet", "(7) vs SchNet")):
            o = {r["seed"]: r["mae_tuned"] for r in by.get((c, m), [])}
            s = sorted(set(q) & set(o))
            if len(s) < 3:
                continue
            st = C.paired_test(np.array([q[i] for i in s]),
                               np.array([o[i] for i in s]))
            flag = " *" if st["p"] < 0.05 and st["rel"] < 0 else ""
            print(f"  {c:<6}{lab:<22}{st['ma']:>8.3f}{st['mb']:>9.3f}"
                  f"{st['rel']:>+9.1%}{st['wins']:>5}/{len(s)}{st['p']:>9.4f}{flag}")


def job(config, seed, split, models, device="cpu"):
    from sklearn.metrics import mean_absolute_error
    nq = C.qubits_for(config)
    rows = []
    base = C.Arch(n_qubits=nq, n_rounds=3, epochs=100, entangler="zz",
                  alpha=0.1, alpha_mode="bytype", readout_scaler=True,
                  canonical_order=True, types_from_train=True)
    ds0 = C.Dataset(config, base, split, seed)
    tr_in, va = inner_split(ds0, seed=seed)
    t0 = time.time()

    if "circuit" in models:
        best, best_hp = np.inf, None
        for hp in circuit_grid():
            try:
                v, _ = eval_circuit(config, seed, split, hp, tr_in, va, nq, device)
            except Exception:
                continue
            if v < best:
                best, best_hp = v, hp
        arch = C.Arch(n_qubits=nq, entangler="zz", alpha=0.1,
                      alpha_mode="bytype", readout_scaler=True,
                      canonical_order=True, types_from_train=True, **best_hp)
        m_t, n_par = run_circuit(config, seed, split, arch, device)
        m_d, _ = run_circuit(config, seed, split, base, device)
        rows.append(dict(config=config, seed=seed, model="circuit",
                         selected=str(best_hp), inner_mae=best,
                         mae_tuned=m_t, mae_default=m_d,
                         n_params=n_par, time_s=round(time.time() - t0, 1)))
        print(f"    {config} s{seed} circuit  {best_hp}  "
              f"tuned {m_t:.3f} vs default {m_d:.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    if "c3" in models:
        budget = 116
        best, best_hp = np.inf, None
        dsv = C.Dataset(config, base, split, seed)
        dsv.train_idx, dsv.test_idx = tr_in, va
        for hp in c3_grid():
            try:
                r = E2.c3_message_passing(dsv, config, seed, nq, budget=budget,
                                          node_feat="eig", **hp)
            except Exception:
                continue
            if r["mae"] < best:
                best, best_hp = r["mae"], hp
        r = E2.c3_message_passing(ds0, config, seed, nq, budget=budget,
                                  node_feat="eig", **best_hp)
        d = E2.c3_message_passing(ds0, config, seed, nq, budget=budget,
                                  node_feat="eig", rounds=3, epochs=100, lr=0.05)
        rows.append(dict(config=config, seed=seed, model="c3",
                         selected=str(best_hp), inner_mae=best,
                         mae_tuned=r["mae"], mae_default=d["mae"],
                         n_params=r["n_params"], time_s=round(time.time() - t0, 1)))
        print(f"    {config} s{seed} c3       {best_hp}  "
              f"tuned {r['mae']:.3f} vs default {d['mae']:.3f}", flush=True)

    if "schnet" in models:
        sys.path.append(C.PAPER)
        from . import _gnn as G
        y = np.array([m["eAT"] for m in ds0.mols])
        best, best_hp = np.inf, None
        for hp in [dict(hidden=h, n_inter=l, lr=lr, epochs=ep)
                   for h in (32, 64, 128) for l in (2, 3, 4)
                   for lr in (1e-3, 5e-4) for ep in (300,)]:
            try:
                pr, _ = G.train_gnn(ds0.mols, tr_in, va, model_name="schnet",
                                    batch_size=32, n_basis=32, cutoff=5.0,
                                    residual=True, verbose=False, device=device, **hp)
            except Exception:
                continue
            v = float(mean_absolute_error(y[va], pr))
            if v < best:
                best, best_hp = v, hp
        # Final fits select their checkpoint on a 10 % validation split carved
        # from the training molecules (as in schnet.py), never on the test set.
        trn = np.asarray(ds0.train_idx)
        sub = [ds0.mols[i] for i in trn]
        f_in, v_in = C.make_split(sub, split, seed, test_size=0.10)
        tr_fit, va_fin = trn[np.asarray(f_in)], trn[np.asarray(v_in)]
        pr, _ = G.train_gnn(ds0.mols, tr_fit, ds0.test_idx,
                            model_name="schnet", batch_size=32, n_basis=32,
                            cutoff=5.0, residual=True, verbose=False, device=device,
                            val_idx=va_fin, **best_hp)
        pd_, _ = G.train_gnn(ds0.mols, tr_fit, ds0.test_idx,
                             model_name="schnet", batch_size=32, n_basis=32,
                             cutoff=5.0, residual=True, verbose=False, device=device,
                             val_idx=va_fin, hidden=64, n_inter=3, lr=1e-3, epochs=300)
        te = ds0.test_idx
        rows.append(dict(config=config, seed=seed, model="schnet",
                         selected=str(best_hp), inner_mae=best,
                         mae_tuned=float(mean_absolute_error(y[te], pr)),
                         mae_default=float(mean_absolute_error(y[te], pd_)),
                         n_params=0, time_s=round(time.time() - t0, 1)))
        print(f"    {config} s{seed} schnet   {best_hp}  "
              f"tuned {rows[-1]['mae_tuned']:.3f} vs "
              f"default {rows[-1]['mae_default']:.3f}", flush=True)
    return rows


if __name__ == "__main__":
    main()
