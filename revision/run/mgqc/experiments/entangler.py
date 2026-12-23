#!/usr/bin/env python3
"""
=============================================================================
G1 -- opening the information path
=============================================================================
the diagonal-entangler invariance is an exact statement, not an empirical one.  IsingZZ is diagonal in the
computational basis; Layer C's CNOT chain is Clifford, so it maps every Z to a
Z-string; and a diagonal unitary commutes with every Z-string.  The coupling
scale alpha therefore has *identically* zero effect on any Z-string
expectation.  selftest.py T4 measures 1.9e-16.

The fix is to make the entangler non-diagonal.  the first choice is
the excitation-preserving XY coupling

    U_XY(phi) = exp( i phi/4 (X_i X_j + Y_i Y_j) )

because [X_iX_j + Y_iY_j, Z_i] != 0 -- local <Z_i> moves -- while the total
excitation number sum_q Z_q is conserved, keeping the state inside a physical
subspace.  Physically it is hopping along a bond.  No basis rotation and no
readout change are needed, so the CNOT-expansion trap that killed the RY(pi/2)
prescription (13-body X string) is bypassed entirely rather than worked around.

Two stages:

  --stage diag   no training at all.  Measure whether alpha moves the features
                 (delta), how much spread they have, and whether a ridge on
                 them tracks the target (ridge_r2).  the decision
                 rule: if delta > 0 but ridge_r2 falls as alpha rises, the
                 information arrives uncorrelated with the target and the fix
                 belongs in G3 (encoding), not in a larger alpha.

  --stage main   full training, 5 seeds, with the alpha = 0 control that
                 condition (2) of §6 makes non-negotiable.
=============================================================================
"""
import argparse, os, sys
import numpy as np

from .. import core as C

ENTANGLERS = ("zz", "xy", "xxz", "trotter")


# =============================================================================
# Stage 1 -- untrained diagnosis
# =============================================================================

def diagnose(config, nq, alphas, split, seed, scaler=True, sources=("eig",)):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score, mean_absolute_error

    rows = []
    cache = {}
    for src in sources:
      base = None
      for ent in ENTANGLERS:
        for al in alphas:
            arch = C.Arch(n_qubits=nq, entangler=ent, alpha=al, epochs=0,
                          train_var=False, readout_scaler=scaler,
                          encode_source=src)
            key = (config, split, seed, nq, src, arch.rz_source, 0, 0.0,
                   float(np.pi), "elem_order")
            ds = cache.get(key) or C.Dataset(config, arch, split, seed)
            cache[key] = ds
            ds.arch = arch
            tr = C.Trainer(ds, arch, seed=seed).fit(epochs=0)

            F = tr.features(np.arange(len(ds.mols)))
            if base is None:
                base = F.copy()          # zz @ smallest alpha == the published circuit
            delta = float(np.abs(F - base).mean())
            spread = float(F.std())

            sc = StandardScaler().fit(F[ds.train_idx])
            rg = Ridge(alpha=1.0).fit(sc.transform(F[ds.train_idx]),
                                      ds.y_target[ds.train_idx])
            pz = rg.predict(sc.transform(F[ds.test_idx]))
            r2 = r2_score(ds.y_target[ds.test_idx], pz)
            pred_eV = ds.y_comp[ds.test_idx] + (pz * ds.res_std + ds.res_mean)
            mae = mean_absolute_error(ds.y_raw[ds.test_idx], pred_eV)
            rmax = float(np.nanmax([abs(np.corrcoef(F[:, q], ds.resid)[0, 1])
                                    for q in range(nq)]))
            amax = ds.angle_max(np.full(max(ds.n_types, 1), al))
            rows.append(dict(config=config, n_qubits=nq, encode_source=src,
                             entangler=ent, alpha=al,
                             delta_vs_base=delta, spread=spread,
                             max_abs_corr_resid=rmax, ridge_r2_resid=float(r2),
                             mae_eV=float(mae), angle_max=amax,
                             wrap=int(amax > np.pi), seed=seed, split=split,
                             scaler=int(scaler)))
            print(f"  {src:5s} {ent:9s} a={al:<5} delta {delta:9.2e}  spread {spread:7.4f}"
                  f"  r_res {rmax:6.3f}  ridge_R2 {r2:+7.3f}  MAE {mae:6.3f}"
                  f"  ang_max {amax:5.2f}{'  WRAP' if amax > np.pi else ''}",
                  flush=True)
    return rows


# =============================================================================
# Stage 2 -- trained comparison, with the alpha = 0 control
# =============================================================================

def main_arms(nq, alphas, epochs, scaler, sources):
    arms = []
    for src in sources:
        arms.append((f"{src}_off", C.Arch(n_qubits=nq, entangler="none", alpha=0.0,
                                          epochs=epochs, readout_scaler=scaler,
                                          encode_source=src)))
        for ent in ENTANGLERS:
            for al in alphas:
                arms.append((f"{src}_{ent}_a{al}",
                             C.Arch(n_qubits=nq, entangler=ent, alpha=al,
                                    epochs=epochs, readout_scaler=scaler,
                                    encode_source=src)))
    return arms


def job(config, seed, nq, alphas, epochs, split, scaler, sources):
    cache, rows = {}, []
    for name, arch in main_arms(nq, alphas, epochs, scaler, sources):
        row, _, _ = C.run_arm(config, arch, seed=seed, split_level=split,
                              ds_cache=cache, extra=dict(arm=name))
        rows.append(row)
        print(f"    {config} s{seed} {name:14s} MAE {row['mae']:.3f}  "
              f"iso {row['isomer_mae']:.3f}  rho {row['isomer_rho']:+.3f}  "
              f"({row['time_s']:.0f}s)", flush=True)
    return rows


def report(rows, configs):
    by = {}
    for r in rows:
        by.setdefault((r["config"], r["arm"]), []).append(r["mae"])
    print("\n" + "=" * 78)
    print("  G1 -- entangler arms vs the alpha = 0 control (condition 2)")
    print("=" * 78)
    print(f"  {'config':<8}{'arm':<16}{'MAE mean+-std':>20}{'vs off':>10}"
          f"{'wins':>7}{'p':>9}")
    for c in configs:
      for src in ("eig", "diag"):
        off = by.get((c, f"{src}_off"), [])
        if not off:
            continue
        for k in sorted(by):
            if k[0] != c or not k[1].startswith(src + "_") or k[1].endswith("_off"):
                continue
            a = by[k]
            st = C.paired_test(a, off)
            flag = " *" if (st["p"] == st["p"] and st["p"] < 0.05 and st["rel"] < 0) else ""
            print(f"  {c:<8}{k[1]:<16}{np.mean(a):>12.3f} +-{np.std(a):<6.3f}"
                  f"{st['rel']:>+9.1%}{st['wins']:>5}/{st['n']}{st['p']:>9.4f}{flag}")
        print(f"  {c:<8}{src + '_off (a=0)':<16}{np.mean(off):>12.3f} "
              f"+-{np.std(off):<6.3f}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="diag", choices=["diag", "main", "both"])
    p.add_argument("--configs", default="B5")
    p.add_argument("--alphas", default="0.1,0.5,1.0")
    p.add_argument("--sources", default="eig,diag",
                   help="Layer A encoding source(s): eig (published) and/or diag")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--n-qubits", type=int, default=13)
    p.add_argument("--split", default="molecule")
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--no-scaler", action="store_true",
                   help="use the published (unstandardised) readout")
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)

    configs = a.configs.split(",")
    alphas = [float(x) for x in a.alphas.split(",")]
    scaler = not a.no_scaler

    if a.stage in ("diag", "both"):
        print("=" * 78)
        print(f"  G1 stage 1 -- untrained entangler diagnosis   {configs}   "
              f"scaler={int(scaler)}")
        print("=" * 78)
        rows = []
        for c in configs:
            print(f"\n  [{c}]")
            rows += diagnose(c, a.n_qubits, alphas, a.split, a.seed0, scaler,
                             tuple(a.sources.split(",")))
        C.write_csv(os.path.join(a.out, "G1_entangler_diag.csv"), rows)
        print("\n  Decision rule (the pre-registered rule):")
        for c in configs:
          for src in a.sources.split(","):
            for ent in ENTANGLERS:
                rs = [r for r in rows if r["config"] == c and r["entangler"] == ent
                      and r["encode_source"] == src]
                rs.sort(key=lambda r: r["alpha"])
                d = np.mean([r["delta_vs_base"] for r in rs])
                r2 = [r["ridge_r2_resid"] for r in rs]
                if d < 1e-12:
                    v = "delta = 0  -> still diagonal, unreachable"
                elif r2[-1] > r2[0]:
                    v = "ridge_R2 rises with alpha  -> PROCEED to the main run"
                else:
                    v = "ridge_R2 falls with alpha  -> information is uncorrelated; fix G3 first"
                print(f"    {c} {src:5s} {ent:9s} {v}")

    if a.stage in ("main", "both"):
        seeds = list(range(a.seed0, a.seed0 + a.seeds))
        args = [(c, s, a.n_qubits, alphas, a.epochs, a.split, scaler,
                 tuple(a.sources.split(","))) for c in configs for s in seeds]
        print("\n" + "=" * 78)
        print(f"  G1 stage 2 -- trained   {configs}   seeds {seeds}   "
              f"epochs {a.epochs}")
        print("=" * 78)
        rows = C.parallel_jobs(job, args, a.jobs, desc="G1")
        C.write_csv(os.path.join(a.out, "G1_entangler.csv"), rows,
                    C.COMMON_COLUMNS + ["arm"])
        report(rows, configs)


if __name__ == "__main__":
    main()
