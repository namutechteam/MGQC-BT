#!/usr/bin/env python3
"""
=============================================================================
R7 -- scan the global coupling angle out of the perturbative regime
=============================================================================
R5-B measured that >99% of the applied angles sit where sin(x) = x to within
1%.  The coupling acts as a weak perturbation, which is consistent with two
loose ends: a parameter-matched classical model keeps up (S7), and neither
extra rounds nor a wider angle range helped (F2).

The question this scan asks -- fixed before the run, see the protocol:

    if the coupling is pushed where it is no longer a perturbation, does the
    circuit separate from a classical model that is linear in the same edge
    features?

WHAT MOVES: one global multiplier, `arch.theta_scale`.
WHAT DOES NOT: encoding, rounds, variational layer, readout, optimiser, lr,
epochs, split, seeds, bond-type definition, alpha init.

THE ARM THAT MATTERS.  With `alpha_norm="free"` the optimiser can simply shrink
alpha and cancel the scale, and the experiment measures nothing -- this is the
usual way it dies.  `alpha_norm="rms"` pins |alpha| at unit RMS just before the
circuit, so theta_scale alone sets the magnitude while the DIRECTION across
bond types -- the chemistry we claim -- stays trained.  Both arms are run:
"free" is the control, and if its angles do not grow with s, that is itself a
result ("the optimiser actively selects the linear regime").

NOTE ON SCALE COMPARABILITY.  Under "rms" the coupling vector has unit RMS,
whereas the trained free-arm alpha has RMS ~0.1-0.6.  So s = 1 in the rms arm
is NOT the published circuit; it is already several times larger.  The mapping
from s to the angles actually applied is measured and written out per row
(theta_gate_median and the saturation fractions), so no comparison has to
assume it.
=============================================================================
"""
import argparse, os, sys, time
import numpy as np

from .. import core as C
from ._nonlinearity import probe

LINEAR_1PCT = 2 * np.sqrt(0.06)      # |theta| below this is linear to <1%


def theta_stats(ds, arch, alpha_eff):
    """The angles actually applied, per gate, at this theta_scale."""
    g = []
    for rec in ds.bonds:
        for (_i, _j, J, t, _ts) in rec:
            g.append(J * float(alpha_eff[t % len(alpha_eff)]))
    if not g:
        return {}
    g = np.abs(np.asarray(g)) * arch.theta_scale / max(arch.n_rounds, 1)
    return dict(theta_gate_median=float(np.median(g)),
                theta_gate_q95=float(np.percentile(g, 95)),
                theta_gate_max=float(g.max()),
                frac_gate_gt_pi=float((g > np.pi).mean()),
                frac_gate_gt_2pi=float((g > 2 * np.pi).mean()),
                frac_gate_linear_1pct=float((g < LINEAR_1PCT).mean()))


def job(config, seed, scale, norm, epochs, rounds, split, canonical, tft):
    nq = C.qubits_for(config)
    arch = C.Arch(n_qubits=nq, n_rounds=rounds, epochs=epochs,
                  entangler="zz", alpha=0.1, alpha_mode="bytype",
                  readout_scaler=True, canonical_order=canonical,
                  types_from_train=tft,
                  theta_scale=float(scale), alpha_norm=norm)
    t0 = time.time()
    row, tr, _ = C.run_arm(config, arch, seed=seed, split_level=split,
                           readouts=("ridge", "krr"),
                           extra=dict(arm=f"zz_bytype_r{rounds}", kind="quantum"))
    ds = tr.ds
    a_raw = np.asarray(tr.alpha, float)
    a_eff = tr.comp.alpha_vec(tr.alpha)
    a0 = np.asarray(tr.alpha0, float)
    cos = float(a_raw @ a0 / (np.linalg.norm(a_raw) * np.linalg.norm(a0) + 1e-12))
    row.update(theta_stats(ds, arch, a_eff))
    row.update(probe(tr, ds.test_idx))
    row.update(alpha_rms_init=float(np.sqrt(np.mean(a0 ** 2))),
               alpha_rms_final=float(np.sqrt(np.mean(a_raw ** 2))),
               alpha_cos_init=cos, scan_time_s=round(time.time() - t0, 1))
    print(f"    {config} s{seed} scale={scale:<6g} {norm:<4s} "
          f"MAE {row['mae']:.3f}  th_med {row.get('theta_gate_median', float('nan')):.3f} "
          f"exp {row.get('response_exponent', float('nan')):.2f} "
          f"(asy {row.get('exponent_asymptotic', float('nan')):.2f})  "
          f"D {row.get('perturbative_strength', float('nan')):.3f}  "
          f"drop {row.get('loss_drop', float('nan')):.3f}  "
          f"({row['time_s']:.0f}s)", flush=True)
    return [row]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="B5")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--scales", default="1,2,4,8,16,32")
    p.add_argument("--alpha-norm", default="free,rms")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--split", default="molecule")
    p.add_argument("--no-canonical", action="store_true")
    p.add_argument("--no-tft", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)

    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    scales = [float(x) for x in a.scales.split(",")]
    norms = a.alpha_norm.split(",")
    args = [(c, s, sc, nm, a.epochs, a.rounds, a.split,
             not a.no_canonical, not a.no_tft)
            for c in a.configs.split(",") for s in seeds
            for sc in scales for nm in norms]
    print("=" * 78)
    print(f"  R7 -- theta scale scan   configs {a.configs}  seeds {len(seeds)}")
    print(f"  scales {scales}   alpha_norm {norms}   {len(args)} runs")
    print("=" * 78)
    rows = C.parallel_jobs(job, args, a.jobs, desc="R7")
    out = os.path.join(a.out, f"R7_theta_scan{a.tag}.csv")
    C.write_csv(out, rows)
    print("\nwrote", out, len(rows), "rows")


if __name__ == "__main__":
    main()
