"""Compare two independently trained readouts on a matched A1 test set."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pennylane as qml

from mgqc import core as C


def run(standardize, replicates, seed, shot_seed):
    arch = C.Arch(n_qubits=11, entangler="zz", alpha=0.1, alpha_mode="bytype",
                  n_rounds=3, epochs=100, lr=0.05, readout_scaler=standardize,
                  canonical_order=True, types_from_train=True)
    ds = C.Dataset("A1", arch, "molecule", seed)
    trainer = C.Trainer(ds, arch, seed=seed).fit()
    indices = ds.test_idx
    if len(indices) != 160:
        raise ValueError(f"Expected 160 test structures, found {len(indices)}")
    noiseless = trainer.predict_eV(indices)
    wires = list(range(arch.n_qubits))
    alpha = trainer.comp.alpha_vec(trainer.alpha)
    tapes = [trainer.comp.tape(i, trainer.var, alpha, [qml.probs(wires=wires)])
             for i in indices]
    probabilities = trainer.dev.execute(tapes)
    basis = np.arange(2**len(wires), dtype=np.int64)
    z_values = 1 - 2 * ((basis[:, None] >> np.arange(len(wires)-1, -1, -1)) & 1)
    exact_z = np.asarray(probabilities) @ z_values
    np.testing.assert_allclose(exact_z, trainer.features(indices), atol=1e-10)
    truth = ds.y_raw[indices]
    readout = "standardized" if standardize else "unstandardized"
    rows = []
    for shots in (0, 1024, 4096):
        rng = np.random.default_rng(np.random.SeedSequence([shot_seed, shots]))
        n = replicates if shots else 1
        per_molecule = []
        for i, p in enumerate(probabilities):
            if shots:
                draws = rng.multinomial(shots, p / np.sum(p), size=n)
                z = draws @ z_values / shots
                preds = ds.y_comp[indices[i]] + (
                    trainer.readout.predict(z) * ds.res_std + ds.res_mean
                )
            else:
                preds = [noiseless[i]]
            per_molecule.append(preds)
        for repeat, preds in enumerate(np.asarray(per_molecule).T):
            for i, pred in enumerate(preds):
                rows.append(dict(readout=readout, shots=shots, replicate=repeat,
                                 mol_index=int(indices[i]), reference_eV=float(truth[i]),
                                 prediction_eV=float(pred)))
        print(readout, shots, "mean MAE", np.abs(np.asarray(per_molecule).T-truth).mean(), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--readout", choices=["standardized", "unstandardized"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shot-seed", type=int, default=20261223)
    args = parser.parse_args()
    rows = run(args.readout == "standardized", args.replicates, args.seed, args.shot_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
