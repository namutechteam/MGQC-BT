import csv
from pathlib import Path

import numpy as np

from mgqc.core import paired_test

root = Path(__file__).resolve().parents[2]
out = root / "scalar_results"


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


seed_rows = []
summary = []
for config in ("A1", "A2", "B1", "B2", "B3", "B4", "B5"):
    suffix = {"A2": "A2tft", "B5": "b5s40"}.get(config, "tft")
    reference = read_rows(root / "results" / f"E1_sevenconfig_{suffix}.csv")
    arms = {
        (int(r["seed"]), r["arm"]): r for r in reference if r["config"] == config
    }
    seeds = sorted(seed for seed, arm in arms if arm == "zz_fixed_r3")
    rows = []
    for seed in seeds:
        [row] = read_rows(out / f"{config}_{seed}.csv")
        fixed, by_type = (arms[seed, arm] for arm in ("zz_fixed_r3", "zz_bytype_r3"))
        for key in ("config", "seed", "n_qubits", "n_train", "n_test", "split",
                    "entangler", "n_rounds", "canonical", "scaler", "epochs",
                    "types_from_train"):
            assert row[key] == fixed[key] == by_type[key], (config, seed, key)
        assert int(row["n_params"]) == int(fixed["n_params"]) + 1
        rows.append(dict(config=config, seed=seed, alpha=float(row["alpha_mean"]),
                         scalar_mae=float(row["mae"]), fixed_mae=float(fixed["mae"]),
                         by_type_mae=float(by_type["mae"])))
    stats = dict(config=config, n_seeds=len(rows))
    for arm in ("fixed", "scalar", "by_type"):
        stats[f"{arm}_mean_mae"] = np.mean([r[f"{arm}_mae"] for r in rows])
    stats["mean_learned_alpha"] = np.mean([r["alpha"] for r in rows])
    for a, b in (("scalar", "fixed"), ("by_type", "scalar")):
        first = np.array([r[f"{a}_mae"] for r in rows])
        second = np.array([r[f"{b}_mae"] for r in rows])
        stats[f"{a}_minus_{b}_mae"] = np.mean(first - second)
        stats[f"{a}_vs_{b}_wilcoxon_p"] = paired_test(first, second)["p"]
    seed_rows.extend(rows)
    summary.append(stats)
write_rows(out / "paired_per_seed.csv", seed_rows)
write_rows(out / "summary.csv", summary)
