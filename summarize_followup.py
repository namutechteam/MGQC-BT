import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

root = Path(__file__).resolve().parent
configs = ("A1", "A2", "B1", "B2", "B3", "B4", "B5")


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(output_dir, name, rows):
    with (output_dir / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def p_value(a, b):
    return float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0


def summarize_krr(input_dir, output_dir):
    table = []
    for tag, grid, old_tag in [("_grouped", "5x4", ""), ("_grouped_wide", "7x6", "_wide")]:
        fresh = records(input_dir / f"REV_krr_tuned{tag}.csv")
        historical = records(root / "results" / f"REV_krr_tuned{old_tag}.csv")
        for config in configs:
            suffix = {"A2": "A2tft", "B5": "b5s40"}.get(config, "tft")
            reference = records(root / "results" / f"E1_sevenconfig_{suffix}.csv")
            def keyed(rows, arm):
                return {int(r["seed"]): float(r["mae"]) for r in rows
                        if r["config"] == config and r["arm"] == arm}
            groups = [keyed(fresh, "krr_res"), keyed(fresh, "krr_res_cv"),
                      keyed(historical, "krr_res"), keyed(historical, "krr_res_cv"),
                      keyed(reference, "zz_bytype_r3")]
            seeds = sorted(groups[0])
            assert len(seeds) == {"A2": 10, "B5": 40}.get(config, 20)
            assert all(set(g) == set(seeds) for g in groups)
            fixed, cv, old_fixed, old_cv, circuit = [
                np.array([g[s] for s in seeds]) for g in groups
            ]
            np.testing.assert_allclose(fixed, old_fixed, atol=1e-10, rtol=1e-8)
            table.append(dict(grid=grid, config=config, seeds=len(seeds), fixed_mae=fixed.mean(),
                              old_cv_mae=old_cv.mean(), grouped_cv_mae=cv.mean(),
                              circuit_mae=circuit.mean(),
                              grouped_vs_fixed_pct=100*np.mean((cv-fixed)/fixed),
                              grouped_vs_fixed_p=p_value(cv,fixed),
                              circuit_vs_grouped_pct=100*np.mean((circuit-cv)/cv),
                              circuit_vs_grouped_p=p_value(circuit,cv)))
    write(output_dir, "krr_grouped_summary.csv", table)


def summarize_shots(input_dir, output_dir):
    labels = ("standardized", "unstandardized")
    samples = {}
    for label in labels:
        groups = {}
        for row in records(input_dir / f"shot_{label}.csv"):
            key = int(row["shots"]), int(row["replicate"])
            groups.setdefault(key, {})[int(row["mol_index"])] = (
                float(row["reference_eV"]), float(row["prediction_eV"])
            )
        samples[label] = groups
    assert samples[labels[0]].keys() == samples[labels[1]].keys()
    baseline_refs = None
    by_repeat = []
    for shots, replicate in sorted(samples[labels[0]]):
        first, second = (samples[label][shots,replicate] for label in labels)
        ids = sorted(first)
        assert len(ids) == 160 and first.keys() == second.keys()
        refs, a, b = zip(*[(first[i][0], first[i][1], second[i][1]) for i in ids])
        assert refs == tuple(second[i][0] for i in ids)
        if baseline_refs is None:
            baseline_refs = (ids, refs)
        assert (ids, refs) == baseline_refs
        mae_a = np.mean(np.abs(np.subtract(a,refs)))
        mae_b = np.mean(np.abs(np.subtract(b,refs)))
        by_repeat.append(dict(shots=shots, replicate=replicate,
                              standardized_mae=mae_a, unstandardized_mae=mae_b,
                              unstandardized_minus_standardized=mae_b-mae_a))
    write(output_dir, "shot_paired_replicates.csv", by_repeat)
    table = []
    for shots in (0,1024,4096):
        rows = [r for r in by_repeat if r["shots"] == shots]
        a,b,delta = [np.array([r[name] for r in rows]) for name in
                     ("standardized_mae","unstandardized_mae","unstandardized_minus_standardized")]
        lo,hi = np.quantile(delta,[.025,.975])
        table.append(dict(shots=shots, replicates=len(rows), molecules=160,
                          standardized_mean_mae=a.mean(), unstandardized_mean_mae=b.mean(),
                          difference_mean_mae=delta.mean(), difference_mc_p025=lo,
                          difference_mc_p975=hi))
    write(output_dir, "shot_summary.csv",table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild grouped KRR and finite-shot summaries.")
    parser.add_argument("--input-dir", type=Path, default=root / "new",
                        help="Folder containing KRR and shot inputs (default: new/)")
    parser.add_argument("--output-dir", type=Path, default=root / "new",
                        help="Folder for regenerated summaries (default: new/)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summarize_krr(args.input_dir, args.output_dir)
    summarize_shots(args.input_dir, args.output_dir)
