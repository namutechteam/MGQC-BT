"""Reproduce Supplementary Table 25 from stored predictions (no model fitting).
Run from archive root: python tuned_isomer_analysis.py
Requires numpy and scipy; original conformer selection is preserved exactly.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

R = Path(__file__).resolve().parent / "results"
ARMS = ("circuit", "krr_res", "grouped", "wide")
CFG = ("A1", "A2", "B1", "B2", "B3", "B4", "B5")


def read(name):
    with (R / name).open(newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["config"], row["seed"], int(row["mol_index"])


def index(rows, arm):
    selected = [r for r in rows if r["arm"] == arm]
    out = {key(r): r for r in selected}
    assert len(out) == len(selected)
    return out


def write(name, rows):
    with (R / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


base = read("H4_full_collapsed.csv")
circuit = index(base, "circuit")
preds = {"circuit": circuit, "krr_res": index(base, "krr_res")}
for arm, fn in (("grouped", "REV_krr_tuned_pred_grouped.csv"),
                ("wide", "REV_krr_tuned_pred_grouped_wide.csv")):
    rows = read(fn)
    preds[arm] = index(rows, "krr_res_cv")
groups = defaultdict(list)
for k, row in circuit.items():
    for a in ARMS:
        r = preds[a][k]
        assert row["formula"] == r["formula"] and float(row["y_true"]) == float(r["y_true"])
    groups[(k[0], k[1], row["formula"])].append(k)
assert len(groups) == 2157 and len(circuit) == 16752
assert set(circuit) == set(preds["krr_res"])
per_seed = defaultdict(lambda: dict(errors=[], rhos=[], weights=[]))
hits = {a: defaultdict(list) for a in ARMS}
ranks = defaultdict(list)
chance = defaultdict(list)
group_rows = []
for (cfg, seed, formula), keys in groups.items():
    n = len(keys)
    assert n >= 2
    y = np.array([float(circuit[k]["y_true"]) for k in keys])
    best = int(np.argmax(y))
    chance[formula].append(1 / n)
    for arm in ARMS:
        p = np.array([float(preds[arm][k]["pred"]) for k in keys])
        err = np.abs((y - y.mean()) - (p - p.mean()))
        agg = per_seed[cfg, seed, arm]
        agg["errors"].extend(err)
        rho = stats.spearmanr(y, p).statistic if n >= 3 else np.nan
        if np.isfinite(rho):
            agg["rhos"].append(rho)
            agg["weights"].append(n)
        top = p == p.max()
        hit = float(top[best]) / top.sum()
        rank = (stats.rankdata(-p, method="average")[best] - 1) / (n - 1)
        hits[arm][formula].append(hit)
        ranks[arm].append(float(rank))
        group_rows.append(dict(config=cfg, seed=seed, formula=formula, arm=arm,
                               n=n, top1=hit, normalized_rank=rank,
                               centered_mae=float(err.mean()), rho=rho))
seed_rows = []
for (cfg, seed, arm), v in sorted(per_seed.items()):
    seed_rows.append(dict(config=cfg, seed=seed, arm=arm,
                          mae=float(np.mean(v["errors"])),
                          rho=float(np.average(v["rhos"], weights=v["weights"])) if v["rhos"] else np.nan))
summary = {"config": {}, "top1": {}, "differences": {}, "formulas": len(chance),
           "groups": len(groups), "members": len(circuit),
           "chance": float(100 * np.mean([np.mean(v) for v in chance.values()]))}
for cfg in CFG:
    out = {}
    for arm in ARMS:
        rows = [r for r in seed_rows if r["config"] == cfg and r["arm"] == arm]
        out[arm] = {"n": len(rows), "mae": float(np.mean([r["mae"] for r in rows])),
                    "rho": float(np.mean([r["rho"] for r in rows]))}
        if arm != "circuit":
            c = {r["seed"]: r["mae"] for r in seed_rows if r["config"] == cfg and r["arm"] == "circuit"}
            x = np.array([c[r["seed"]] for r in rows])
            b = np.array([r["mae"] for r in rows])
            out[arm]["delta_pct"] = float(100 * np.mean((x - b) / b))
            out[arm]["p"] = float(stats.wilcoxon(x, b).pvalue)
    summary["config"][cfg] = out
formulas = sorted(chance)
assert len(formulas) == 86
formula_rows = []
for f in formulas:
    formula_rows.append(dict(formula=f, groups=len(chance[f]), chance=np.mean(chance[f]),
                             **{a: float(np.mean(hits[a][f])) for a in ARMS}))
for arm in ARMS:
    summary["top1"][arm] = float(100 * np.mean([r[arm] for r in formula_rows]))
    if arm != "circuit":
        # Same formula bootstrap as manuscript/isomer_collapsed.py, one contrast at a time.
        d = np.array([r["circuit"] - r[arm] for r in formula_rows]) * 100
        rng = np.random.default_rng(0)
        boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        summary["differences"][arm] = dict(mean=float(d.mean()), lo=float(np.percentile(boot, 2.5)),
                                            hi=float(np.percentile(boot, 97.5)),
                                            p=float(stats.wilcoxon(d).pvalue),
                                            normalized_rank=float(np.mean(ranks[arm])))
summary["normalized_rank_circuit"] = float(np.mean(ranks["circuit"]))
write("tuned_isomer_group_metrics.csv", group_rows)
write("tuned_isomer_seed_metrics.csv", seed_rows)
write("tuned_isomer_formula_metrics.csv", formula_rows)
(R / "tuned_isomer_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
