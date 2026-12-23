# Additional controls and supplementary tables

The top-level package groups the runnable experiments into `baselines`,
`generalization`, `grouping` and `quantum_structure`. Shared simulator and
neural-network helpers remain private modules. The split-module layout used
for the original Slurm jobs is archived at tag `v2-revision`.

The learned global coupling control (Fig. 3a, Supp. Table 23) is in [scalar_alpha](scalar_alpha/README.md).

## What reproduces what

Run these from the repository root. They overwrite the bundled outputs in
`results/`, so run them in a copy of the repository. The `manuscript/` scripts
write their JSON to `manuscript/output/`.

| Reported result | Command | Output in `results/` |
| --- | --- | --- |
| Supp. Table 18, grouped KRR CV | See the two `--grouped-cv` commands below | `REV_krr_tuned*_grouped*.csv`, `krr_grouped_summary.csv` |
| Supp. Table 19, bond-type counts | `python -m mgqc run supplementary bondtype-counts` | `REV_bondtype_counts.csv` |
| Supp. Table 20, stratified randomization | `python -m mgqc run supplementary stratified` | `REV_stratified.csv` |
| Supp. Table 21, zero-coupling learning curves | `python -m mgqc run supplementary curves --configs B5,B2,A1 --seeds 5` | `REV_curves.csv` |
| Supp. Table 22, alternative groupings | `python -m mgqc run supplementary isomer-groupings` and `--arms chem --tag _chem` | `REV_isomer_groupings*.csv` |
| Table 2, Figs 4-5, Supp. Table 3: top-1 and within-isomer metrics | `PYTHONPATH=. python manuscript/isomer_collapsed.py --source full --write` | `H4_full_collapsed.csv`, `REV_isomer_collapsed_metrics.csv` (and `manuscript/output/isomer_v4.json`) |
| Supp. Note 1, the published bond-type circuit | `PYTHONPATH=. python manuscript/make_reachability_pegg.py > results/reachability_pegg.json` | `reachability_pegg.json` |
| Supp. Table 4, composition-model R² | `PYTHONPATH=. python manuscript/check_comp_r2.py` | `manuscript/output/comp_r2.json` |
| Supp. Table 5, SchNet with validation-selected checkpoints | `python -m mgqc run schnet --seeds 5 --epochs 300 --device cuda` | `H3_gnn_baseline_val_*.csv` (`_val_b` holds A2) |
| Supp. Table 11, SchNet tuning | `python -m mgqc run tuning --models schnet --configs A1,B3,B5 --seeds 5 --device cuda` | `N3_baseline_tuning_val_*.csv` |
| Fig. 3a, Supp. Table 23, learned global coupling | See [scalar_alpha/README.md](scalar_alpha/README.md) | `scalar_alpha/summary.csv` and `paired_per_seed.csv` (in this folder) |
| Supp. Table 24, matched finite shots | See [finite_shots/README.md](finite_shots/README.md) | `shot_standardized.csv`, `shot_unstandardized.csv`, `shot_summary.csv` |
| Supp. Table 25, tuned-KRR isomer sensitivity | `python tuned_isomer_analysis.py` | `tuned_isomer_*.csv`, `tuned_isomer_summary.json` |

`PYTHONPATH=. python manuscript/supplementary_tables.py` rebuilds
`manuscript/output/supp_tables_rev.json` from `results/`.
Its Table 18 block uses the earlier ordinary cross-validation and its Table 22
block keeps every conformer. The reported values come from
`summarize_followup.py` (Table 18) and `manuscript/isomer_collapsed.py`
(Table 22).

## Notes on method

- **Most stable isomer.** QM7-X atomization energies are positive, so the most
  stable member of a formula group has the largest value; top-1 compares the
  argmax of predictions with the argmax of references. Each molecule enters a
  group through one conformer, the one with the largest reference
  atomization energy. Rates are averaged within a formula, then over formulas.
- **Within-group error** centres predictions and references on their own
  test-group means separately.
- **SchNet.** `H3_gnn_baseline_val_*` rank checkpoints by MAE on a validation
  split of 10 % of the training molecules. The test split is evaluated at
  checkpoint intervals, and the test predictions of the best-validation
  checkpoint are kept; the test split is not used to choose. The
  untagged `results/H3_gnn_baseline.csv` is the original submission result,
  which selected checkpoints on test MAE. The consolidated SchNet command
  uses validation-selected checkpoints and writes a `_val` result by default.
- **KRR cross-validation (Supp. Table 18)** uses five folds grouped by molecule
  ID, with all preprocessing fitted inside each fold (see below). Without
  `--grouped-cv` the command runs the earlier ordinary five-fold version, whose
  preprocessing is fitted once on the outer training split.

## Environment

`requirements-historical.txt` lists the constraints of the original run.
`requirements-recovered-env.txt` lists the versions found on the server
during recovery (Python 3.11). The SchNet and tuning commands expect a GPU.

## Grouped KRR tuning and finite shots

Supp. Table 18 is produced with `--grouped-cv`, which splits the outer
training set with five-fold GroupKFold by molecule ID. It fits the spectrum
scaler, composition regression and residual centering/scaling separately
inside each fold. It selects parameters by the mean of the fold MAEs in eV,
then refits on the outer training set and scores the original outer test split.

```bash
python -m mgqc run supplementary krr-tuned --grouped-cv --grid paper --tag _grouped --out new
python -m mgqc run supplementary krr-tuned --grouped-cv --grid wide --tag _grouped_wide --out new
```

See [finite-shot simulation](finite_shots/README.md) for the matched
160-structure readout comparison.

The bundled outputs are `results/REV_krr_tuned*_grouped*.csv` and
`results/shot_*.csv`. Rebuild the Table 18 and Table 24 summaries directly
from those files:

```bash
python summarize_followup.py --input-dir results --output-dir new
```

If using newly rerun grouped KRR and shot outputs, run
`python summarize_followup.py --input-dir new --output-dir new`.
The ordinary-CV files `REV_krr_tuned.csv` and `REV_krr_tuned_wide.csv` are
historical. Their fixed-KRR rows are used as references for verification.
Table 25 uses the grouped-CV predictions joined to the conformer-collapsed
`H4_full_collapsed.csv`, with matching configuration, seed and structure
index. `H4_stratified.csv` contains the historical uncollapsed predictions.
