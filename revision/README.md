# Revision experiments (Scientific Reports, December 2026)

This folder holds the code added in response to the first-round reviews.
Everything outside `revision/` is the original submission release, unchanged
except for the author list in the top-level README and the removal of
`supp_data/`. The new per-seed outputs were added to the top-level `results/`.

- `scalar_alpha/` is the learned global coupling control (Supplementary
  Table 23). It runs against the top-level `mgqc` package; see its README.
- `run/` is the source recovered from the Slurm working directory used for
  the other revision experiments. It keeps that run's module layout
  (`mgqc/experiments/revision.py`, `schnet.py`, `tuning.py`, ...), which
  differs from the consolidated top-level package. Use one or the other, not
  both on one `PYTHONPATH`. `run/data` and `run/results` link to the
  top-level `data/` and `results/`.

## What reproduces what

Run these from `revision/run`. They overwrite the bundled outputs in
`results/`, so run them in a copy of the repository.

| Reported result | Command | Output in `results/` |
| --- | --- | --- |
| Supp. Table 18, KRR cross-validation | `python -m mgqc.experiments.revision krr-tuned --grid paper` and `--grid wide --tag _wide` | `REV_krr_tuned*.csv` |
| Supp. Table 19, bond-type counts | `python -m mgqc.experiments.revision bondtype-counts` | `REV_bondtype_counts.csv` |
| Supp. Table 20, stratified randomization | `python -m mgqc.experiments.revision stratified` | `REV_stratified.csv` |
| Supp. Table 21, zero-coupling learning curves | `python -m mgqc.experiments.revision curves --configs B5,B2,A1 --seeds 5` | `REV_curves.csv` |
| Supp. Table 22, alternative groupings | `python -m mgqc.experiments.revision isomer-groupings` and `--arms chem --tag _chem` | `REV_isomer_groupings*.csv` |
| Table 2, Figs 4-5, Supp. Table 3: top-1 and within-isomer metrics | `PYTHONPATH=. python manuscript/isomer_collapsed.py --source full --write` | `H4_full_collapsed.csv`, `REV_isomer_collapsed_metrics.csv` (and `manuscript/revision/isomer_v4.json`) |
| Supp. Note 1, the published bond-type circuit | `PYTHONPATH=. python manuscript/make_reachability_pegg.py > results/reachability_pegg.json` | `reachability_pegg.json` |
| Supp. Table 4, composition-model R² | `PYTHONPATH=. python manuscript/check_comp_r2.py` | `manuscript/revision/comp_r2.json` |
| Supp. Table 5, SchNet with validation-selected checkpoints | `python -m mgqc.experiments.schnet --seeds 5 --epochs 300 --device cuda` | `H3_gnn_baseline_val_*.csv` (`_val_b` holds A2) |
| Supp. Table 11, SchNet tuning | `python -m mgqc.experiments.tuning --models schnet --configs A1,B3,B5 --seeds 5 --device cuda` | `N3_baseline_tuning_val_*.csv` |

`PYTHONPATH=. python manuscript/revision_tables.py` rebuilds
`manuscript/revision/supp_tables_rev.json` from `results/`; rerunning it on the
bundled files reproduces the stored JSON up to the last floating-point digit.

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
  checkpoint are kept; the test split is not used to choose. Source comments
  that call the test set "seen once" are inaccurate in this sense. The
  top-level `mgqc/experiments/_gnn.py` path and `results/H3_gnn_baseline.csv`
  belong to the original submission, which selected checkpoints on test MAE;
  they are kept for the record and are superseded by the files above.
- **KRR cross-validation (Supp. Table 18)** fits feature scaling and the
  composition-residual preprocessing on the outer training split, then runs
  ordinary five-fold cross-validation inside it, without molecule-group labels.

## Environment

`run/requirements.txt` lists the historical constraints of this run.
`run/requirements-recovered-env.txt` lists the versions found on the server
during recovery (Python 3.11). The SchNet and tuning commands expect a GPU.
