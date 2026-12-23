# Learned global coupling control

These results support Fig. 3a and Supplementary Table 23. The ZZ circuit learns one global coupling coefficient initialized at 0.1. The other settings match the fixed-global and bond-type runs, including canonical atom ordering, molecule-level splits, three rounds, 100 epochs, and the seed schedule in `tasks.tsv`.

- `paired_per_seed.csv` contains 150 matched runs, their learned global coefficients, and the three test MAEs in eV.
- `summary.csv` contains seven configuration-level comparisons and unadjusted two-sided paired Wilcoxon p values.
- `run_scalar.py` calls the existing accuracy runner with the scalar arm.
- `summarize_scalar.py` joins the new results with the fixed-global and bond-type reference CSVs in `results/`.

With the repository dependencies installed, run from the repository root:

```bash
while read -r config seed; do
    PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python supplementary/scalar_alpha/run_scalar.py "$config" "$seed"
done < supplementary/scalar_alpha/tasks.tsv
PYTHONPATH=. python supplementary/scalar_alpha/summarize_scalar.py
```

Each configuration/seed pair can run independently. The commands write new outputs to `scalar_results/` at the repository root. The experiment used PennyLane 0.45.1 and PennyLane-Lightning 0.45.0.
