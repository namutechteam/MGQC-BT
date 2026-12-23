# Matched A1 finite-shot simulation

Train both circuits with A1 seed 42, the same molecule split (530 training
structures and 160 test structures), 100 epochs and the same circuit
hyperparameters. The readout-standardization flag is the experimental change.
Each variant is trained with its own readout setting.

The script samples the exact joint computational-basis distribution of each
test circuit. All qubit Z expectations for a shot replicate are computed from
the same joint counts, preserving correlations between qubits. Both variants
use noiseless, 1,024-shot and 4,096-shot conditions, with 100 sampling
replicates at each finite shot count. The procedure adds sampling noise only.
It applies no readout shrinkage or intercept correction and does not access
a quantum processor. The replicate interval describes Monte Carlo variation
conditional on this particular split and fitted circuit pair.

Run from the repository root, changing the output directory as needed:

```bash
PYTHONPATH=. python supplementary/finite_shots/run.py --readout standardized --out new/shot_standardized.csv
PYTHONPATH=. python supplementary/finite_shots/run.py --readout unstandardized --out new/shot_unstandardized.csv
```
