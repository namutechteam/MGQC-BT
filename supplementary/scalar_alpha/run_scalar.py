import csv
import os
from pathlib import Path
import sys

from mgqc.experiments import baselines

root = Path(__file__).resolve().parents[2]
config, seed = sys.argv[1], int(sys.argv[2])
baselines.QUANTUM.append(
    ("zz_scalar_r3", dict(entangler="zz", alpha=0.1, alpha_mode="scalar"))
)
tagged = baselines.accuracy_job(
    config, seed, 100, "molecule", 3, "zz_scalar_r3",
    canonical=True, types_from_train=True,
)
[row] = [row for kind, row in tagged if kind == "row"]
assert row["alpha_mode"] == "scalar"
dest = root / "scalar_results" / f"{config}_{seed}.csv"
dest.parent.mkdir(parents=True, exist_ok=True)
temporary = dest.with_suffix(".tmp")
with temporary.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)
os.replace(temporary, dest)
