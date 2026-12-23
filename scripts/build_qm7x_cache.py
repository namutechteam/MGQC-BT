"""Rebuild MGQC-BT pickle caches from decompressed QM7-X HDF5 files.

Feature extraction is adapted from qml_pennylane_benchmark_v2.py, the
historical benchmark used to build the cache format.
"""
import argparse
import os
import pickle
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.model_selection import train_test_split


CONFIGS = {
    "A1": (11, tuple(range(1000, 9000, 1000)), 690),
    "A2": (13, tuple(range(1000, 9000, 1000)), 3519),
    "B1": (13, (1000,), 732),
    "B2": (13, (3000,), 234),
    "B3": (13, (5000,), 486),
    "B4": (13, (7000,), 838),
    "B5": (13, (8000,), 204),
}

COVALENT_RADII = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 16: 1.05, 17: 1.02}
ATOM_SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 16: "S", 17: "Cl"}


def load_qm7x_isomers(hdf5_files, max_atoms, dup_path):
    """Load equilibrium structures in legacy file and HDF5 group order."""
    from collections import Counter

    duplicates = set()
    if dup_path:
        with open(dup_path) as fp:
            duplicates = {line.strip() for line in fp}
        print(f"  Loaded {len(duplicates)} duplicate IDs")

    molecules = []

    for hdf5_file in hdf5_files:
        print(f"  Loading {os.path.basename(hdf5_file)}...", end=" ", flush=True)
        count = 0
        with h5py.File(hdf5_file, "r") as f:
            for mid in f.keys():
                for cid in f[mid].keys():
                    if not cid.endswith("-opt"):
                        continue
                    if cid in duplicates:
                        continue

                    Z = np.array(f[mid][cid]["atNUM"])
                    n = len(Z)
                    if n > max_atoms:
                        continue

                    xyz = np.array(f[mid][cid]["atXYZ"])
                    dist_mat = squareform(pdist(xyz))

                    # Adjacency matrix (bond detection)
                    adj = np.zeros((n, n))
                    for i in range(n):
                        for j in range(i + 1, n):
                            r_sum = COVALENT_RADII.get(Z[i], 1.0) + COVALENT_RADII.get(Z[j], 1.0)
                            if dist_mat[i, j] < r_sum * 1.3:
                                adj[i, j] = adj[j, i] = 1.0

                    # Standard Laplacian
                    lap_std = np.diag(adj.sum(1)) - adj
                    lap_eig_std = np.sort(np.linalg.eigvalsh(lap_std))

                    # Coulomb-Laplacian (ALL pairs)
                    W_coulomb = np.zeros((n, n))
                    for i in range(n):
                        for j in range(i + 1, n):
                            W_coulomb[i, j] = W_coulomb[j, i] = Z[i] * Z[j] / (dist_mat[i, j] + 0.1)
                    lap_coulomb = np.diag(W_coulomb.sum(1)) - W_coulomb
                    lap_eig_coulomb = np.sort(np.linalg.eigvalsh(lap_coulomb))

                    # Coulomb matrix features
                    cm = np.zeros((n, n))
                    for i in range(n):
                        cm[i, i] = 0.5 * Z[i] ** 2.4
                        for j in range(i + 1, n):
                            if dist_mat[i, j] > 0:
                                cm[i, j] = cm[j, i] = Z[i] * Z[j] / dist_mat[i, j]
                    cm_eig = np.sort(np.linalg.eigvalsh(cm))[::-1]

                    # Properties
                    eAT = float(list(f[mid][cid]["eAT"])[0])
                    hlgap = float(list(f[mid][cid]["HLgap"])[0])
                    dip = float(list(f[mid][cid]["DIP"])[0])

                    # Formula string
                    elem_count = Counter(Z.tolist())
                    formula = "".join(
                        f"{ATOM_SYMBOLS.get(z, '?')}{c}" if c > 1 else ATOM_SYMBOLS.get(z, "?")
                        for z, c in sorted(elem_count.items())
                    )

                    parts = cid.split("-")
                    molecules.append({
                        "mol_id": mid, "conf_id": cid,
                        "iso_idx": parts[2], "conf_idx": parts[3],
                        "formula": formula,
                        "formula_key": tuple(sorted(Z.tolist())),
                        "Z": Z, "n_atoms": n, "xyz": xyz,
                        "dist": dist_mat, "adj": adj,
                        "lap_eig_std": lap_eig_std,
                        "lap_eig_coulomb": lap_eig_coulomb,
                        "W_coulomb": W_coulomb, "cm_eig": cm_eig,
                        "eAT": eAT, "hlgap": hlgap, "dip": dip,
                    })
                    count += 1

        print(f"{count} structures")

    # Identify isomer groups
    by_formula = defaultdict(list)
    for i, m in enumerate(molecules):
        by_formula[m["formula_key"]].append(i)

    isomer_groups = {k: v for k, v in by_formula.items() if len(v) >= 2}

    print(f"  Total: {len(molecules)} structures, "
          f"{len(isomer_groups)} isomer groups, "
          f"{sum(len(v) for v in isomer_groups.values())} molecules in groups")

    return molecules, isomer_groups


def prepare_features(molecules, n_qubits):
    """특징 벡터 준비 (패딩 포함)"""
    # 3D Coulomb features (for QNN/QKM/QBM)
    X_3d = np.zeros((len(molecules), n_qubits))
    for i, m in enumerate(molecules):
        eig = m["cm_eig"]
        X_3d[i, : min(len(eig), n_qubits)] = eig[: n_qubits]

    # Coulomb-Laplacian eigenvalues (for MGQC+QSM-CL)
    X_clap = np.zeros((len(molecules), n_qubits))
    for i, m in enumerate(molecules):
        eig = m["lap_eig_coulomb"]
        X_clap[i, : min(len(eig), n_qubits)] = eig[: n_qubits]

    return X_3d, X_clap

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5-dir", type=Path, required=True)
    parser.add_argument("--config", choices=[*CONFIGS, "all"], default="all")
    parser.add_argument("--out-dir", type=Path, required=True)
    duplicate_input = parser.add_mutually_exclusive_group(required=True)
    duplicate_input.add_argument("--duplicates", type=Path, help="QM7-X DupMols.dat file")
    duplicate_input.add_argument("--no-duplicate-list", action="store_true",
                                 help="Explicitly skip duplicate filtering")
    args = parser.parse_args()
    configurations = CONFIGS if args.config == "all" else [args.config]
    for config in configurations:
        max_atoms, parts, expected = CONFIGS[config]
        files = [args.hdf5_dir / f"{part}.hdf5" for part in parts]
        missing = [str(path) for path in files if not path.is_file()]
        if missing:
            parser.error("Missing decompressed HDF5 files: " + ", ".join(missing))
        dest = args.out_dir / f"bench_{config}" / f"cache_atoms{max_atoms}_seed42.pkl"
        if dest.exists():
            parser.error(f"Output cache already exists: {dest}")
        molecules, groups = load_qm7x_isomers(files, max_atoms, args.duplicates)
        if not molecules:
            parser.error(f"{config}: no eligible structures")
        if len(molecules) != expected:
            message = f"{config}: found {len(molecules)} structures; the released cache has {expected}."
            if args.no_duplicate_list:
                parser.error(message + " Check the raw sources.")
            print(message + " This duplicate-filtered cache uses a different population.")
        x3d, xclap = prepare_features(molecules, min(max_atoms, 12))
        y = np.array([m["eAT"] for m in molecules])
        train, test = train_test_split(np.arange(len(molecules)), test_size=0.25, random_state=42)
        cache = dict(molecules=molecules, isomer_groups=groups, X_3d=x3d, X_clap=xclap,
                     y=y, train_idx=train, test_idx=test)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                pickle.dump(cache, stream)
                stream.flush()
                os.link(temporary, dest)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
