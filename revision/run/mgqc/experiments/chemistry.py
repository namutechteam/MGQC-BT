"""Does the ordering the model learns over bond types carry chemistry?

The circuit is never told what a bond type means. It is given an integer index
per type and a coefficient to learn against that index. The question this asks
is whether the coefficients it arrives at line up with two properties of the
bond that were never supplied: the electronegativity difference between the two
elements, and the mean bond enthalpy.

A confound has to be removed first. The applied angle is

    theta_ij = J_ij * alpha_tau ,     J_ij = Z_i Z_j / ((Z_i + Z_j) sqrt(m))

so the coefficient sits on top of a fixed prefactor that is itself a function of
the two nuclear charges, and both chemical properties correlate with nuclear
charge. The sqrt(m) factor depends on the molecule, not the bond type, so the
type-dependent part of the prefactor is Z_i Z_j / (Z_i + Z_j); that is what is
partialled out here.

Method, fixed before the numbers were looked at
-----------------------------------------------
  vocabulary   every bond type present in a configuration for which the
               reference table below carries a value
  frequency    types occurring fewer than MIN_BONDS times in the split are
               dropped: a coefficient seen that rarely is not constrained by
               the data. The primary setting is MIN_BONDS = 10; 0 and 20 are
               reported beside it as a sensitivity check, as is the restriction
               to the nine types common to all seven configurations
  alpha        mean of the learned coefficient over seeds, per configuration
  statistic    Spearman correlation with the rank of the prefactor partialled
               out of both variables; p from Student's t on n - 3 degrees of
               freedom
  combining    the seven per-configuration p values are combined by Fisher's
               method. Configurations are treated as the unit of replication;
               seeds are not, because seeds within a configuration share the
               dataset

Every cell of that grid is written to the output CSV, so the primary setting
can be checked against the alternatives rather than taken on trust.

Reference values
----------------
Pauling electronegativities and mean bond enthalpies are the standard tabulated
values (CRC Handbook of Chemistry and Physics; Luo, Comprehensive Handbook of
Chemical Bond Energies, CRC Press, 2007). Three types carry no dependable mean
enthalpy -- N-S, O-S, and O#S, the last an artifact of the bond-order proxy
rather than a real triple bond -- and are excluded from the enthalpy analysis
only. Electronegativity is defined for every pair, so no type is excluded there.
"""
import argparse
import collections
import csv
import os

import numpy as np
from scipy import stats

from ..core import PAPER, RESULTS  # noqa: F401  (RESULTS is the output root)

CFG = ["A1", "A2", "B1", "B2", "B3", "B4", "B5"]
ARM = "zz_bytype_r3"
MIN_BONDS = 10

# Pauling electronegativity
EN = {"H": 2.20, "C": 2.55, "N": 3.04, "O": 3.44, "S": 2.58, "Cl": 3.16}

# nuclear charge
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16, "Cl": 17}

# mean bond enthalpy, kJ/mol; None where no dependable tabulated value exists
BDE = {
    "H-C": 413, "H-N": 391, "H-O": 463,
    "C-C": 348, "C-N": 293, "C-O": 358, "C-S": 259, "C-Cl": 328,
    "C=C": 614, "C=N": 615, "C=O": 799, "C=S": 573,
    "C#C": 839, "C#N": 891, "C#O": 1072,
    "N-N": 163, "N-O": 201, "N-S": None,
    "N=N": 418, "N=O": 607,
    "N#N": 945,
    "O-S": None, "O=S": 522, "O#S": None,
}


def split_type(t):
    """'C=O' -> ('C', 'O'). The separator encodes the bond-order proxy."""
    for s in "-=#":
        if s in t:
            a, b = t.split(s)
            return a, b
    raise ValueError(t)


def partial_spearman(x, y, z):
    """Spearman correlation of x and y with the rank of z removed from both.

    Ranks are taken first, then z's rank is regressed out of the other two by
    ordinary least squares and the correlation of the residuals is returned.
    The p value is Student's t on n - 3 degrees of freedom, the usual test for
    a first-order partial correlation.
    """
    n = len(x)
    if n < 5:
        return float("nan"), float("nan"), n
    rx, ry, rz = (stats.rankdata(v).astype(float) for v in (x, y, z))
    A = np.c_[np.ones(n), rz]

    def resid(v):
        return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]

    r = float(np.corrcoef(resid(rx), resid(ry))[0, 1])
    r = min(max(r, -0.999999), 0.999999)
    t = r * np.sqrt((n - 3) / (1 - r * r))
    p = float(2 * stats.t.sf(abs(t), n - 3))
    return r, p, n


# The two files the rest of the manuscript build reads for the learned
# coefficients: the types-from-train runs, six configurations plus A2. Other
# E1_alpha_learned_*.csv files in a working results directory belong to other
# protocols (canonical ordering, the 40-seed B5 sweep) and must not be pooled
# with these, so the set is named rather than globbed.
ALPHA_FILES = ("E1_alpha_learned_tft.csv", "E1_alpha_learned_A2tft.csv")


def load_alpha(res):
    """mean learned coefficient and mean occurrence count, per config and type."""
    a = collections.defaultdict(lambda: collections.defaultdict(list))
    nb = collections.defaultdict(lambda: collections.defaultdict(list))
    files = [os.path.join(res, n) for n in ALPHA_FILES
             if os.path.exists(os.path.join(res, n))]
    if not files:
        raise SystemExit(f"none of {ALPHA_FILES} under {res}")
    for f in files:
        for r in csv.DictReader(open(f)):
            if r.get("arm") != ARM:
                continue
            try:
                a[r["config"]][r["type"]].append(float(r["alpha_learned"]))
                nb[r["config"]][r["type"]].append(float(r["n_bonds"]))
            except (ValueError, KeyError):
                pass
    return ({c: {t: float(np.mean(v)) for t, v in d.items()} for c, d in a.items()},
            {c: {t: float(np.mean(v)) for t, v in d.items()} for c, d in nb.items()})


def vocabulary(alpha, nb, cfg, prop, floor, common_only, common):
    """The types entering one configuration's correlation, after the filters."""
    out = []
    for t in sorted(alpha.get(cfg, {})):
        if common_only and t not in common:
            continue
        if nb[cfg].get(t, 0) < floor:
            continue
        if prop == "bde" and BDE.get(t) is None:
            continue
        out.append(t)
    return out


def one_cell(alpha, nb, prop, floor, common_only, common):
    """Per-configuration partial correlations for one setting, plus Fisher."""
    rows, ps = [], []
    for c in CFG:
        types = vocabulary(alpha, nb, c, prop, floor, common_only, common)
        if len(types) < 5:
            rows.append((c, len(types), float("nan"), float("nan")))
            continue
        av = [alpha[c][t] for t in types]
        pref, yv = [], []
        for t in types:
            e1, e2 = split_type(t)
            pref.append(Z[e1] * Z[e2] / (Z[e1] + Z[e2]))
            yv.append(abs(EN[e1] - EN[e2]) if prop == "en" else BDE[t])
        r, p, n = partial_spearman(av, yv, pref)
        rows.append((c, n, r, p))
        if p == p:
            ps.append(p)
    fisher = float(stats.combine_pvalues(ps, method="fisher")[1]) if len(ps) > 1 else float("nan")
    rr = [r for _, _, r, _ in rows if r == r]
    return rows, float(np.mean(rr)) if rr else float("nan"), fisher, sum(r < 0 for r in rr), len(rr)


def raw_prefactor_correlation(alpha, nb, floor, common_only, common):
    """Do the coefficients simply invert the fixed prefactor? (uncorrected)"""
    rows, ps = [], []
    for c in CFG:
        types = vocabulary(alpha, nb, c, "en", floor, common_only, common)
        if len(types) < 5:
            continue
        av = [alpha[c][t] for t in types]
        pref = []
        for t in types:
            e1, e2 = split_type(t)
            pref.append(Z[e1] * Z[e2] / (Z[e1] + Z[e2]))
        r = stats.spearmanr(av, pref)
        rows.append((c, len(types), float(r.statistic), float(r.pvalue)))
        ps.append(float(r.pvalue))
    fisher = float(stats.combine_pvalues(ps, method="fisher")[1]) if len(ps) > 1 else float("nan")
    return rows, float(np.mean([x[2] for x in rows])), fisher


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="mgqc run chemistry",
        description="Partial rank correlation of the learned coefficients "
                    "against electronegativity difference and mean bond "
                    "enthalpy, with the fixed prefactor partialled out.")
    ap.add_argument("--results", default=RESULTS,
                    help="directory holding E1_alpha_learned*.csv")
    ap.add_argument("--out", default=None, help="output CSV (default: RESULTS/R11_chemistry.csv)")
    ap.add_argument("--min-bonds", type=int, default=MIN_BONDS,
                    help=f"primary occurrence floor (default {MIN_BONDS})")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.results, "R11_chemistry.csv")

    alpha, nb = load_alpha(a.results)
    have = [c for c in CFG if c in alpha]
    common = set.intersection(*[set(alpha[c]) for c in have]) if have else set()

    settings = [("per-config", a.min_bonds, False), ("per-config", 0, False),
                ("per-config", 20, False), ("common-9", 0, True)]
    primary = settings[0]

    print(f"\n  learned coefficients: {len(have)} configurations, "
          f"{len(set().union(*[set(alpha[c]) for c in have]))} bond types, "
          f"{len(common)} common to all\n")
    print("  prefactor partialled out: Z_i Z_j / (Z_i + Z_j)")
    print(f"  primary setting: per-configuration vocabulary, "
          f"occurrence floor {a.min_bonds}\n")

    rec = []
    for prop, label in (("en", "electronegativity difference"),
                        ("bde", "mean bond enthalpy")):
        print(f"  {'=' * 84}\n  {label}\n  {'=' * 84}")
        for vocab, floor, common_only in settings:
            rows, mr, fp, neg, tot = one_cell(alpha, nb, prop, floor, common_only, common)
            tag = "primary" if (vocab, floor, common_only) == primary else ""
            name = f"{vocab}, floor {floor}"
            print(f"\n  {name:<26s} mean partial rho = {mr:+.3f}   "
                  f"Fisher p = {fp:.2e}   negative in {neg}/{tot}  {tag}")
            print("    " + "  ".join(f"{c}" for c in CFG))
            print("    n     " + " ".join(f"{n:>5d}" if n else "    -" for _, n, _, _ in rows))
            print("    rho   " + " ".join(f"{r:+.2f}" if r == r else "    -" for _, _, r, _ in rows))
            print("    p     " + " ".join(f"{p:.3f}" if p == p else "    -" for _, _, _, p in rows))
            for c, n, r, p in rows:
                rec.append(dict(property=prop, vocabulary=vocab, min_bonds=floor,
                                config=c, n_types=n, partial_rho=r, p=p,
                                mean_partial_rho=mr, fisher_p=fp,
                                n_negative=neg, n_configs=tot,
                                primary=int((vocab, floor, common_only) == primary)))

    print(f"\n  {'=' * 84}\n  control: coefficient against the fixed prefactor, "
          f"uncorrected\n  {'=' * 84}")
    rows, mr, fp = raw_prefactor_correlation(alpha, nb, a.min_bonds, False, common)
    print(f"\n  mean Spearman rho = {mr:+.3f}   Fisher p = {fp:.2e}")
    print("    " + " ".join(f"{c}:{r:+.2f}" for c, _, r, _ in rows))
    for c, n, r, p in rows:
        rec.append(dict(property="prefactor", vocabulary="per-config",
                        min_bonds=a.min_bonds, config=c, n_types=n,
                        partial_rho=r, p=p, mean_partial_rho=mr, fisher_p=fp,
                        n_negative=sum(x[2] < 0 for x in rows), n_configs=len(rows),
                        primary=1))

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec[0]))
        w.writeheader()
        w.writerows(rec)
    print(f"\n  -> {out}  ({len(rec)} rows)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
