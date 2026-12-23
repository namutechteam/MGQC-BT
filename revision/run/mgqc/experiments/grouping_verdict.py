#!/usr/bin/env python3
"""
R10 verdict.  Both rules fixed by the protocol before the run.

A  rel(arb) = mean_seed[(MAE(arb) - MAE(elem)) / MAE(elem)]
     >= +10% in >= 5 configs      success -- the grouping has to be chemical
     |rel| <  5% in >= 5 configs  failure -- only consistency matters
     otherwise                    partial

B  gain(arm) = mean_seed[(MAE(shuffled) - MAE(arm)) / MAE(arm)]
     gain(lenq) <= 30% of gain(chem)   chemistry
     gain(lenq) >= 70% of gain(chem)   geometry
     otherwise                         mixed

`chem` and `shuffled` come from the existing CSVs -- they are not re-run.
"""
import argparse, csv, os, sys
import numpy as np
from .. import core as C

CONFIGS = ["A1", "A2", "B1", "B2", "B3", "B4", "B5"]
# existing arms: (file, arm name) per config
OLD = {c: ("E1_sevenconfig_tft.csv", "E1_sevenconfig_zzshuf.csv")
       for c in ["A1", "B1", "B2", "B3", "B4"]}
OLD["A2"] = ("E1_sevenconfig_A2tft.csv", "E1_sevenconfig_A2zzshuf.csv")
OLD["B5"] = ("E1_sevenconfig_b5s40.csv", "E1_sevenconfig_b5s40zzshuf.csv")


def load(files):
    out = {}
    for fn in files:
        p = os.path.join(C.RESULTS, fn)
        if not os.path.exists(p):
            print(f"  !! missing {fn}"); continue
        for r in csv.DictReader(open(p)):
            if r.get("mae") in (None, "", "nan"):
                continue
            out.setdefault((r["config"], r["arm"]), {})[int(r["seed"])] = float(r["mae"])
    return out


def paired(tab, cfg, a, b):
    A, B = tab.get((cfg, a)), tab.get((cfg, b))
    if not A or not B:
        return None
    s = sorted(set(A) & set(B))
    if len(s) < 2:
        return None
    x = np.array([A[i] for i in s]); y = np.array([B[i] for i in s])
    st = C.paired_test(x, y); st["n"] = len(s)
    st["mean_a"], st["mean_b"] = x.mean(), y.mean()
    return st


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="R10_grouping.csv")
    ap.add_argument("--extra", default="")
    a = ap.parse_args(argv)
    files = [a.inp] + [x for x in a.extra.split(",") if x]
    files += sorted({f for pair in OLD.values() for f in pair})
    tab = load(files)
    ren = {"zz_bytype_r3": "chem_true", "zz_shuffled_r3": "shuffled"}
    for (cfg, arm), v in list(tab.items()):
        if arm in ren:
            tab[(cfg, ren[arm])] = v

    # ---- null control
    print("=" * 96)
    print("  NULL CONTROL -- bijection must reproduce chem (hypothesis space unchanged)")
    print("=" * 96)
    for c in CONFIGS:
        st = paired(tab, c, "bijection", "chem")
        if st:
            ok = abs(st["mean_a"] - st["mean_b"]) < 5e-4
            print(f"  {c:<4} bijection {st['mean_a']:.4f}  chem {st['mean_b']:.4f}  "
                  f"|d| {abs(st['mean_a']-st['mean_b']):.2e}  n={st['n']}  "
                  f"{'PASS' if ok else 'FAIL'}")

    # ---- experiment A
    print("\n" + "=" * 96)
    print("  EXPERIMENT A -- chemical merge (elem) vs arbitrary merge (arb)")
    print("=" * 96)
    print(f"  {'config':<7}{'n':>3}{'elem':>9}{'arb':>9}{'rel(arb)':>11}"
          f"{'p':>9}{'groups e/a':>13}")
    n10 = n5 = tot = 0
    for c in CONFIGS:
        st = paired(tab, c, "arb", "elem")
        if not st:
            print(f"  {c:<7}  (missing)"); continue
        tot += 1
        rel = (st["mean_a"] - st["mean_b"]) / st["mean_b"]
        n10 += rel >= 0.10
        n5 += abs(rel) < 0.05
        ge = ga = "-"
        for fn in [a.inp] + [x for x in a.extra.split(",") if x]:
            p = os.path.join(C.RESULTS, fn)
            if not os.path.exists(p):
                continue
            for r in csv.DictReader(open(p)):
                if r["config"] == c and r.get("group_mode") == "elem":
                    ge = r.get("n_groups", "-")
                if r["config"] == c and r.get("group_mode") == "arb":
                    ga = r.get("n_groups", "-")
        print(f"  {c:<7}{st['n']:>3}{st['mean_b']:>9.4f}{st['mean_a']:>9.4f}"
              f"{rel:>+11.1%}{st['p_wilcoxon']:>9.4f}{f'{ge}/{ga}':>13}")
    if tot:
        v = ("SUCCESS -- the grouping must be chemical" if n10 >= 5 else
             "FAILURE -- only the consistency of sharing matters" if n5 >= 5 else
             "PARTIAL -- report both, withhold interpretation")
        print(f"\n  rel >= +10%: {n10}/{tot}   |rel| < 5%: {n5}/{tot}   VERDICT: {v}")

    # ---- experiment B
    print("\n" + "=" * 96)
    print("  EXPERIMENT B -- chemistry vs geometry   gain = (shuffled - arm) / arm")
    print("=" * 96)
    print(f"  {'config':<7}{'shuffled':>10}{'chem':>9}{'lenq':>9}"
          f"{'gain(chem)':>12}{'gain(lenq)':>12}{'ratio':>8}")
    ratios = []
    for c in CONFIGS:
        gs = {}
        for arm in ("chem_true", "lenq"):
            st = paired(tab, c, "shuffled", arm)
            gs[arm] = None if st is None else (
                (st["mean_a"] - st["mean_b"]) / st["mean_b"], st["mean_b"], st["mean_a"])
        if not gs["chem_true"] or not gs["lenq"]:
            print(f"  {c:<7}  (missing)"); continue
        gc, mc, msh = gs["chem_true"]; gl, ml, _ = gs["lenq"]
        r = gl / gc if gc else float("nan")
        ratios.append(r)
        print(f"  {c:<7}{msh:>10.4f}{mc:>9.4f}{ml:>9.4f}"
              f"{gc:>+12.1%}{gl:>+12.1%}{r:>8.2f}")
    if ratios:
        m = float(np.median(ratios))
        v = ("CHEMISTRY" if m <= 0.30 else "GEOMETRY" if m >= 0.70 else "MIXED")
        print(f"\n  median gain(lenq)/gain(chem) = {m:.2f}   VERDICT: {v}")


if __name__ == "__main__":
    main()
