#!/usr/bin/env python3
"""Isomer-group metrics with conformers collapsed.  QM7-X equilibrium structures
include several conformers (c index) of the same molecule (mol_id, iso_idx); a formula
group in the test split therefore mixes isomers with conformers of one isomer.  Here
each (mol_id, iso_idx) keeps only its most stable conformer (largest eAT) before any
within-group statistic is formed.  Reads per-molecule prediction files (H4 or REV_*_pred)."""
import sys, os, csv, json, collections, argparse
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mgqc import core as C
R = os.path.join(os.path.dirname(__file__), "..", "results")
CFG = ["A1", "A2", "B1", "B2", "B3", "B4", "B5"]


def f(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def rd(*names):
    rows = []
    for n in names:
        p = os.path.join(R, n)
        if os.path.exists(p): rows += list(csv.DictReader(open(p)))
    return rows


IDS = {}
def ids(cfg):
    if cfg not in IDS:
        mols = C.load_config(cfg)
        IDS[cfg] = [(m["mol_id"], m["iso_idx"], m.get("conf_idx", m.get("conformer", None))) for m in mols]
    return IDS[cfg]


def groups(rows, arm, collapse):
    """-> {(config, seed, formula): [(y, p, mol_index)]} after optional conformer collapse."""
    byg = collections.defaultdict(list)
    for r in rows:
        if r["arm"] != arm or r["in_isomer_grp"] not in ("1", "True", "true"): continue
        byg[(r["config"], r["seed"], r["formula"])].append((f(r["y_true"]), f(r["pred"]), int(r["mol_index"])))
    if collapse:
        out = {}
        for k, mem in byg.items():
            best = {}
            for y, p, mi in mem:
                mid, iso, _ = ids(k[0])[mi]
                if (mid, iso) not in best or y > best[(mid, iso)][0]:
                    best[(mid, iso)] = (y, p, mi)
            out[k] = list(best.values())
        byg = out
    return {k: v for k, v in byg.items() if len(v) >= 2}


def census(rows, arm):
    g = groups(rows, arm, False)
    n_mem = sum(len(v) for v in g.values()); dup = pure = twin = stereo = 0
    for (cfg, s, fo), mem in g.items():
        keys = [ids(cfg)[mi][:2] for _, _, mi in mem]
        cnt = collections.Counter(keys)
        dup += sum(c - 1 for c in cnt.values())
        if len(cnt) == 1: pure += 1
        ys = np.array([y for y, _, _ in mem]); kb = keys[int(np.argmax(ys))]
        if cnt[kb] > 1: twin += 1
        mids = collections.Counter(k[0] for k in cnt)
        stereo += sum(c - 1 for c in mids.values())
    gc = groups(rows, arm, True)
    return dict(groups=len(g), members=n_mem, conformer_duplicates=dup, pure_conformer_groups=pure,
                top_has_conformer_twin=twin, stereo_pairs=stereo, groups_after_collapse=len(gc),
                members_after_collapse=sum(len(v) for v in gc.values()))


def metrics(g):
    """within-group MAE (self-centred), size-weighted Spearman rho, per (config, seed)."""
    out = collections.defaultdict(lambda: dict(dt=[], dp=[], rhos=[], w=[]))
    for (cfg, s, fo), mem in g.items():
        y = np.array([m[0] for m in mem]); p = np.array([m[1] for m in mem])
        o = out[(cfg, s)]
        o["dt"] += list(y - y.mean()); o["dp"] += list(p - p.mean())
        if len(mem) >= 3:
            r = stats.spearmanr(y, p).statistic
            if not np.isnan(r): o["rhos"].append(r); o["w"].append(len(mem))
    res = {}
    for k, o in out.items():
        res[k] = dict(isomer_mae=float(np.mean(np.abs(np.array(o["dt"]) - np.array(o["dp"])))),
                      isomer_rho=float(np.average(o["rhos"], weights=o["w"])) if o["rhos"] else np.nan)
    return res


def top1(gs, arms, strata=(2, 10**6)):
    cells = set.intersection(*[{k[:2] for k in gs[a]} for a in arms])
    hit = {a: collections.defaultdict(list) for a in arms}; chance = collections.defaultdict(list); ng = 0
    for a in arms:
        for (cfg, s, fo), mem in gs[a].items():
            if (cfg, s) not in cells or not (strata[0] <= len(mem) <= strata[1]): continue
            y = np.array([m[0] for m in mem]); p = np.array([m[1] for m in mem])
            top = p == p.max(); hit[a][fo].append(float(top[int(np.argmax(y))]) / top.sum())
            if a == arms[0]: chance[fo].append(1 / len(mem)); ng += 1
    forms = sorted(set.intersection(*[set(hit[a]) for a in arms]))
    rate = {a: 100 * np.mean([np.mean(hit[a][fo]) for fo in forms]) for a in arms}
    rate["chance"] = 100 * np.mean([np.mean(chance[fo]) for fo in forms]); rate["formulas"] = len(forms); rate["groups"] = ng
    rng = np.random.default_rng(0); diffs = {}
    for a in arms[1:]:
        d = np.array([np.mean(hit[arms[0]][fo]) - np.mean(hit[a][fo]) for fo in forms]) * 100
        bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        diffs[a] = dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                        p=float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0, nfor=int((d > 0).sum()), nagainst=int((d < 0).sum()))
    return rate, diffs


def paired(a, b):
    k = sorted(set(a) & set(b)); x = np.array([a[i] for i in k]); y = np.array([b[i] for i in k])
    return float(np.mean((x - y) / y) * 100), float(stats.wilcoxon(x, y).pvalue), len(k)


def composition_preds(cfg, seed):
    """Composition-model (element-count linear model) predictions, fitted on the training split."""
    from collections import Counter
    from sklearn.linear_model import LinearRegression
    mols = C.load_config(cfg)
    elements = sorted({int(z) for m in mols for z in m["Z"]}); ei = {e: i for i, e in enumerate(elements)}
    X = np.zeros((len(mols), len(elements)))
    for i, m in enumerate(mols):
        for z, c in Counter(int(z) for z in m["Z"]).items(): X[i, ei[z]] = c
    y = np.array([C.target_value(m, "eAT") for m in mols])
    tr, te = C.make_split(mols, "molecule", seed)
    return LinearRegression().fit(X[tr], y[tr]).predict(X), y, te


def write_files(rows):
    """H4_full_collapsed.csv (per-molecule rows of the collapsed groups, arms circuit /
    krr_res / composition) and REV_isomer_collapsed_metrics.csv (per config, seed, arm)."""
    circ = [r for r in rows if r["arm"] == "circuit"]; krr = [r for r in rows if r["arm"] == "krr_res"]
    cells = sorted({(r["config"], r["seed"]) for r in circ} & {(r["config"], r["seed"]) for r in krr})
    comp = []
    for cfg, s in cells:
        pred, y, te = composition_preds(cfg, int(s))
        tmpl = {(r["config"], r["seed"], int(r["mol_index"])): r for r in circ if r["config"] == cfg and r["seed"] == s}
        for k in te:
            t = tmpl.get((cfg, s, int(k)))
            if t is None: continue
            comp.append(dict(t, arm="composition", pred=float(pred[k]), y_true=float(y[k])))
    allrows = [r for r in circ + krr if (r["config"], r["seed"]) in set(cells)] + comp
    out = []
    for arm in ("circuit", "krr_res", "composition"):
        g = groups(allrows, arm, True)
        for (cfg, s, fo), mem in g.items():
            for yv, pv, mi in mem:
                out.append(dict(config=cfg, seed=s, arm=arm, mol_index=mi, formula=fo, y_true=yv, pred=pv,
                                in_isomer_grp=1, isomer_grp_size=len(mem)))
    path = os.path.join(R, "H4_full_collapsed.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print("wrote", path, len(out), "rows; cells", len(cells))
    met = []
    for arm, lab in (("circuit", "zz_bytype_r3"), ("krr_res", "krr_res")):
        for (cfg, s), v in metrics(groups(allrows, arm, True)).items():
            met.append(dict(config=cfg, seed=s, arm=lab, **v))
    path = os.path.join(R, "REV_isomer_collapsed_metrics.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(met[0].keys())); w.writeheader(); w.writerows(met)
    print("wrote", path, len(met), "rows")
    # ---- numbers quoted in the main text
    gs = {arm: groups(allrows, arm, True) for arm in ("circuit", "krr_res", "composition")}
    arms = ["circuit", "krr_res", "composition"]
    rate, diffs = top1(gs, arms); d = diffs["krr_res"]
    J = dict(top1=dict(circuit=rate["circuit"], krr_res=rate["krr_res"], composition=rate["composition"], chance=rate["chance"],
                       n_formulas=rate["formulas"], n_groups=rate["groups"], diff=d["mean"], lo=d["lo"], hi=d["hi"], p=d["p"],
                       p_str=(f"{d['p']:.2g}" if d["p"] >= 1e-3 else f"{d['p']:.1e}"), nfor=d["nfor"], nagainst=d["nagainst"]))
    strata = {}
    for lo, hi, name in ((2, 3, "2–3"), (4, 7, "4–7"), (8, 10**6, "8 or more")):
        r_, d_ = top1(gs, arms, (lo, hi)); dk = d_["krr_res"]
        strata[name] = dict(chance=r_["chance"], circuit=r_["circuit"], krr_res=r_["krr_res"], x_circuit=r_["circuit"] / r_["chance"],
                            x_krr=r_["krr_res"] / r_["chance"], diff=dk["mean"], lo=dk["lo"], hi=dk["hi"], p=dk["p"])
    J["strata"] = strata
    names = {"2–3": "two or three", "4–7": "four to seven", "8 or more": "eight or more"}
    res = [k for k, v in strata.items() if v["lo"] > 0]; uns = [k for k, v in strata.items() if v["lo"] <= 0]
    def cell(k): v = strata[k]; return f"{v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]"
    if not res:
        J_s = "not resolved in any single stratum (" + ", ".join(cell(k) for k in strata) + " percentage points, 95 % intervals in brackets)"
    elif not uns:
        J_s = "resolved in every stratum (" + ", ".join(cell(k) for k in strata) + " percentage points, 95 % intervals in brackets)"
    else:
        J_s = ("resolved in the " + ("stratum" if len(res) == 1 else "strata") + " of " + " and ".join(names[k] for k in res) + " members (" +
               " and ".join(cell(k) for k in res) + " percentage points, 95 % intervals in brackets) and not in the " +
               ("stratum" if len(uns) == 1 else "strata") + " of " + " and ".join(names[k] for k in uns) + " (" + ", ".join(cell(k) for k in uns) + ")")
    # rho gain per seed, normalised rank, pooled rates, Fig 5 pooled scatter
    Mc, Mk = metrics(gs["circuit"]), metrics(gs["krr_res"])
    gains = []
    for cfg in CFG:
        a = {s: v["isomer_rho"] for (c, s), v in Mc.items() if c == cfg}; b = {s: v["isomer_rho"] for (c, s), v in Mk.items() if c == cfg}
        k = sorted(set(a) & set(b)); gains.append(100 * np.mean([(a[s] - b[s]) / b[s] for s in k]))
    def nrank(g):
        out = []
        for mem in g.values():
            y = np.array([m[0] for m in mem]); p = np.array([m[1] for m in mem]); n = len(mem)
            r = stats.rankdata(-p, method="average")[int(np.argmax(y))]        # mid-rank for ties
            out.append((r - 1) / (n - 1))
        return float(np.mean(out))
    def pooled(g):
        return 100 * np.mean([float((np.array([m[1] for m in mem]) == max(m[1] for m in mem))[int(np.argmax([m[0] for m in mem]))]) / sum(np.array([m[1] for m in mem]) == max(m[1] for m in mem)) for mem in g.values()])
    def fig5(g):
        xs, ys = [], []
        for mem in g.values():
            y = np.array([m[0] for m in mem]); p = np.array([m[1] for m in mem]); xs += list(y - y.mean()); ys += list(p - p.mean())
        xs, ys = np.array(xs), np.array(ys); return float(stats.spearmanr(xs, ys).statistic), float(np.mean(np.abs(xs - ys)))
    r5c, m5c = fig5(gs["circuit"]); r5k, m5k = fig5(gs["krr_res"])
    J["summary"] = dict(rho_gain_lo=min(gains), rho_gain_hi=max(gains), rho_gains=dict(zip(CFG, gains)),
                        nrank_circuit=nrank(gs["circuit"]), nrank_krr=nrank(gs["krr_res"]), nrank_comp=nrank(gs["composition"]),
                        pooled_circuit=pooled(gs["circuit"]), pooled_krr=pooled(gs["krr_res"]),
                        fig5_rho_circuit=r5c, fig5_mae_circuit=m5c, fig5_rho_krr=r5k, fig5_mae_krr=m5k, strata_sentence=J_s)
    # ---- alternative groupings (elem, lenq) inside collapsed groups, all seeds
    have = {r["arm"] for r in rows}
    if {"elem", "lenq"} <= have:
        gE = {a_: groups(rows, a_, True) for a_ in ("elem", "lenq")}
        ME = {a_: metrics(gE[a_]) for a_ in gE}
        def fmtp(p): return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"
        T22 = []
        for cfg in CFG:
            ch = {s: v["isomer_mae"] for (c, s), v in Mc.items() if c == cfg}
            row = dict(config=cfg, n=len(ch), mae_chem=f"{np.mean(list(ch.values())):.3f}",
                       rho_chem=f"{np.nanmean([v['isomer_rho'] for (c, s), v in Mc.items() if c == cfg]):.3f}")
            for a_ in ("elem", "lenq"):
                mm = {s: v["isomer_mae"] for (c, s), v in ME[a_].items() if c == cfg}
                dd, pp, n = paired(ch, mm)
                row[f"mae_{a_}"] = f"{np.mean(list(mm.values())):.3f}"; row[f"d_{a_}"] = f"{dd:+.1f}"; row[f"p_{a_}"] = fmtp(pp)
                row[f"rho_{a_}"] = f"{np.nanmean([v['isomer_rho'] for (c, s), v in ME[a_].items() if c == cfg]):.3f}"
            T22.append(row)
        J["T22"] = T22
        g4 = dict(gs); g4.update(gE)
        arms4 = ["circuit", "elem", "lenq", "krr_res"]
        r4, d4 = top1(g4, arms4)
        J["top1_groupings"] = dict(overall={a_: dict(rate=r4[a_], **({"diff": d4[a_]["mean"], **{k: v for k, v in d4[a_].items() if k != "mean"}} if a_ in d4 else {})) for a_ in arms4}, chance=r4["chance"], n_formulas=r4["formulas"], n_groups=r4["groups"])
        # rho lowered on how many configs
        J["rho_lower_counts"] = {a_: int(sum(float(r[f"rho_{a_}"]) < float(r["rho_chem"]) for r in T22)) for a_ in ("elem", "lenq")}
    J["census_before_collapse"] = census(rows, "circuit")
    jp = os.path.join(os.path.dirname(__file__), "output", "isomer_v4.json"); os.makedirs(os.path.dirname(jp), exist_ok=True)
    json.dump(J, open(jp, "w"), indent=1, ensure_ascii=False); print("wrote", jp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="h4", choices=["h4", "full"])
    ap.add_argument("--collapse", type=int, default=1)
    ap.add_argument("--write", action="store_true", help="write H4_full_collapsed.csv and REV_isomer_collapsed_metrics.csv")
    a = ap.parse_args()
    if a.source == "h4":
        rows = [r for r in rd("H4_stratified.csv") if r["arm"] in ("circuit", "krr_res", "composition")]
        arms = ["circuit", "krr_res", "composition"]
    else:
        rows = [dict(r, arm="circuit") for r in rd("REV_isomer_groupings_pred_chem.csv")]
        rows += [r for r in rd("REV_krr_tuned_pred.csv") if r["arm"] == "krr_res"]
        rows += rd("REV_isomer_groupings_pred.csv")          # elem, lenq
        arms = ["circuit", "krr_res", "elem", "lenq"]
    print("census (circuit arm, before collapse):", json.dumps(census(rows, "circuit")))
    if a.write:
        write_files(rows); return
    gs = {arm: groups(rows, arm, bool(a.collapse)) for arm in arms}
    M = {arm: metrics(gs[arm]) for arm in arms}
    print(f"\ncollapse={a.collapse}  within-group MAE (eV) and rho, mean over seeds; paired circuit vs arm (negative favours circuit)")
    for cfg in CFG:
        line = [cfg]
        for arm in arms:
            mm = {s: v["isomer_mae"] for (c, s), v in M[arm].items() if c == cfg}
            rr = {s: v["isomer_rho"] for (c, s), v in M[arm].items() if c == cfg and not np.isnan(v["isomer_rho"])}
            line.append(f"{arm}: MAE {np.mean(list(mm.values())):.3f} rho {np.mean(list(rr.values())):.3f} (n={len(mm)})")
            if arm != "circuit":
                cm = {s: v["isomer_mae"] for (c, s), v in M["circuit"].items() if c == cfg}
                d, p, n = paired(cm, mm); line.append(f"Δ {d:+.1f} % p={p:.2g}")
        print(" | ".join(line))
    print("\ntop-1 by formula, strata:")
    for lo, hi, name in ((2, 3, "2-3"), (4, 7, "4-7"), (8, 10**6, "8+"), (2, 10**6, "all")):
        rate, diffs = top1(gs, arms, (lo, hi))
        s = f"{name:4s} formulas {rate['formulas']:3d} groups {rate['groups']:4d} chance {rate['chance']:.1f} | " + " ".join(f"{a_} {rate[a_]:.1f}" for a_ in arms)
        s += " | " + " ".join(f"circ−{a_} {d['mean']:+.1f} [{d['lo']:+.1f},{d['hi']:+.1f}] p={d['p']:.2g} ({d['nfor']}/{d['nagainst']})" for a_, d in diffs.items())
        print(s)


if __name__ == "__main__":
    main()
