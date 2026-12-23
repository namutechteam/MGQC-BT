#!/usr/bin/env python3
"""Supplementary Tables 18-22 of the revised manuscript and the numbers quoted in the
revised text, computed from results/REV_*.csv and the published per-seed files.
Convention throughout: a paired relative difference is the circuit (or the chemical
grouping) against the named alternative, (a - b)/b averaged over seeds, so NEGATIVE
favours the circuit, as in Supplementary Table 6.   Writes output/supp_tables_rev.json
and prints Markdown."""
import collections, csv, json, os, sys
import numpy as np
from scipy import stats

R = os.environ.get("RES", os.path.join(os.path.dirname(__file__), "..", "results"))
OUT = os.path.join(os.path.dirname(__file__), "output", "supp_tables_rev.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
CFG = ["A1", "A2", "B1", "B2", "B3", "B4", "B5"]
Q = "zz_bytype_r3"


def rd(*names):
    rows = []
    for n in names:
        p = os.path.join(R, n)
        if os.path.exists(p):
            rows += list(csv.DictReader(open(p)))
    return rows


def f(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def by_seed(rows, arm, col, cfg):
    return {int(r["seed"]): f(r[col]) for r in rows if r["arm"] == arm and r["config"] == cfg and f(r.get(col)) is not None}


def paired(a, b):
    """mean (a-b)/b over shared seeds, Wilcoxon p, n.  Negative favours a."""
    k = sorted(set(a) & set(b))
    if len(k) < 3: return None, None, len(k)
    x = np.array([a[i] for i in k]); y = np.array([b[i] for i in k])
    return float(np.mean((x - y) / y) * 100), float(stats.wilcoxon(x, y).pvalue), len(k)


def pct(d): return "—" if d is None else f"{d:+.1f}"
def fp(p): return "—" if p is None else (f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}")
def mean(d): return "—" if not d else f"{np.mean(list(d.values())):.3f}"


E = [r for r in rd("E1_sevenconfig_tft.csv", "E1_sevenconfig_A2tft.csv") if r["config"] != "B5"]
E += rd("E1_sevenconfig_b5s40.csv")
E += [r for r in rd("E1_sevenconfig_zzshuf.csv", "E1_sevenconfig_A2zzshuf.csv") if r["config"] != "B5"]
E += rd("E1_sevenconfig_b5s40zzshuf.csv")
H4 = rd("H4_stratified.csv")
T = {}
md = []
P = md.append

# ------------------------------------------------------------------ T18 KRR CV
K = rd("REV_krr_tuned.csv"); KW = rd("REV_krr_tuned_wide.csv")
rows = []
for c in CFG:
    fx = by_seed(K, "krr_res", "mae", c); cv = by_seed(K, "krr_res_cv", "mae", c); q = by_seed(E, Q, "mae", c)
    if not cv: continue
    modal = collections.Counter((r["alpha"], r["gamma"]) for r in K if r["arm"] == "krr_res_cv" and r["config"] == c).most_common(1)[0]
    d_cv, p_cv, n = paired(cv, fx)             # CV against fixed: positive = CV worse
    d_q, p_q, _ = paired(q, cv)                # circuit against CV
    row = dict(config=c, n=n, mae_fixed=mean(fx), mae_cv=mean(cv), modal=f"({float(modal[0][0]):g}, {float(modal[0][1]):g}) ×{modal[1]}",
               d_cv=pct(d_cv), p_cv=fp(p_cv), d_q=pct(d_q), p_q=fp(p_q))
    if KW:
        cw = by_seed(KW, "krr_res_cv", "mae", c)
        mw = collections.Counter((r["alpha"], r["gamma"]) for r in KW if r["arm"] == "krr_res_cv" and r["config"] == c).most_common(1)[0]
        d_w, p_w, _ = paired(cw, fx); d_qw, p_qw, _ = paired(q, cw)
        row.update(mae_cv_wide=mean(cw), modal_wide=f"({float(mw[0][0]):g}, {float(mw[0][1]):g}) ×{mw[1]}", d_w=pct(d_w), p_w=fp(p_w), d_qw=pct(d_qw), p_qw=fp(p_qw))
    rows.append(row)
T["T18"] = rows
P("## Supplementary Table 18 | KRR-res with hyper-parameters selected by cross-validation\n")
hdr = "| Config | n | MAE fixed | MAE CV (grid 5×4) | modal (α, γ) | CV vs fixed (%) | p | circuit vs CV (%) | p |"
if KW: hdr = hdr + " MAE CV (grid 7×6) | modal (α, γ) | CV vs fixed (%) | p | circuit vs CV (%) | p |"
P(hdr); P("|" + "---|" * hdr.count("|"));
for r in rows:
    line = f"| {r['config']} | {r['n']} | {r['mae_fixed']} | {r['mae_cv']} | {r['modal']} | {r['d_cv']} | {r['p_cv']} | {r['d_q']} | {r['p_q']} |"
    if KW: line += f" {r['mae_cv_wide']} | {r['modal_wide']} | {r['d_w']} | {r['p_w']} | {r['d_qw']} | {r['p_qw']} |"
    P(line)
P("")

# ------------------------------------------------------------------ T19 bond-type counts
B = rd("REV_bondtype_counts.csv")
rows = []
for r in B:
    row = dict(bond_type=r["bond_type"])
    for c in CFG:
        n, nt = int(float(r[f"{c}_all"])), int(float(r[f"{c}_train42"]))
        row[c] = "" if n == 0 else f"{n} ({nt})"
    row["n_configs"] = sum(int(float(r[f"{c}_all"])) > 0 for c in CFG)
    rows.append(row)
T["T19"] = rows
P("## Supplementary Table 19 | Bond-type vocabulary with occurrence counts\n")
P("| Bond type | Configs | " + " | ".join(CFG) + " |"); P("|---|---|" + "---|" * 7)
for r in rows: P(f"| {r['bond_type']} | {r['n_configs']} | " + " | ".join(r[c] for c in CFG) + " |")
P("")

# ------------------------------------------------------------------ T20 stratified
S = rd("REV_stratified.csv")
rows = []
for c in CFG:
    ch = by_seed(E, Q, "mae", c); we = by_seed(S, "zz_shuffled_within_elem", "mae", c)
    wo = by_seed(S, "zz_shuffled_within_order", "mae", c); al = by_seed(E, "zz_shuffled_r3", "mae", c)
    if not we: continue
    de, pe, n = paired(ch, we); do, po, _ = paired(ch, wo); da, pa, _ = paired(ch, al)
    rows.append(dict(config=c, n=n, chem=mean(ch), we=mean(we), d_we=pct(de), p_we=fp(pe), wo=mean(wo), d_wo=pct(do), p_wo=fp(po), al=mean(al), d_al=pct(da), p_al=fp(pa)))
T["T20"] = rows
P("## Supplementary Table 20 | Stratified randomization of the grouping (circuit vs control; negative favours the circuit)\n")
P("| Config | n | MAE, true grouping | order proxy redrawn within element pair | Δ (%) | p | element pair redrawn within order class | Δ (%) | p | both redrawn (Fig. 2) | Δ (%) | p |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows: P(f"| {r['config']} | {r['n']} | {r['chem']} | {r['we']} | {r['d_we']} | {r['p_we']} | {r['wo']} | {r['d_wo']} | {r['p_wo']} | {r['al']} | {r['d_al']} | {r['p_al']} |")
P("")

# ------------------------------------------------------------------ T21 curves
Cv = rd("REV_curves.csv")
rows = []
eps = [0, 5, 10, 25, 50, 99]
for c in sorted(set(r["config"] for r in Cv), key=CFG.index):
    for arm, lab in (("zz_bytype_r3", "MGQC-BT"), ("none_r3", "α = 0 control")):
        rr = [r for r in Cv if r["config"] == c and r["arm"] == arm]
        if not rr: continue
        seeds = sorted(set(r["seed"] for r in rr))
        def at(col, e): return np.mean([f(r[col]) for r in rr if int(r["epoch"]) == e])
        drop = np.mean([1 - f([r for r in rr if r["seed"] == s and int(r["epoch"]) == 99][0]["loss"]) / f([r for r in rr if r["seed"] == s and int(r["epoch"]) == 0][0]["loss"]) for s in seeds])
        rows.append(dict(config=c, arm=lab, n=len(seeds), **{f"loss{e}": f"{at('loss', e):.3f}" for e in eps}, drop=f"{drop*100:.0f} %",
                         g0=f"{at('grad_norm', 0):.1e}", g50=f"{at('grad_norm', 50):.1e}", g99=f"{at('grad_norm', 99):.1e}"))
T["T21"] = rows
P("## Supplementary Table 21 | Training curves of the α = 0 control and the circuit\n")
P("| Config | Arm | n | " + " | ".join(f"loss, epoch {e}" for e in eps) + " | loss removed | ‖g‖ epoch 0 | ‖g‖ epoch 50 | ‖g‖ epoch 99 |")
P("|---|---|---|" + "---|" * (len(eps) + 4))
for r in rows: P(f"| {r['config']} | {r['arm']} | {r['n']} | " + " | ".join(r[f"loss{e}"] for e in eps) + f" | {r['drop']} | {r['g0']} | {r['g50']} | {r['g99']} |")
P("")

# ------------------------------------------------------------------ T22 elem / lenq isomer metrics + top-1
G = rd("REV_isomer_groupings.csv"); GP = rd("REV_isomer_groupings_pred.csv")
GC = rd("REV_isomer_groupings_pred_chem.csv")           # chemical grouping, all seeds (job 10368)
KP = [r for r in rd("REV_krr_tuned_pred.csv") if r["arm"] == "krr_res"]
rows = []
for c in CFG:
    ch = by_seed(E, Q, "isomer_mae", c); el = by_seed(G, "elem", "isomer_mae", c); lq = by_seed(G, "lenq", "isomer_mae", c)
    if not el: continue
    rc = by_seed(E, Q, "isomer_rho", c); re_ = by_seed(G, "elem", "isomer_rho", c); rl = by_seed(G, "lenq", "isomer_rho", c)
    de, pe, n = paired(ch, el); dl, pl, _ = paired(ch, lq)
    rows.append(dict(config=c, n=n, mae_chem=mean(ch), mae_elem=mean(el), d_elem=pct(de), p_elem=fp(pe), mae_lenq=mean(lq), d_lenq=pct(dl), p_lenq=fp(pl),
                     rho_chem=mean(rc), rho_elem=mean(re_), rho_lenq=mean(rl)))
T["T22"] = rows
P("## Supplementary Table 22 | Within-group metrics of the alternative groupings (circuit vs grouping; negative favours the full vocabulary)\n")
P("| Config | n | within-group MAE, full vocabulary | element pair only | Δ (%) | p | length quantile only | Δ (%) | p | ρ, full | ρ, element pair | ρ, length quantile |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows: P(f"| {r['config']} | {r['n']} | {r['mae_chem']} | {r['mae_elem']} | {r['d_elem']} | {r['p_elem']} | {r['mae_lenq']} | {r['d_lenq']} | {r['p_lenq']} | {r['rho_chem']} | {r['rho_elem']} | {r['rho_lenq']} |")
P("")


# ------------------------------------------------------------------ top-1 by formula
def top1(pred_rows, arms, strata=None):
    cells = None
    for a in arms:
        ca = {(r["config"], r["seed"]) for r in pred_rows if r["arm"] == a}
        cells = ca if cells is None else cells & ca
    byg = collections.defaultdict(list)
    for r in pred_rows:
        if r["arm"] in arms and (r["config"], r["seed"]) in cells and r["in_isomer_grp"] in ("1", "True", "true"):
            byg[(r["config"], r["seed"], r["formula"], r["arm"])].append(r)
    hit = {a: collections.defaultdict(list) for a in arms}; chance = collections.defaultdict(list); sizes = {}
    for (c, s, fo, a), mem in byg.items():
        if len(mem) < 2: continue
        if strata and not (strata[0] <= len(mem) <= strata[1]): continue
        y = np.array([f(r["y_true"]) for r in mem]); p = np.array([f(r["pred"]) for r in mem])
        best = int(np.argmax(y)); top = p == p.max()
        hit[a][fo].append(float(top[best]) / top.sum())
        if a == arms[0]: chance[fo].append(1 / len(mem))
    forms = sorted(set.intersection(*[set(hit[a]) for a in arms]))
    rate = {a: 100 * np.mean([np.mean(hit[a][fo]) for fo in forms]) for a in arms}
    rate["chance"] = 100 * np.mean([np.mean(chance[fo]) for fo in forms])
    rate["n_formulas"] = len(forms); rate["n_groups"] = sum(len(hit[arms[0]][fo]) for fo in forms); rate["n_cells"] = len(cells)
    return rate, hit, forms


def paired_formula(hit, a, b, forms, nboot=5000, seed=0):
    d = np.array([np.mean(hit[a][fo]) - np.mean(hit[b][fo]) for fo in forms]) * 100
    rng = np.random.default_rng(seed)
    bs = [rng.choice(d, len(d)).mean() for _ in range(nboot)]
    p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), p, int((d > 0).sum()), int((d < 0).sum())


def top1_block(title, pred_rows, arms, labels):
    rate, hit, forms = top1(pred_rows, arms)
    P(f"### {title}\n")
    P(f"(config, seed) cells shared by all arms: {rate['n_cells']}; groups {rate['n_groups']}; formulas {rate['n_formulas']}; chance {rate['chance']:.1f} %.\n")
    P("| Arm | top-1 (%) | vs " + labels[0] + " (pp) | 95 % CI | Wilcoxon p | formulas for / against |"); P("|---|---|---|---|---|---|")
    out = {}
    for a, lab in zip(arms, labels):
        if a == arms[0]:
            P(f"| {lab} | {rate[a]:.1f} | — | — | — | — |"); out[a] = dict(rate=rate[a]); continue
        m, lo, hi, p, nf, na = paired_formula(hit, arms[0], a, forms)
        P(f"| {lab} | {rate[a]:.1f} | {m:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {fp(p)} | {nf} / {na} |")
        out[a] = dict(rate=rate[a], diff=m, lo=lo, hi=hi, p=p, nfor=nf, nagainst=na)
    P("")
    # strata
    P("| Members | formulas | groups | chance (%) | " + " | ".join(labels) + " | " + " | ".join(f"{labels[0]} − {l} (pp) [CI]" for l in labels[1:]) + " |")
    P("|---|---|---|---|" + "---|" * (2 * len(labels) - 1))
    st = {}
    for lo_, hi_, name in ((2, 3, "2–3"), (4, 7, "4–7"), (8, 10**6, "8 or more"), (2, 10**6, "All")):
        r_, h_, f_ = top1(pred_rows, arms, (lo_, hi_))
        cells = [f"{r_[a]:.1f}" for a in arms]
        diffs = []
        for a in arms[1:]:
            m, l, h, p, _, _ = paired_formula(h_, arms[0], a, f_)
            diffs.append(f"{m:+.1f} [{l:+.1f}, {h:+.1f}]")
        P(f"| {name} | {r_['n_formulas']} | {r_['n_groups']} | {r_['chance']:.1f} | " + " | ".join(cells) + " | " + " | ".join(diffs) + " |")
        st[name] = dict(formulas=r_["n_formulas"], groups=r_["n_groups"], chance=r_["chance"], **{a: r_[a] for a in arms})
    P("")
    return dict(overall=out, strata=st, n_cells=rate["n_cells"], n_groups=rate["n_groups"], n_formulas=rate["n_formulas"], chance=rate["chance"])


P("## Top-1 selection of the most stable isomer, aggregated to the formula\n")
H4c = [r for r in H4 if r["arm"] in ("circuit", "krr_res", "composition")]
T["top1_published_seeds"] = top1_block("Published seed set (H4_stratified.csv: 5 seeds per configuration)", H4c, ["circuit", "krr_res", "composition"], ["MGQC-BT", "KRR-res", "Composition"])
T["top1_groupings"] = top1_block("Alternative groupings, cells shared with the published isomer runs", GP + H4c, ["circuit", "elem", "lenq", "krr_res"], ["MGQC-BT", "Element pair only", "Length quantile only", "KRR-res"])
if GC:
    allp = [dict(r, arm="circuit") for r in GC] + KP
    T["top1_all_seeds"] = top1_block("All seeds (20 per configuration, 10 for A2, 40 for B5): chemical grouping vs KRR-res", allp, ["circuit", "krr_res"], ["MGQC-BT", "KRR-res"])
    T["top1_all_seeds_groupings"] = top1_block("All seeds: the four groupings", allp + GP, ["circuit", "elem", "lenq", "krr_res"], ["MGQC-BT", "Element pair only", "Length quantile only", "KRR-res"])

json.dump(T, open(OUT, "w"), indent=1, ensure_ascii=False)
print("\n".join(md))
print(f"\n[wrote {OUT}]", file=sys.stderr)
