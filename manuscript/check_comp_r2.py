#!/usr/bin/env python3
"""Held-out R^2 of the composition model (linear in element counts, fitted on the
training split) for eAT, HLgap and DIP, on the circuit's own splits.  Written to
check Supplementary Table 4, whose gap/dipole rows came from the training-mean
predictor of the residual=0 run, not from the composition model."""
import sys, os, json, numpy as np
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mgqc import core as C
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
CFG = ["A1", "A2", "B1", "B2", "B3", "B4", "B5"]
SEEDS = {"A2": 10, "B5": 40}
out = {}
for cfg in CFG:
    mols = C.load_config(cfg)
    elements = sorted({int(z) for m in mols for z in m["Z"]}); ei = {e: i for i, e in enumerate(elements)}
    X = np.zeros((len(mols), len(elements)))
    for i, m in enumerate(mols):
        for z, c in Counter(int(z) for z in m["Z"]).items(): X[i, ei[z]] = c
    for t in ("eAT", "HLgap", "DIP"):
        y = np.array([C.target_value(m, t) for m in mols]); r2s = []; r2mean = []
        for s in range(42, 42 + (SEEDS.get(cfg, 20) if t == "eAT" else (10 if cfg == "A2" else 20))):
            tr, te = C.make_split(mols, "molecule", s)
            lr = LinearRegression().fit(X[tr], y[tr])
            r2s.append(r2_score(y[te], lr.predict(X[te])))
            r2mean.append(r2_score(y[te], np.full(len(te), y[tr].mean())))
        out[(cfg, t)] = (float(np.mean(r2s)), float(np.mean(r2mean)))
        print(f"{cfg} {t:6s} composition R2 {np.mean(r2s):+.3f}   training-mean R2 {np.mean(r2mean):+.3f}  (n={len(r2s)})")
os.makedirs(os.path.join(os.path.dirname(__file__), "output"), exist_ok=True)
json.dump({f"{k[0]}|{k[1]}": v for k, v in out.items()}, open(os.path.join(os.path.dirname(__file__), "output", "comp_r2.json"), "w"), indent=1)
