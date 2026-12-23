#!/usr/bin/env python3
"""
=============================================================================
E2 -- learnable-type-weight classical equivalents
=============================================================================
G2c passed condition (4): shuffling the bond-type labels destroys the gain
(B5 0.438 -> 0.675 at identical parameter count).  So the model is using
chemistry carried by the type labels.  The next question a referee asks is
the only one that matters:

                        why does that have to be a circuit?

Every classical reference so far uses FIXED features -- Coulomb-matrix
eigenvalues, CL eigenvalues, cos of them.  None of them can learn a per-bond-
type weight.  If the circuit's advantage comes from learned per-type
couplings, the honest classical equivalent is a classical model with the same
learnable per-type weights.  Three of them, in increasing fairness:

C1  transplant.  Freeze the alpha_tau the CIRCUIT learned, put them on a
    classical weighted Laplacian, take its spectrum, and fit a kernel ridge.
    Cheap, and informative either way: if it works, the chemistry the circuit
    found transfers out of the circuit; if it does not, alpha_tau only means
    something inside the evolution.

C2  matched classical, end to end.  Learn alpha_tau inside the classical
    model, by backprop through eigvalsh, with the same optimiser, epochs,
    splits and seeds, and the same alternating closed-form ridge head the
    circuit trainer uses.

    Note on the jitter: the protocol suggests adding 1e-6 * I to
    stabilise the eigenvalue gradient.  A multiple of the identity shifts
    every eigenvalue equally and does NOT lift a degeneracy, which is what
    makes d lambda / d W blow up.  A small NON-uniform diagonal does, so that
    is what is used here, together with gradient-norm clipping and a
    non-finite-gradient guard.

C3  matched classical message passing -- the fairest comparison.  Three rounds
    of neighbourhood aggregation over the same learnable type-weighted edges,
    with the parameter budget matched to the circuit's (~110) by choosing the
    hidden width.  Same inductive bias, no Hilbert space.

Reading the outcome
    circuit beats C2 and C3   the circuit is a better function class -> strong
    tie                       same bias, same accuracy, 1/1000 the parameters
                              -> the claim is efficiency, and must be written
                                 that way, not as "we are more accurate"
    classical wins            the circuit is an unnecessary detour -> the
                              contribution is the design principle plus a
                              controlled negative result
=============================================================================
"""
import argparse, csv, os, sys, time
from collections import defaultdict
import numpy as np

from .. import core as C


# =============================================================================
# shared pieces
# =============================================================================

def bond_arrays(ds, nq, shuffled=False):
    """Per-molecule (i, j, J, type_id) as flat arrays, for fast rebuilds."""
    out = []
    tsel = 4 if shuffled else 3
    for rec in ds.bonds:
        if rec:
            i = np.array([b[0] for b in rec]); j = np.array([b[1] for b in rec])
            J = np.array([b[2] for b in rec], float)
            t = np.array([b[tsel] for b in rec])
        else:
            i = j = t = np.zeros(0, dtype=int); J = np.zeros(0)
        out.append((i, j, J, t))
    return out


def ridge_head(F, y, alpha=1.0):
    """The same closed-form standardised ridge the circuit readout uses."""
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Fs = (F - mu) / sd
    A = np.column_stack([Fs, np.ones(len(Fs))])
    reg = alpha * np.eye(A.shape[1]); reg[-1, -1] = 0.0
    sol = np.linalg.solve(A.T @ A + reg, A.T @ y)
    return sol[:-1], float(sol[-1]), mu, sd


def apply_head(F, w, b, mu, sd):
    return ((F - mu) / sd) @ w + b


def score(ds, pred_norm_te, name, config, seed, n_params, extra=None):
    from sklearn.metrics import mean_absolute_error, r2_score
    te = ds.test_idx
    pred = ds.y_comp[te] + pred_norm_te * ds.res_std + ds.res_mean
    r = dict(config=config, seed=seed, arm=name, n_params=int(n_params),
             n_train=len(ds.train_idx), n_test=len(te),
             mae=float(mean_absolute_error(ds.y_raw[te], pred)),
             r2=float(r2_score(ds.y_raw[te], pred)))
    r.update(C.isomer_metrics(ds, te, pred))
    if extra:
        r.update(extra)
    return r


# =============================================================================
# C1 -- transplant the circuit's learned couplings into a classical spectrum
# =============================================================================

def c1_transplant(ds, config, seed, nq, alpha_by_type, weight="J"):
    """Freeze alpha_tau, build a classical weighted graph, use its spectrum.

    weight="J"       edge = alpha_tau * J_ij, the circuit's own coupling
                     (Z_i Z_j / (Z_i + Z_j) / sqrt(n_bonds)) -- the faithful
                     transplant of what the circuit actually learned.
    weight="coulomb" edge = alpha_tau * Z_i Z_j / (d_ij + 0.1), the form named
                     in the protocol.
    """
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV
    from sklearn.preprocessing import StandardScaler

    ba = bond_arrays(ds, nq)
    F = np.zeros((len(ds.mols), nq))
    for m, (i, j, J, t) in enumerate(ba):
        n = int(ds.n_active[m])
        if n == 0:
            continue
        W = np.zeros((n, n))
        mol = ds.mols[m]
        for k in range(len(i)):
            if i[k] >= n or j[k] >= n:
                continue
            a = alpha_by_type.get(int(t[k]), 0.0)
            if weight == "coulomb":
                Z = mol["Z"]
                e = a * Z[i[k]] * Z[j[k]] / (mol["dist"][i[k], j[k]] + 0.1)
            else:
                e = a * J[k]
            W[i[k], j[k]] = W[j[k], i[k]] = e
        L = np.diag(W.sum(1)) - W
        lam = np.sort(np.linalg.eigvalsh(L))
        F[m, :min(n, nq)] = lam[:nq]

    tr, te = ds.train_idx, ds.test_idx
    sc = StandardScaler().fit(F[tr])
    grid = {"alpha": [1e-3, 1e-2, 1e-1, 1.0], "gamma": [1e-3, 1e-2, 5e-2, 1e-1, 1.0]}
    gs = GridSearchCV(KernelRidge(kernel="rbf"), grid, cv=5,
                      scoring="neg_mean_absolute_error")
    gs.fit(sc.transform(F[tr]), ds.y_target[tr])
    pz = gs.predict(sc.transform(F[te]))
    return score(ds, pz, f"C1_transplant_{weight}", config, seed,
                 len(alpha_by_type) + len(tr))


# =============================================================================
# C2 -- learn alpha_tau classically, through eigvalsh
# =============================================================================

def c2_end_to_end(ds, config, seed, nq, epochs=100, lr=0.05, alpha_init=0.1,
                  shuffled=False, jitter=1e-6, clip=5.0):
    import torch
    torch.manual_seed(seed)
    ba = bond_arrays(ds, nq, shuffled)
    n_types = ds.n_types
    alpha = torch.full((n_types,), float(alpha_init), requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=lr)
    tr, te = ds.train_idx, ds.test_idx
    y_tr = ds.y_target[tr]

    # A multiple of the identity would shift every eigenvalue equally and lift
    # no degeneracy; a non-uniform diagonal does, which is what keeps
    # d lambda / d W finite when two eigenvalues collide.
    def feats(idx):
        rows = []
        for m in idx:
            i, j, J, t = ba[m]
            n = int(ds.n_active[m])
            if n == 0:
                rows.append(torch.zeros(nq)); continue
            W = torch.zeros((n, n), dtype=torch.float64)
            for k in range(len(i)):
                if i[k] >= n or j[k] >= n:
                    continue
                e = alpha[int(t[k])].double() * float(J[k])
                W[i[k], j[k]] = e
                W[j[k], i[k]] = e
            L = torch.diag(W.sum(1)) - W
            L = L + torch.diag(torch.arange(1, n + 1, dtype=torch.float64) * jitter)
            lam = torch.linalg.eigvalsh(L)
            pad = torch.zeros(nq, dtype=torch.float64)
            pad[:min(n, nq)] = lam[:nq]
            rows.append(pad)
        return torch.stack(rows)

    loss_first = loss_last = np.nan
    for ep in range(epochs):
        Ftr = feats(tr)
        Fn = Ftr.detach().numpy()
        w, b, mu, sd = ridge_head(Fn, y_tr)
        pred = apply_head(Ftr, torch.tensor(w), float(b),
                          torch.tensor(mu), torch.tensor(sd))
        loss = ((pred - torch.tensor(y_tr)) ** 2).mean()
        if ep == 0:
            loss_first = float(loss)
        loss_last = float(loss)
        opt.zero_grad()
        loss.backward()
        if alpha.grad is not None and torch.isfinite(alpha.grad).all():
            torch.nn.utils.clip_grad_norm_([alpha], clip)
            opt.step()

    with torch.no_grad():
        Ftr = feats(tr).numpy(); Fte = feats(te).numpy()
    w, b, mu, sd = ridge_head(Ftr, y_tr)
    pz = apply_head(Fte, w, b, mu, sd)
    name = "C2_shuffled" if shuffled else "C2_end2end"
    return score(ds, pz, name, config, seed, n_types + nq + 1,
                 dict(loss_first=loss_first, loss_last=loss_last,
                      alpha_mean=float(alpha.mean()),
                      alpha_std=float(alpha.std()))), \
        {t: float(alpha[t]) for t in range(n_types)}


# =============================================================================
# C3 -- parameter-matched classical message passing
# =============================================================================

def width_for_budget(budget, count_fn):
    """Largest hidden width whose parameter count still fits the budget.

    `count_fn(d)` must return the model's exact parameter count at width d, so
    that "parameter matched" means matched and not approximately matched --
    otherwise the comparison invites the reply that the classical model simply
    had more capacity."""
    d = 1
    while count_fn(d + 1) <= budget:
        d += 1
    return max(d, 1)


def c3_message_passing(ds, config, seed, nq, budget=110, rounds=3, epochs=100,
                       lr=0.05, alpha_init=0.1, shuffled=False,
                       node_feat="atom", return_pred=False):
    """node_feat decides what each node starts with, which is the one place the
    circuit and a classical message-passing model are NOT automatically
    comparable:

      atom   a learned embedding of the atomic number.  This is what the
             protocol specifies, and it is MORE than the circuit gets:
             the circuit never sees an atom-resolved identity.
      eig    node q starts from the q-th CL eigenvalue -- exactly the circuit's
             Layer A.  Node q therefore means "eigenmode q" while the edges
             mean "atom q", the same mismatch the G1 diagnosis found.
      diag   node q starts from the CL diagonal of atom q, an atom-local
             quantity on an atom-indexed node.

    Running all three separates "quantum vs classical" from "the circuit's
    encoding choice", which are otherwise confounded.
    """
    import torch
    torch.manual_seed(seed)
    ba = bond_arrays(ds, nq, shuffled)
    elements = sorted({int(z) for m in ds.mols for z in m["Z"]})
    ei = {e: k for k, e in enumerate(elements)}
    n_types, n_elem = ds.n_types, len(elements)
    # embedding path: n_types + n_elem*d (embedding) + d + 1 (ridge head)
    # lift path:      n_types + 2d (Linear(1,d)) + d + 1 (ridge head)
    if node_feat == "atom":
        d = width_for_budget(budget, lambda k: n_types + n_elem * k + k + 1)
    else:
        d = width_for_budget(budget, lambda k: n_types + 3 * k + 1)

    alpha = torch.full((n_types,), float(alpha_init), requires_grad=True)

    if node_feat == "atom":
        emb = torch.nn.Embedding(n_elem, d)
        torch.nn.init.normal_(emb.weight, std=0.3)
        params = list(emb.parameters()) + [alpha]
        n_params = n_types + n_elem * d + d + 1
        zi = [torch.tensor([ei[int(z)] for z in m["Z"][:int(ds.n_active[k])]],
                           dtype=torch.long)
              for k, m in enumerate(ds.mols)]

        def node0(m):
            return emb(zi[m])
    else:
        # A scalar per node, lifted to width d by a learned affine map.  The
        # scalar is whatever the circuit itself puts on that wire.
        lift = torch.nn.Linear(1, d)
        params = list(lift.parameters()) + [alpha]
        n_params = n_types + 2 * d + d + 1
        src = ds.ang if node_feat == "eig" else None
        if node_feat == "diag":
            dg = np.zeros((len(ds.mols), nq))
            for k, m in enumerate(ds.mols):
                e = np.asarray(m["W_coulomb"], float).sum(1)
                dg[k, :min(len(e), nq)] = e[:nq]
            src = np.pi * dg / (np.max(np.abs(dg[ds.train_idx])) + 1e-10)
        src_t = torch.tensor(src, dtype=torch.float32)

        def node0(m):
            n = int(ds.n_active[m])
            return lift(src_t[m, :n].unsqueeze(-1))

    opt = torch.optim.Adam(params, lr=lr)

    def feats(idx):
        rows = []
        for m in idx:
            i, j, J, t = ba[m]
            n = int(ds.n_active[m])
            if n == 0:
                rows.append(torch.zeros(d)); continue
            A = torch.zeros((n, n))
            for k in range(len(i)):
                if i[k] >= n or j[k] >= n:
                    continue
                e = alpha[int(t[k])] * float(J[k])
                A[i[k], j[k]] = e
                A[j[k], i[k]] = e
            h = node0(m)
            for _r in range(rounds):
                h = torch.tanh(h + A @ h)
            rows.append(h.mean(0))
        return torch.stack(rows)

    tr, te = ds.train_idx, ds.test_idx
    y_tr = ds.y_target[tr]
    loss_first = loss_last = np.nan
    for ep in range(epochs):
        Ftr = feats(tr)
        w, b, mu, sd = ridge_head(Ftr.detach().numpy(), y_tr)
        pred = apply_head(Ftr, torch.tensor(w, dtype=torch.float32), float(b),
                          torch.tensor(mu, dtype=torch.float32),
                          torch.tensor(sd, dtype=torch.float32))
        loss = ((pred - torch.tensor(y_tr, dtype=torch.float32)) ** 2).mean()
        if ep == 0:
            loss_first = float(loss)
        loss_last = float(loss)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

    with torch.no_grad():
        Ftr = feats(tr).numpy(); Fte = feats(te).numpy()
    w, b, mu, sd = ridge_head(Ftr, y_tr)
    pz = apply_head(Fte, w, b, mu, sd)
    tag = {"atom": "msgpass", "eig": "eigfeat", "diag": "diagfeat"}[node_feat]
    name = f"C3_{tag}_shuffled" if shuffled else f"C3_{tag}"
    row = score(ds, pz, name, config, seed, n_params,
                dict(hidden_width=d, node_feat=node_feat,
                     loss_first=loss_first, loss_last=loss_last))
    if return_pred:
        # R8 needs the per-molecule prediction in eV, on the same test rows and
        # in the same units as the circuit's -- exactly what `score` inverts.
        return row, ds.y_comp[ds.test_idx] + pz * ds.res_std + ds.res_mean
    return row


# =============================================================================
# driver
# =============================================================================

def load_learned_alpha(path, config, seed, arm="zz_bytype_r3"):
    if not os.path.exists(path):
        return None
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if (r["config"] == config and int(r["seed"]) == seed
                    and r["arm"] == arm):
                out[int(r["type_id"])] = float(r["alpha_learned"])
    return out or None


def job(config, seed, epochs, split, rounds, budget, alpha_csv, arm,
        tft=False):
    nq = C.qubits_for(config)
    # The circuit and its classical equivalent must share the vocabulary rule;
    # tightening only one side would make condition (6) unfair.
    arch = C.Arch(n_qubits=nq, n_rounds=rounds, epochs=0, train_var=False,
                  canonical_order=True, types_from_train=tft)
    ds = C.Dataset(config, arch, split, seed)
    rows, alphas = [], []
    t0 = time.time()

    learned = load_learned_alpha(alpha_csv, config, seed, arm)
    if learned:
        for wt in ("J", "coulomb"):
            rows.append(c1_transplant(ds, config, seed, nq, learned, wt))

    r, a_learned = c2_end_to_end(ds, config, seed, nq, epochs=epochs)
    rows.append(r)
    for t, v in a_learned.items():
        # With a training-set vocabulary there is one extra slot at the end --
        # the fallback bucket for bond types unseen in training.  It has no key
        # and no training bonds, so it is labelled rather than indexed.
        if t < len(ds.type_keys):
            key = ds.type_keys[t]
            label, nb = C.type_label(key), ds.type_count[key]
        else:
            label, nb = "OTHER", 0
        alphas.append(dict(config=config, seed=seed, model="C2",
                           type_id=t, type=label, n_bonds=nb,
                           alpha_learned=v))
    rows.append(c2_end_to_end(ds, config, seed, nq, epochs=epochs,
                              shuffled=True)[0])
    for nf in ("atom", "eig", "diag"):
        rows.append(c3_message_passing(ds, config, seed, nq, budget, rounds,
                                       epochs, node_feat=nf))
    rows.append(c3_message_passing(ds, config, seed, nq, budget, rounds, epochs,
                                   shuffled=True, node_feat="atom"))

    for r in rows:
        r["time_s"] = round(time.time() - t0, 1)
        print(f"    {config} s{seed} {r['arm']:22s} MAE {r['mae']:.3f}  "
              f"iso {r['isomer_mae']:.3f}  np {r['n_params']}", flush=True)
    return [("row", r) for r in rows] + [("alpha", a) for a in alphas]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="B5,B3")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--budget", type=int, default=110,
                   help="parameter budget C3 must not exceed")
    p.add_argument("--alpha-csv", default=os.path.join(C.RESULTS,
                                                       "E1_alpha_learned.csv"))
    p.add_argument("--alpha-arm", default="zz_bytype_r3")
    p.add_argument("--split", default="molecule")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--tag", default="")
    p.add_argument("--types-from-train", action="store_true",
                   help="build the bond-type vocabulary from the training "
                        "molecules only (removes the support leak)")
    p.add_argument("--out", default=C.RESULTS)
    a = p.parse_args(argv)

    configs = a.configs.split(",")
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    args = [(c, s, a.epochs, a.split, a.rounds, a.budget, a.alpha_csv,
             a.alpha_arm, a.types_from_train)
            for c in configs for s in seeds]

    print("=" * 78)
    print(f"  E2 -- learnable-type-weight classical equivalents")
    print(f"  configs {configs}   seeds {len(seeds)}   budget {a.budget} params")
    print("=" * 78)
    tagged = C.parallel_jobs(job, args, a.jobs, desc="E2")
    rows = [r for k, r in tagged if k == "row"]
    alph = [r for k, r in tagged if k == "alpha"]
    C.write_csv(os.path.join(a.out, f"E2_classical_equivalent{a.tag}.csv"), rows,
                ["config", "seed", "arm", "n_params", "hidden_width",
                 "n_train", "n_test", "mae", "r2", "isomer_mae",
                 "isomer_mae_tr", "isomer_rho", "n_isomer_groups",
                 "loss_first", "loss_last", "alpha_mean", "alpha_std", "time_s"])
    C.write_csv(os.path.join(a.out, f"E2_alpha_classical{a.tag}.csv"), alph)

    by = defaultdict(list)
    for r in rows:
        by[(r["config"], r["arm"])].append(r["mae"])
    print("\n" + "=" * 78)
    print("  E2 -- classical equivalents")
    print("=" * 78)
    for c in configs:
        print(f"\n  [{c}]  {'arm':<24}{'MAE':>18}{'n_params':>10}")
        for k in sorted(by, key=lambda k: np.mean(by[k])):
            if k[0] != c:
                continue
            v = np.array(by[k])
            npar = [r["n_params"] for r in rows
                    if r["config"] == c and r["arm"] == k[1]]
            print(f"  {'':<6}{k[1]:<24}{v.mean():>10.3f} +-{v.std():<6.3f}"
                  f"{int(np.mean(npar)):>10}")
        print(f"\n  {'':<6}{'condition (4) for the classical models':<44}")
        for base, sh in (("C2_end2end", "C2_shuffled"),
                         ("C3_msgpass", "C3_msgpass_shuffled")):
            A, B = by.get((c, base), []), by.get((c, sh), [])
            if A and B:
                st = C.paired_test(A, B)
                ok = st["p"] == st["p"] and st["p"] < 0.05 and st["rel"] < 0
                print(f"  {'':<6}{base + ' vs ' + sh:<34}{st['rel']:>+8.1%}"
                      f"{st['wins']:>5}/{st['n']}{st['p']:>9.4f}"
                      f"  -> {'uses chemistry' if ok else 'does not'}")
    print("\n  Join against the circuit with E1_sevenconfig.csv "
          "(same configs, splits and seeds).")


if __name__ == "__main__":
    main()
