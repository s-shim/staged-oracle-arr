"""Recompute the numbers of the 'Diagnostics' section from every stored oracle call.
Usage (repo root):  python3 scripts/diag_recompute.py .
Uses all call JSONs that hold a pattern and real_PPF, one row per distinct pattern.
Features come from the pattern only (what a cheap predictor could see before the oracle):
per-cell enrichment and GAD indicator on the 10x10 grid.  Ridge in closed form, lambda chosen
by leave-one-out inside each training set (nested), numpy only."""
import json, glob, os, sys
import numpy as np
root = sys.argv[1]
rows, seen = [], set()
for f in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if not isinstance(d, dict) or "pattern" not in d or d.get("real_PPF") is None:
        continue
    key = json.dumps(d["pattern"])
    if key in seen:
        continue
    seen.add(key)
    parts = os.path.relpath(f, root).split(os.sep)
    rows.append((d, "/".join(parts[:2])))
n = len(rows)
def feats(pat):
    e = np.zeros((10, 10)); g = np.zeros((10, 10))
    for i in range(10):
        for j in range(10):
            c = pat[i][j]
            if c[0] != "WATER":
                e[i, j] = c[1]
                g[i, j] = 1.0 if c[0] == "GAD" else 0.0
    return np.concatenate([e.ravel(), g.ravel()])
X = np.array([feats(d["pattern"]) for d, _ in rows])
ppf = np.array([d["real_PPF"] for d, _ in rows], float)
kinf = np.array([np.nan if d.get("real_k_inf_max") is None else d["real_k_inf_max"] for d, _ in rows], float)
E = np.array([np.mean([c[1] for r in d["pattern"] for c in r if c[0] != "WATER"]) for d, _ in rows], float); NG = np.array([sum(1 for r in d["pattern"] for c in r if c[0] == "GAD") for d, _ in rows], float)
grp = np.array([g for _, g in rows])
print(f"distinct patterns with real_PPF: {n}; runs/seeds: {len(set(grp))}")
print(f"PPF range {ppf.min():.4f}-{ppf.max():.4f}, std {ppf.std():.4f}; below 1.4: {(ppf < 1.4).sum()}")
ok = (~np.isnan(kinf)) & np.array([not d.get("aborted") and len(d.get("k_inf_steps") or []) == 11 for d, _ in rows])
print(f"k_inf_max available for {ok.sum()}: range {kinf[ok].min():.4f}-{kinf[ok].max():.4f}, std {kinf[ok].std():.4f}")
def prep(Xtr, Xte):
    m = Xtr.mean(0); s = Xtr.std(0); keep = s > 1e-12
    return (Xtr[:, keep] - m[keep]) / s[keep], (Xte[:, keep] - m[keep]) / s[keep]
LAMS = 10.0 ** np.arange(-1, 4.5, 0.5)
def fit_predict(Xtr, ytr, Xte):
    A, B = prep(Xtr, Xte); ym = ytr.mean(); y = ytr - ym
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    Uty = U.T @ y; best = None
    for lam in LAMS:
        f = S**2 / (S**2 + lam)
        h = (U**2) @ f
        res = y - U @ (f * Uty)
        loo = np.mean((res / (1 - h)) ** 2)
        if best is None or loo < best[0]:
            best = (loo, lam)
    lam = best[1]
    w = Vt.T @ ((S / (S**2 + lam)) * Uty)
    return B @ w + ym
def loo_rmse(X, y):
    p = np.array([fit_predict(np.delete(X, i, 0), np.delete(y, i), X[i:i+1])[0] for i in range(len(y))])
    b = np.array([np.delete(y, i).mean() for i in range(len(y))])
    return p, np.sqrt(np.mean((p - y) ** 2)), np.sqrt(np.mean((b - y) ** 2))
def group_rmse(X, y, g):
    p = np.zeros(len(y))
    for k in set(g):
        te = g == k
        p[te] = fit_predict(X[~te], y[~te], X[te])
    b = np.array([y[g != k].mean() for k in g])
    return p, np.sqrt(np.mean((p - y) ** 2)), np.sqrt(np.mean((b - y) ** 2))
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]
if n >= 20:
    p, r, rb = loo_rmse(X, ppf)
    print(f"PPF ridge: LOO RMSE {r:.4f} (mean-only baseline {rb:.4f}), Spearman {spearman(p, ppf):.2f}")
    if len(set(grp)) >= 3:
        p, r, rb = group_rmse(X, ppf, grp)
        print(f"PPF ridge: leave-one-run-out RMSE {r:.4f} (baseline {rb:.4f}), Spearman {spearman(p, ppf):.2f}")
    Xk, kk = X[ok], kinf[ok]
    if ok.sum() >= 20:
        p, r, rb = loo_rmse(Xk, kk)
        print(f"k_inf ridge: LOO RMSE {r:.5f} (baseline {rb:.5f}), Spearman {spearman(p, kk):.2f}")
        print(f"k_inf vs E: r={np.corrcoef(E[ok], kk)[0,1]:.2f}; vs N_GAD: r={np.corrcoef(NG[ok], kk)[0,1]:.2f}")
print("--- completed runs only ---")
kk2 = kinf[ok]
print(f"n={ok.sum()}, k_inf range {kk2.min():.4f}-{kk2.max():.4f}, mean {kk2.mean():.4f}, std {kk2.std():.5f}")
print(f"share with k_inf <= 1.12: {(kk2 <= 1.12).mean():.2f}; distance of mean to 1.12: {1.12 - kk2.mean():.4f}")
print(f"distinct run groups among them: {len(set(grp[ok]))}")
if len(set(grp[ok])) >= 3:
    p2, r2, rb2 = group_rmse(X[ok], kk2, grp[ok])
    print(f"k_inf ridge: leave-one-run-out RMSE {r2:.5f} (baseline {rb2:.5f}), Spearman {spearman(p2, kk2):.2f}")
