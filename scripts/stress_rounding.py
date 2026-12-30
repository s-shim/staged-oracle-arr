import argparse, numpy as np
from arr_quantum_inspired import (init_centroid, perturb, greedy_round, build_adjacency_pairs)
from bwr10x10_geometry_heuristic import (VAR_CELLS, VAR_ALLOWED, N_TYPES, build_grid_heuristic)
from bwr10x10_geometry_heuristic import WATER_MASK
from bwr10x10_surrogate import pattern_to_grids, average_enrichment

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
rng = np.random.default_rng(a.seed)
pairs = build_adjacency_pairs(VAR_CELLS, WATER_MASK, 10)
c = init_centroid(VAR_ALLOWED, N_TYPES)
bad_onehot = bad_adj = 0; Es = []; Gs = []
for _ in range(a.n):
    mode = "mult" if rng.random() < 0.5 else "add"
    t = greedy_round(perturb(c, VAR_ALLOWED, rng, mode), VAR_ALLOWED, pairs)
    if len(t) != len(VAR_ALLOWED) or any(k not in VAR_ALLOWED[i] for i, k in enumerate(t)):
        bad_onehot += 1; continue
    grid = build_grid_heuristic(t)
    enrich, gad, water = pattern_to_grids(grid)
    g = (gad > 0) & ~water
    adj = (g[:-1, :] & g[1:, :]).any() or (g[:, :-1] & g[:, 1:]).any()
    bad_adj += int(adj)
    Es.append(average_enrichment(enrich, water)); Gs.append(int(g.sum()))
print(f"N={a.n}  one-hot/allowed violations={bad_onehot}  GAD-adjacency violations={bad_adj}")
Es = np.array(Es); Gs = np.array(Gs)
print(f"E range {Es.min():.3f}-{Es.max():.3f}, N_GAD range {Gs.min()}-{Gs.max()} (counted, not enforced)")
