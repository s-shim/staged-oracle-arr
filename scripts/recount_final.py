import json, glob, sys, os
BURN = [0.0, 2000.0, 10000.0, 15000.0, 20000.0, 25000.0, 30000.0, 35000.0, 40000.0, 42500.0, 45000.0]
SP, THR = 29.436, 0.95
root = sys.argv[1]
def recount(pat):
    cells = [(i, j, pat[i][j]) for i in range(10) for j in range(10)]
    rods = [c for c in cells if c[2][0] != "WATER"]
    E = sum(c[2][1] for c in rods) / len(rods)
    gad = {(i, j) for i, j, c in rods if c[0] == "GAD"}
    adj = sum(1 for (i, j) in gad for (a, b) in ((i + 1, j), (i, j + 1)) if (a, b) in gad)
    sym = all(pat[i][j] == pat[j][i] for i in range(10) for j in range(10))
    return len(rods), E, len(gad), adj, sym
def cl(k):
    p = max(range(len(k)), key=lambda t: k[t])
    for t in range(p + 1, len(k)):
        if k[t] <= THR:
            x = BURN[t-1] + (k[t-1] - THR) / (k[t-1] - k[t]) * (BURN[t] - BURN[t-1])
            return x / SP
    return None
print(f"{'seed':>4} {'rods':>4} {'E':>9} {'dE':>8} {'Ngad':>4} {'adj':>3} {'sym':>5} {'kmax':>9} {'dk':>8} {'PPFbol':>8} {'CL':>9} {'dCL':>8}")
for sd in sorted(glob.glob(os.path.join(root, "seed_*"))):
    inc = json.load(open(os.path.join(sd, "hybrid_patterns", "incumbent_latest.json")))
    match = None
    for f in sorted(glob.glob(os.path.join(sd, "hybrid_patterns", "call_*.json"))):
        c = json.load(open(f))
        if c.get("pattern") == inc["pattern"] and c.get("real_CL_proxy") == inc["real_CL_proxy"]:
            match = c; break
    nr, E, ng, adj, sym = recount(inc["pattern"])
    s = sd.split("seed_")[-1]
    if match is None:
        print(f"{s:>4} no call file with the incumbent's pattern and CL"); continue
    k = match["k_inf_steps"]; assert len(k) == len(BURN), len(k)
    ppf = max(v for r in match["pin_power_map_bol"] for v in r if v is not None)
    c = cl(k)
    print(f"{s:>4} {nr:>4} {E:9.5f} {E-inc['E']:8.1e} {ng:>4} {adj:>3} {str(sym):>5} {max(k):9.6f} {max(k)-inc['real_k_inf_max']:8.1e} {ppf:8.5f} {c:9.3f} {c-inc['real_CL_proxy']:8.1e}")
    assert ng == inc["n_gad"]
