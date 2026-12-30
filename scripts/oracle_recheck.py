"""Re-evaluate one pattern with the release oracle (one complete DRAGON5 run, about 1.5-2 h on one core).
Usage (repo root, DRAGON5_EXE and DRAGON5_LIBRARY set):
    PYTHONPATH=. python3 scripts/oracle_recheck.py ppf14       # source pattern labelled PPF<1.4
    PYTHONPATH=. python3 scripts/oracle_recheck.py ppf16       # source pattern labelled PPF<1.6
    PYTHONPATH=. python3 scripts/oracle_recheck.py ppf16start  # first oracle call of the PPF<1.6 run, seed 1
Prints k_inf_max, PPF and CL; for ppf16start also the stored values. Writes /tmp/oracle_recheck_<name>.json."""
import sys, os, json, time
sys.path.insert(0, os.getcwd())
import bwr10x10_dragon5 as d5
import bwr10x10_reference_patterns as rp
name = sys.argv[1]
stored = None
if name == "ppf14":
    pat = rp.RL_PPF_1_4
elif name == "ppf16":
    pat = rp.RL_PPF_1_6
elif name == "ppf16start":
    stored = json.load(open("phase2_sym_ppf16/seed_1/hybrid_patterns/call_0001.json"))
    pat = [[tuple(c) for c in row] for row in stored["pattern"]]
else:
    raise SystemExit("name must be ppf14, ppf16 or ppf16start")
t0 = time.time()
cfg = d5.Dragon5Config(compute_ppf=True, compute_cl=True, cache_path=None)
out = d5.casmo4_bwr10x10(pat, cfg)
print(f"[{name}] elapsed {(time.time()-t0)/60:.1f} min")
print(f"[{name}] k_inf_max={out['k_inf_max']:.6f}  PPF={out['PPF']:.6f}  CL={out['CL_proxy']:.3f}")
if stored:
    print(f"[{name}] stored   k_inf_max={stored['real_k_inf_max']:.6f}  PPF={stored['real_PPF']:.6f}  CL={stored['real_CL_proxy']:.3f}")
json.dump({"name": name, "k_inf_max": out["k_inf_max"], "PPF": out["PPF"], "CL": out["CL_proxy"]},
          open(f"/tmp/oracle_recheck_{name}.json", "w"))
