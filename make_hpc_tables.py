"""
Write the LaTeX tables of the many-core section (gen_hpc_*.tex) from the collector outputs, so that no number is typed by hand.

  python make_hpc_tables.py --phase2 runs/phase2_128/summary --pipeline runs/pipeline_from128/summary \
                            --verify runs/verify_top --out hpc_tables

Inputs (all written by the scripts of this repository):
  --phase2    summary directory of collect_phase2_many.py        -> calls_cdf.csv
  --pipeline  summary directory of collect_pipeline_many.py      -> stats.json, checkpoints.csv
  --verify    directory of verify_top_patterns.py                -> pat_XX/pattern.json, pat_XX/verify_result.json
Outputs (in --out):
  gen_hpc_calls.tex   (tab:hpc-calls)   seeds at the target within k oracle calls, Wilson 95 % interval
  gen_hpc_cl.tex      (tab:hpc-cl)      final best cycle length by route
  gen_hpc_time.tex    (tab:hpc-time)    state of the seeds against hours since the start
  gen_hpc_verify.tex  (tab:hpc-verify)  fresh single-core runs of the best patterns
Copy the four files next to main.tex; hpc_section.tex includes them with \\input.
"""
import argparse, csv, glob, json, os

KS = (10, 20, 30, 40)
LIMIT_PPF = 1.4


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write(out, name, text):
    with open(os.path.join(out, name), "w") as f:
        f.write(text)
    print("wrote", os.path.join(out, name))


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def table_calls(p2dir):
    rows = {int(r["k_calls"]): r for r in read_csv(os.path.join(p2dir, "calls_cdf.csv"))}
    n_all = int(rows[min(rows)]["n_at_risk"])
    lines, short = [], []
    for k in KS:
        r = rows[k]
        n_risk = int(r["n_at_risk"])
        lines.append(f"$\\le {k}$ & ${int(r['n_reached_within_k'])}/{n_risk}$ & ${pct(float(r['fraction']))}$ "
                     f"(${100 * float(r['wilson95_lo']):.1f}$--${100 * float(r['wilson95_hi']):.1f}$) \\\\")
        if n_risk != n_all:
            short.append((k, n_all - n_risk))
    note = ""
    if short:
        note = " For " + " and ".join(f"$k={k}$ the denominator excludes ${d}$ seeds that stopped earlier" for k, d in short) + "."
    return ("\\begin{table}[t]\n"
            f"\\caption{{Phase 2 from one start pattern, ${n_all}$ seeds: seeds at the target $\\CL\\ge1475.7$ days within $k$ oracle calls.{note}}}\n"
            "\\label{tab:hpc-calls}\n\\centering\n\\begin{tabular}{lrr}\n\\toprule\n"
            "Oracle calls per seed & Seeds at target & Fraction ($95\\%$ interval) \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def table_cl(pdir):
    st = json.load(open(os.path.join(pdir, "stats.json")))
    names = [("phase2_direct", "Phase 1 feasible"), ("phase1_then_phase2", "Phase 1 continued"), ("all", "All")]
    lines = []
    for key, label in names:
        g = st[key]; q = g["best_CL"]
        nf, nr = g["n_with_feasible"], g["n_reached_target"]
        quart = " / ".join(f"{q[k]:.1f}" for k in ("q0", "q25", "q50", "q75", "q100"))
        lines.append(f"{label} & {g['n_seeds']} & {nf} & ${nr}$ (${round(100 * nr / nf)}\\%$) & {quart} \\\\")
    lines.insert(2, "\\midrule")
    return ("\\begin{table}[t]\n"
            "\\caption{Phase 2 from every Phase-1 result: final best cycle length (days). Quartiles are taken over the seeds that have a "
            "feasible pattern; the percentage in the fourth column refers to those seeds.}\n"
            "\\label{tab:hpc-cl}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrrrr}\n\\toprule\n"
            "Group & Seeds & Feasible & $\\CL\\ge1475.7$ & Min / q25 / median / q75 / max \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def table_time(pdir):
    rows = read_csv(os.path.join(pdir, "checkpoints.csv"))
    n = int(rows[0]["n_seeds"])
    lines = [f"{float(r['hours']):g} & {int(float(r['n_with_feasible']))} & {float(r['best_CL_median']):.1f} & {int(float(r['n_target']))} \\\\"
             for r in rows]
    return ("\\begin{table}[t]\n"
            f"\\caption{{Phase 2 from every Phase-1 result: state of the ${n}$ seeds against hours since the start of the run.}}\n"
            "\\label{tab:hpc-time}\n\\centering\n\\begin{tabular}{rrrr}\n\\toprule\n"
            "Hours & Seeds with a feasible pattern & Median best $\\CL$ (days) & Seeds with $\\CL\\ge1475.7$ \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def table_verify(vdir):
    lines, all_pass, all_equal, low = [], True, True, []
    for d in sorted(glob.glob(os.path.join(vdir, "pat_*"))):
        rec = json.load(open(os.path.join(d, "pattern.json")))
        r = json.load(open(os.path.join(d, "verify_result.json")))
        if "error" in r:
            raise SystemExit(f"{d}: {r['error']}")
        ppf, margin = r["PPF"]["fresh"], LIMIT_PPF - r["PPF"]["fresh"]
        dec = 5 if margin < 5e-4 else 4
        if dec == 5:
            low.append(rec["index"])
        all_pass &= bool(r["PASS"])
        all_equal &= (abs(r["CL_proxy"]["diff"]) < 5e-3 and abs(r["PPF"]["diff"]) < 5e-6 and abs(r["k_inf_max"]["diff"]) < 5e-6)
        lines.append(f"{rec['index']} & {rec['seed']} & {r['CL_proxy']['fresh']:.2f} & {ppf:.{dec}f} & {r['k_inf_max']['fresh']:.5f} & "
                     f"{'pass' if r['PASS'] else 'FAIL'} \\\\")
    cap = "Fresh single-core runs of the five patterns with the longest cycles and one pattern with low $\\PPF$ (pattern~5)."
    cap += " Stored and fresh values agree to the digits shown in every row." if all_equal else " Stored and fresh values differ in some rows (see the log)."
    if low:
        cap += (" $\\PPF$ of pattern" + ("s " if len(low) > 1 else " ") + " and ".join(map(str, low))
                + " is given to five decimals because of the small margin to $1.4$.")
    if not all_pass:
        cap += " Not all patterns pass."
    return ("\\begin{table}[t]\n"
            f"\\caption{{{cap}}}\n"
            "\\label{tab:hpc-verify}\n\\centering\n\\begin{tabular}{rrrrrl}\n\\toprule\n"
            "Pattern & Seed & $\\CL$ (days) & $\\PPF$ & $\\kinf$ & Result \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase2", required=True); ap.add_argument("--pipeline", required=True)
    ap.add_argument("--verify", required=True); ap.add_argument("--out", default="hpc_tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    write(a.out, "gen_hpc_calls.tex", table_calls(a.phase2))
    write(a.out, "gen_hpc_cl.tex", table_cl(a.pipeline))
    write(a.out, "gen_hpc_time.tex", table_time(a.pipeline))
    write(a.out, "gen_hpc_verify.tex", table_verify(a.verify))


if __name__ == "__main__":
    main()
