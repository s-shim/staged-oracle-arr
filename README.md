# Staged oracle evaluation with early termination — BWR 10x10 / DRAGON5

Code, data and experiment records for the paper (in preparation)

> *Staged oracle evaluation with early termination for combinatorial search against an expensive PDE oracle*
> Kunok Chang, Ho Jin Park, Sangho Shim.

The oracle is a DRAGON5 ("SYM") lattice calculation of a BWR 10x10 GE14-type assembly. The problem follows the source study of
Radaideh et al., *Nucl. Eng. Des.* **372**, 110966 (2021): maximize cycle length (CL) over fuel enrichment and gadolinia placement,
subject to peak k-infinity <= 1.12, beginning-of-life (BOL) power peaking factor (PPF) < p_max, and no adjacent gadolinia rods
(263 binary variables, 35 one-hot groups, about 2.4e30 patterns).

**The full method** (the best-performing configuration, and the one this repository is built around) evaluates every oracle call in
stages and aborts it as soon as a stage shows the pattern is infeasible (BOL PPF, then peak k-infinity, then the full ~95 min
depletion run), and a cheap surrogate gate removes candidates that cannot beat the incumbent before they reach the oracle.
In the published run, 3 of 4 seeds reach the target CL >= 1475.7 d (PPF < 1.4) within 24 h on 4 cores; without early abort 1 of 4 does, and
without the gate 1 of 4 does (ablation results are included).

## Quick start

Requirements: Linux (or WSL), Python >= 3.9, DRAGON5 (Version5.0) and the DLIB cross-section library (SHEM295). **DRAGON5 and DLIB are not
included.** Everything except steps 4-5 below works without DRAGON5.

```bash
git clone <this repository> && cd <repo>
pip install -r requirements.txt

export DRAGON5_EXE=/path/to/Version5.0/Dragon/bin/Linux_x86_64/Dragon
export DRAGON5_LIBRARY=/path/to/DLIB_295

python reproduce.py check          # 1. environment, inputs, DRAGON5 paths (seconds)
python reproduce.py tables         # 2. regenerate all paper tables and the figure from the shipped logs (no DRAGON5)
python reproduce.py summary phase2_sym_ppf14_s8start      # 3. look at the published main run
python reproduce.py oracle-check   # 4. one oracle run of the start pattern vs. stored values (~1-1.5 h, 1 core)
python reproduce.py phase2         # 5. the main experiment: seeds 11-14, 24 h, 4 cores, output in runs/phase2_full_method/
```

Shorter variants of step 5: `python reproduce.py phase2 --seeds 12 --hours 14` (one seed, one core; seed 12 reached the target at 13.0 h in the
published run), or `--seeds 11 12 --hours 6`. Use `python reproduce.py summary runs/phase2_full_method` at any time to see progress.
A seed stops when it reaches the target; no new oracle call starts after the time budget. Output: `seed_<N>/phase2_seed<N>.log`,
`hybrid_patterns/call_*.json` (one per oracle call), `hybrid_patterns/incumbent_latest.json` (best pattern so far), `result_summary.json`.

Phase 2 starts from the shipped Phase-1 result (`phase1_sym_s8_feasible.json`, CL = 1462.7 d) and the shipped cache of 177 patterns that were
already evaluated in Phase 0/1 (`prior_evaluations_sym_ppf14.json`), exactly as in the paper, so Phase 0/1 do not have to be repeated.
The search is seeded; on the same DRAGON5/DLIB the first oracle call of seed 11 is the same candidate as in the published run. Wall-clock times, and
therefore time-to-target, depend on your machine: the paper used 4 physical cores, one oracle call per core (BOL-PPF abort ~20 min,
peak-k abort ~64 min, completed run ~95 min under that load).

## Phase 1 with many seeds (statistics, all feasible patterns, Pareto front)

```bash
python run_phase1_many_sym.py --seeds 1-128 --wall-hours 12 --out runs/phase1_128   # one oracle call per core
python collect_phase1_feasible.py runs/phase1_128                                   # -> runs/phase1_128/summary/
```
Same algorithm and settings as the published Phase 1 (`run_phase1_parallel_ppf14_sym.py`); only the seed list, output directory and number of
workers are free, and seeds 1-8 are the published ones. Every oracle call is saved (`seed_<N>/phase1_calls/`). `collect_phase1_feasible.py`
writes `feasible_all.json/csv` (every oracle-certified feasible pattern with grid, k_inf_max, PPF and CL), `all_calls.csv`, `pareto.json`
(non-dominated in CL, PPF and k_inf_max; and in CL and PPF), `stats.json` (success rate with a Wilson interval, time to the first feasible
pattern, call and abort counts) and `phase1_pareto.png`. `--fake-oracle` runs the driver without DRAGON5 as a self-test.

## Phase 0 with many points (better surrogate)

```bash
python run_phase0_many_sym.py --n 128 --out phase0_calibration_128      # 128 full oracle runs, one per core
python run_phase1_many_sym.py --seeds 1-128 --phase0 phase0_calibration_128/phase0_points.json --out runs/phase1_128
```
128 brand-new patterns (the 8 published Phase-0 patterns are not used; `--with-published` keeps them as anchors and in the output) are chosen by
farthest-point sampling over the layout (35 group choices) and E, inside the search window (E 4.25-4.36 %, N_GAD 16-18); the selection is
written to `selected_patterns.json` before any oracle call. Each pattern gets a complete DRAGON5 run; `phase0_points.json` (same schema as
`phase0_calibration_sym/phase0_points.json`) is rewritten after every finished point and the run is resumable. If a Phase-0 pattern is already
feasible, `run_phase1_many_sym.py` says so and stops (that pattern is then a feasible start for Phase 2). `--select-only` shows the selection
without any oracle call, `--fake-oracle` is a self-test.

### Phase 1 from every Phase-0 point

```bash
python run_phase1_many_sym.py --start-each --seeds 0-127 --phase0 phase0_calibration_128/phase0_points.json --wall-hours 24 --out runs/phase1_from128
python collect_phase1_feasible.py runs/phase1_from128
```
Seed N starts from Phase-0 point N and knows only that point (it is the start incumbent and the only cache entry), so the 128 seeds are
independent and cover 128 different starts. A Phase-0 point that is already feasible ends its seed at once (`StartFeasible`, 0 calls, 0 h) and
is listed in `feasible_all.*`; the success statistics are computed over the seeds that had to search. `seeds.csv` has the start penalty of every seed.

### Collecting a many-seed Phase 2 run

```bash
python collect_phase2_many.py runs/phase2_128 --published phase2_sym_ppf14_s8start
```
Writes `seeds.csv`, `calls.csv`, `feasible_all.*` (every oracle-certified feasible pattern), `pareto.json`, `calls_cdf.csv` (censoring-aware fraction of
seeds that reached the target within k oracle calls), `stats.json` (success rate with a Wilson interval; calls, core-hours and hours to the target;
oracle run times of complete runs and of the two early aborts) and two figures. `--published` compares the seeds shared with the published 4-core run.

## What is here

| Path | Content |
|---|---|
| `reproduce.py` | Entry point: `check`, `tables`, `oracle-check`, `phase2`, `summary` |
| `bwr10x10_*.py` | Problem definition: geometry, pin map, surrogate model, DRAGON5 input generation and output parsing, reference patterns |
| `arr_quantum_inspired.py`, `arr_hybrid_dragon5.py`, `run_qubo_hybrid_dragon5.py` | Adaptive randomized rounding (ARR) search; hybrid version with the staged early abort and the surrogate gate (`early_abort`, `surrogate_gate`, `gate_margin_days`, `surrogate_ppf_gate`) |
| `prior_evaluations_sym_ppf14.json`, `phase1_sym_s8_feasible.json`, `phase0_calibration_sym/` | Inputs of Phase 2 |
| `phase2_sym_ppf14_s8start/seed_*/` | **Published main run** (full method, seeds 11-14): log, per-call JSON, incumbent, summary |
| `phase2_sym_ppf14_abl_noet/`, `phase2_sym_ppf14_abl_nogate/` | Ablations: no early abort / no surrogate gate (same start, seeds, budget, cache). Driver: `run_phase2_ablation_ppf14_sym.py noet|nogate` |
| `phase2_sym_ppf16/` | Variant PPF < 1.6 (target CL >= 1488.0 d, 12 h). Drivers: `prepare_phase1_ppf16_from_ppf14_sym.py`, `run_greedy_phase2_parallel_ppf16_sym.py` |
| `phase1_sym_ppf14/round{1,2}/seed_*/`, `phase1_sym_ppf14_all_calls.json` | Phase 1 (oracle-penalty search for a feasible pattern, 8 seeds, 12 h each): per-call records and logs. Drivers: `run_phase1_two_rounds_sym.py`, `run_phase1_parallel_ppf14_sym.py` |
| `phase0_extra_pattern8.json`, `phase0_sym.log`, `rerun_phase0_sym.py` | Phase 0: 8 calibration patterns evaluated with the oracle |
| `run_greedy_phase2_parallel_ppf14_s8start_sym.py` | The original launcher that produced the published main run (`reproduce.py phase2` uses identical settings) |
| `phase2_sym_ppf14/` | An earlier Phase 2 run (seeds 1-4, different start pattern); kept for completeness, not used for the paper tables |
| `scripts/` | Table and figure generators (called by `reproduce.py tables`) |

Table generators read only the raw logs: `scripts/make_tables.py` (Phase 1/2 tables, cost accounting, best patterns), `make_table_ppf16.py`,
`make_table_ablation.py`, `make_fig_progress.py`. Call counts in the tables are real oracle calls only; cached re-uses are not counted.

## Re-running everything from scratch

```bash
python rerun_phase0_sym.py                 # Phase 0 (8 patterns)
python run_phase1_two_rounds_sym.py        # Phase 1, 2 x 12 h, 4 cores
python make_phase2_s8start_files_sym.py    # start pattern + cache from Phase 1 (existing files are not overwritten without --force)
python reproduce.py phase2
```
These drivers write into directories next to the code and refuse to start in a non-empty output directory, so move the shipped result
folders away first (or work in a fresh clone). Phase 1 is a stochastic search over many hours; a different Phase 1 outcome gives a different
start pattern, which is why the shipped start pattern is used for Phase 2.

## Notes

- Logs record absolute paths of the original machine (`/mnt/d/dragon/arr`); they are left unmodified.
- Not included yet: the scripts behind the diagnostic checks of the paper's validation section (BOL pin-map, ring and mid-fidelity checks).
- Some code comments are in Korean.

## License

MIT, see `LICENSE`.

## Citation

To be added when the paper is available.

## Scripts added after the submission tag

The tag `v1.0-submission` marks the code and data used for the numbers in the manuscript.
Three analysis scripts were added to `scripts/` afterwards. They only read the stored data
(unchanged since the tag) and the code of the tagged commit:

- `scripts/stress_rounding.py`: constraint stress test of the greedy rounding rule
  (`python3 scripts/stress_rounding.py --n 2000 --seed 0` from the repository root, with `PYTHONPATH=.`).
- `scripts/recount_final.py`: independent recount of E, N_GAD, adjacency, symmetry, k_inf, PPF and CL
  of the four final Phase-2 patterns (`python3 scripts/recount_final.py phase2_sym_ppf14_s8start`).
- `scripts/diag_recompute.py`: ridge-regression diagnostics of the manuscript section on cheap predictors
  (`python3 scripts/diag_recompute.py .`).
- `scripts/oracle_recheck.py`: re-evaluation of the two source patterns and of the first PPF1.6 call with the release oracle
  (`PYTHONPATH=. python3 scripts/oracle_recheck.py ppf14`, `ppf16` or `ppf16start`; one complete DRAGON5 run each, about 2 h; needs `DRAGON5_EXE` and `DRAGON5_LIBRARY`).
