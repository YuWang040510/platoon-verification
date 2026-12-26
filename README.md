# Robust vehicle platoons | Replication package

**Shared-Disturbance Performance Bounds and Ordered Verification for Robust Vehicle Platoons**  
Yu Wang, Linxiang Ren, Chenhui Wang and Jianbo Feng

This repository reproduces the main numerical comparisons from fixed experimental records. It includes the rounded candidate banks, problem data, physical inputs, recorded commands and host timestamps needed for the checks below. No external data download, proprietary solver, MATLAB installation or vehicle simulator is required.

## Quick start

Use a fresh environment with Python 3.12. The commands below run from the repository root. The tested configuration used CPython 3.12.14 on Windows x64, NumPy 2.3.5 and Matplotlib 3.10.7.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py --figures
```

**Linux or macOS**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py --figures
```

For numerical results alone, install only `numpy==2.3.5` and run `python reproduce.py` in that environment. The run is offline after dependency installation. No clock is measured. Use `--out PATH` for a different output folder. Generated files with the same names in that folder are replaced. The input records stay read-only.

A successful run checks all 179 archived trace hashes and prints `Matched the article checks`. Any failed numerical check, missing input or changed input digest stops the run with a nonzero status. Do not use `python -O`. The test conditions are part of this reproduction.

## Find a result

| Article | File under `output/` | Check |
|---|---|---|
| Table 2 | `table2_local.csv` and `local_releases.csv` | Five constructors on 30 matched releases. Three sweeps pass 30/30 with median retention 0.995742. Quantized sweeps pass 29/30. |
| Figure 2 | `figure2.svg` and `fleet_releases.csv` | All 30 broad draws fail admission. Of the separate 30 conditional releases, 28 select a nonzero vector and two use zero. Both remain in the denominator. |
| Fleet comparison | `summary.json` → `fleet` | Reference and ordered traversals select identical vectors with 88 and 53 worker calls. Mean modeled gap and weighted-command gains are 3.247 and 38.704 in units of 10⁻⁶ m² s. |
| Shared support | `summary.json` → `support` | The gap bound tightens for 616/660 vectors. Both tests admit the same 51 vectors and select the same four nonzero plans. |
| Table 3 and Figure 3 | `table3_timing.csv` and `figure3.svg` | 360 pairs match logically. Publication differs in 23 pairs. The worker totals are 4,100 and 3,892 in this distinct workload. |
| Figure 4 | `figure4.svg` | Complete path E has 30 cold and 30 resident attempts. All miss 10 ms. Request-to-return medians are 178.50 and 48.50 ms. |
| Supplement Figure G.1 | `figureG1.svg` | All 246 recorded attempts across paths A–E, with the archived timing endpoint for each path. |

The coordinate-sweep gain applies to a combined cost. Gap cost rose in 27/30 cases and the peak command step rose in 30/30. In the conditional fleet comparison, 26 peak command steps and three peak jerks increased. Positive changes in those peaks are adverse.

## What the code does

1. `reproduce.py` verifies `inputs.sha256.json` and runs 22 checks of stopping rules, rejection hints and strict cutoff semantics.
2. `local.py` reconstructs the candidate inputs and solves each current active-set optimality system in rational arithmetic. It checks the benchmark, the legal dual, the Local retention bound and all 606 constraint rows.
3. `fleet.py` checks admission, all 16 dyadic candidates per admitted release, the 5,446 recoupled rows and signed support over 2,140 shared coordinates. It runs a separate reference loop and the serial verifier in `ordered.py`. The exhaustive bank audit and the two first-pass traversals have distinct counts.
4. `physical.py` checks command memory and reconstructs both studies' archived 50-sample records under their saved forcing. Every command is checked against the plan and feedback. Whole-trace hashes must match before costs are used.
5. `reproduce.py` computes statistics and reconciles the 18 m records. `validate.py` compares the outputs with the reported values. `plots.py` draws four vector figures using those records. Expected values never enter the estimators.

See [data and method notes](DATA.md) for units, the record boundaries and the distinction between recalculation and readback. The package provides a fixed-input replication of the paper's main results. It does not run a new randomized study, recreate host load, establish real-time guarantees, reproduce external controllers, or test a vehicle in the field. Table 1 and Figure 1 describe notation and the architecture. They have no sample data to regenerate.

## Citation and reuse

See [CITATION.cff](CITATION.cff) for the study authors. Identify the exact commit or release when reporting results. No software or data license has been assigned in this copy.
