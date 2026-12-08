# Parallel K-Means Clustering on Large-Scale Datasets using Hybrid MPI + OpenMP

**Course:** Parallel & Distributed Computing (CS 3006), Section 7E — FAST-NUCES, Karachi Campus  
**Instructor:** Dr. Ghufran Ahmed

| Member | ID |
|---|---|
| Muddassir Rizwan | 23K-0784 |
| Faiz Hussain | 23K-2061 |
| Qaim Mehdi | 23K-2075 |

## Problem Statement

K-Means clustering partitions $N$ unlabeled data points in $D$ dimensions into $K$ clusters using Lloyd's algorithm: assign every point to its nearest centroid by Euclidean distance, then recompute each centroid as the mean of its assigned points, repeating until the maximum centroid shift falls below $\varepsilon$ or a maximum iteration count $I$ is reached. Its computational cost is **$O(N \times K \times D \times I)$**, which becomes expensive on large datasets (e.g., 500k–5M points in 32–128 dimensions). Because point-to-centroid distance computations are independent across points, this project implements and benchmarks K-Means in C across four execution models — a **serial baseline**, **MPI-only** (distributed memory), **OpenMP-only** (shared memory), and **hybrid MPI + OpenMP** (coarse-grained `MPI_Scatterv` + `MPI_Allreduce` across ranks with fine-grained OpenMP threading and cache-line-padded per-thread accumulators inside each rank; default `schedule(dynamic, 1024)`, plus a separate `schedule(static)` build).

---

## Setup (Ubuntu 22.04 / WSL2)

```bash
sudo apt update
sudo apt install build-essential openmpi-bin libopenmpi-dev python3 python3-numpy
pip install -r ui/requirements.txt   # dashboard only (Streamlit 1.37.0, pinned)
```

> On Python 3.12+, install the dashboard packages unpinned (`pip install streamlit pandas plotly numpy matplotlib`) instead of the 3.8–3.11 pins in `ui/requirements.txt`.

---

## Build

```bash
make && make hybrid-static
```

This produces all **5 binaries** in `bin/`:
- `bin/kmeans_serial` — serial reference baseline
- `bin/kmeans_mpi` — MPI-only (`MPI_Scatterv` + `MPI_Allreduce`)
- `bin/kmeans_omp` — OpenMP-only (cache-line-padded per-thread sums, `schedule(static)`)
- `bin/kmeans_hybrid` — hybrid MPI + OpenMP (`schedule(dynamic, 1024)` default)
- `bin/kmeans_hybrid_static` — hybrid MPI + OpenMP compiled with `-DHYBRID_STATIC_SCHEDULE` (`schedule(static)`)

---

## Datasets

Datasets are **not committed** to the repository (gitignored, ~3.2 GB total for all benchmark tiers). Every dataset is deterministically reproducible with `--seed 42` using `scripts/gen_data.py`, which writes a headerless little-endian `float64` row-major `.bin` file plus a `.meta.json` sidecar.

Quick smoke-test dataset (`small`, 100k × 16, K = 8):

```bash
python3 scripts/gen_data.py --tier small --seed 42 --out data/small.bin
```

The **6 benchmark datasets** (all `--seed 42 --centre-range 1.0`, overlapping clusters so runs execute the full 100 iterations rather than converging in 2 iterations):

```bash
python3 scripts/gen_data.py --points 500000 --dims 64 --clusters 32 --seed 42 --centre-range 1.0 --out data/medium-hard.bin
python3 scripts/gen_data.py --points 125000 --dims 64 --clusters 32 --seed 42 --centre-range 1.0 --out data/weak-125k.bin
python3 scripts/gen_data.py --points 250000 --dims 64 --clusters 32 --seed 42 --centre-range 1.0 --out data/weak-250k.bin
python3 scripts/gen_data.py --points 1000000 --dims 64 --clusters 32 --seed 42 --centre-range 1.0 --out data/weak-1m.bin
python3 scripts/gen_data.py --points 1000000 --dims 128 --clusters 64 --seed 42 --centre-range 1.0 --out data/large-hard.bin
python3 scripts/gen_data.py --points 5000000 --dims 32 --clusters 16 --seed 42 --centre-range 1.0 --out data/xl-hard.bin
```

| Dataset | Points ($N$) | Dimensions ($D$) | Clusters ($K$) | Centre Range | Purpose |
|---|---:|---:|---:|---|---|
| `small` | 100,000 | 16 | 8 | `[-10, 10]` | Smoke & correctness checks |
| `medium-hard` | 500,000 | 64 | 32 | `[-1, 1]` | Primary strong scaling & static-vs-dynamic |
| `weak-125k` | 125,000 | 64 | 32 | `[-1, 1]` | Weak scaling (1 rank) |
| `weak-250k` | 250,000 | 64 | 32 | `[-1, 1]` | Weak scaling (2 ranks) |
| `weak-1m` | 1,000,000 | 64 | 32 | `[-1, 1]` | Weak scaling (8 ranks) |
| `large-hard` | 1,000,000 | 128 | 64 | `[-1, 1]` | Large-scale strong scaling |
| `xl-hard` | 5,000,000 | 32 | 16 | `[-1, 1]` | Extra-large strong scaling |

---

## Run

Every binary takes the same CLI:

```text
<binary> <datafile> <N> <D> <K> <max_iters> <epsilon> [assignments_file]
```

Copy-paste examples (after generating `data/small.bin`):

```bash
./bin/kmeans_serial data/small.bin 100000 16 8 100 1e-4
OMP_NUM_THREADS=2 mpirun --bind-to none -np 2 ./bin/kmeans_hybrid data/small.bin 100000 16 8 100 1e-4
```

> **`--bind-to none` is required** for hybrid MPI + OpenMP runs. OpenMPI binds each rank to a single CPU core by default, pinning all OpenMP threads of that rank onto one core so thread scaling stays flat — a measured finding documented in the report.

To verify parallel assignments against the serial reference:

```bash
./bin/kmeans_serial data/small.bin 100000 16 8 100 1e-4 data/ref.assign
OMP_NUM_THREADS=2 mpirun --bind-to none -np 2 ./bin/kmeans_hybrid data/small.bin 100000 16 8 100 1e-4 data/hyb.assign
python3 scripts/compare_assignments.py --ref data/ref.assign --new data/hyb.assign
```

---

## Reproduce the Benchmarks

After building all 5 binaries and generating the 6 benchmark datasets above, run the four benchmark groups in order (`WEAK` → `LARGE-HARD` → `XL` → `STRONG`) into a fresh CSV (using a fresh path ensures `--resume` does not skip existing rows):

```bash
python3 benchmarks/run_benchmarks.py --only WEAK --repeats 3 --csv /tmp/repro.csv
python3 benchmarks/run_benchmarks.py --only LARGE-HARD --repeats 3 --csv /tmp/repro.csv
python3 benchmarks/run_benchmarks.py --only XL --repeats 3 --csv /tmp/repro.csv
python3 benchmarks/run_benchmarks.py --only STRONG --repeats 3 --csv /tmp/repro.csv
```

- **Expected row totals:** `WEAK` (12) + `LARGE-HARD` (24) + `XL` (24) + `STRONG` (43) = **103 rows**.
- **Estimated wall time:** ~1.5–2 hours on a 12-vCPU laptop (estimate; varies with host CPU).
- **Committed results:**
  - `benchmarks/results-faiz.csv` — 103 rows (Faiz's 12-vCPU WSL2 laptop)
  - `benchmarks/results-muddassir.csv` — 55 rows (Seed VM, 4 vCPUs)

See [benchmarks/README.md](benchmarks/README.md) for runner options and CSV schema details.

---

## Dashboard

Launch the interactive Streamlit dashboard from the repository root:

```bash
streamlit run ui/app.py
```

Open `http://localhost:8501` in your browser (WSL2 forwards `localhost` to Windows automatically). The dashboard provides **4 tabs**:
1. **Dataset Generator** — generate preset or custom datasets via `scripts/gen_data.py`.
2. **Live Runner** — execute any of the 5 binaries with `mpirun --bind-to none` and inspect KPIs, compute-vs-communication split, and cluster counts.
3. **Side-by-Side Compare** — run multiple modes sequentially and verify assignments against Serial via `scripts/compare_assignments.py`.
4. **Benchmarks** — filter and inspect both committed benchmark CSVs (`benchmarks/results-faiz.csv` and `benchmarks/results-muddassir.csv`).

---

## Results Summary

Headline measurements (all from the committed CSVs and final report):

- **Correctness:** hybrid 2×2 vs serial on `medium-hard` — **0 mismatches out of 500,000**, identical centroids and identical SSE (`3.24662e+07`).
- **Seed VM (4 vCPUs, `medium-hard`):** serial `39.06 s` → OpenMP 1×4 `17.31 s`, speedup **2.26×**.
- **WSL2 (12 vCPUs, `medium-hard`):** serial `40.15 s` → hybrid 2×4 `11.29 s`, speedup **3.56×**.
- **Static vs Dynamic (Seed VM):** `schedule(static)` beats `schedule(dynamic, 1024)` by **22.5%** at 1×4 (`43.01 s` vs `52.68 s`) and **14.8%** at 2×2 (`26.27 s` vs `30.14 s`) on uniform data.
- **Amdahl's Law:** the effective serial fraction is not a small constant; on the 4-vCPU Seed VM it grows from **0.08** at $P=2$ to **0.26** at $P=4$ and **0.73** at $P=8$ (oversubscribed), showing that machine limits and communication/synchronization overhead dominate over the code's tiny serial fraction.

---

## Report

The complete final project report (Nov 30, 2026), including methodology, architecture, correctness verification, scaling tables, figures, Amdahl's Law analysis, and conclusions, is in:

- [report/PDC_Project_Report.pdf](report/PDC_Project_Report.pdf)

---

## Milestones

| # | Milestone | Status |
|---|---|---|
| M0 | Repository setup (README, Makefile, structure, docs) | ✅ Done — 2 Nov 2026 |
| M1 | Serial baseline (`src/kmeans_serial.c`) + dataset generator | ✅ Done — merged by 18 Nov 2026 |
| M2 | MPI version (`src/kmeans_mpi.c`: Scatterv + Allreduce) | ✅ Done — merged by 18 Nov 2026 |
| M3 | OpenMP version (`src/kmeans_omp.c`: padded per-thread sums) | ✅ Done — merged by 18 Nov 2026 |
| M4 | Hybrid MPI + OpenMP (`src/kmeans_hybrid.c`) & correctness verification | ✅ Done — merged by 18 Nov 2026 |
| M5 | Strong/weak/large/XL scaling benchmarks (Seed VM + WSL2) | ✅ Done — WSL2 results 30 Nov 2026 |
| M6 | Final report PDF, Streamlit dashboard, and reproduction README | ✅ Done — 30 Nov 2026 |

See [docs/architecture.md](docs/architecture.md) and [docs/milestones.md](docs/milestones.md) for design and milestone notes.
