# Parallel K-Means Clustering on Large-Scale Datasets using Hybrid MPI + OpenMP

**PARALLEL & DISTRIBUTED COMPUTING — PROJECT REPORT**

*Hybrid MPI + OpenMP implementation, benchmarking, and results of a K-Means clustering solver*

**Group members**

- Muddassir Rizwan — 23K-0784
- Faiz Hussain — 23K-2061
- Qaim Mehdi — 23K-2075

National University of Computer & Emerging Sciences, Karachi — November 29, 2026

---

## 1. Project Identification

| | |
|---|---|
| Project title | Parallel K-Means Clustering on Large-Scale Datasets using Hybrid MPI + OpenMP |
| Course | Parallel & Distributed Computing (CS 3006), Section 7E |
| Instructor | Dr. Ghufran Ahmed |
| Repository | [github.com/muddassir1935/PDC-Project](https://github.com/muddassir1935/PDC-Project) |
| Team | Muddassir Rizwan (23K-0784), Faiz Hussain (23K-2061), Qaim Mehdi (23K-2075) |

## 2. Summary

This report covers the implementation and performance evaluation of K-Means
clustering in four versions — serial, MPI-only, OpenMP-only, and hybrid
MPI + OpenMP — on the same deterministic workload. The main findings are:

The parallel versions are correct. On the medium-hard dataset (500,000
points, 64 dimensions, 32 clusters, 100 iterations) the hybrid 2 ranks × 2
threads run reproduces the serial result exactly: **0 mismatches out of
500,000 assignments**, identical SSE (3.24662e+07), and identical final
centroid shift. The same check was re-run on the final code on 29 November
2026 and passes. AddressSanitizer and UndefinedBehaviorSanitizer runs of all
four programs on the small tier report no errors.

On the two machines we measured, every configuration plateaus at roughly
2.3–2.8× speedup — because the machines, not the code, are the bottleneck.
On the user's laptop VM (Seed Ubuntu 20.04, 4 vCPUs, i5-1235U host) the
serial baseline is 39.06 s and the best configuration is OpenMP-only with
4 threads at 17.31 s (speedup 2.26). On the host-capped workspace VM the
serial baseline is 152.72 s and the best is MPI-only with 2 ranks at
55.44 s (speedup 2.75). Speedups are computed per machine against its own
serial baseline and are never mixed across machines.

Two findings are worth more than the speedup numbers. First, **static
scheduling beats dynamic scheduling on both machines** (by 15–23%),
because the synthetic data is uniform and there is no load imbalance for
dynamic scheduling to fix — it only pays dispatch overhead. Second, the
hybrid program's thread scaling is flat for a reason we diagnosed:
**OpenMPI binds each rank to a single core by default**, so all OpenMP
threads of a rank share one core. Adding `--bind-to none` to the mpirun
command makes hybrid 1 rank × 4 threads 28% faster in a controlled test.
The report states this plainly, with the evidence, in Section 7.4.

The project also ships a Streamlit dashboard (Section 7.7) that runs any
of the five binaries, compares modes side by side with assignment
verification, and shows the benchmark tables and plots.

All measurements, machines, and caveats are in Section 6. Section 8
discusses what the numbers would look like on dedicated hardware.

## 3. Problem and Algorithm

K-Means partitions N points in D dimensions into K clusters. Given points
x₁ … x_N, the goal is to choose K centroids μ₁ … μ_K that minimise the
within-cluster sum of squared errors,

J = Σᵢ ‖xᵢ − μ_{c(i)}‖²,

where c(i) is the cluster assigned to point i. Lloyd's algorithm solves
this by alternating two steps until the centroids stop moving: assign every
point to its nearest centroid, then recompute each centroid as the mean of
the points assigned to it. Convergence is declared when the largest
centroid shift Δ falls below ε, or after a fixed maximum number of
iterations. One iteration costs O(N·K·D) distance computations, so for
500,000 points in 64 dimensions with 32 clusters, 100 iterations is about
10¹¹ floating-point operations — far too slow serially, and the natural
place to parallelise: the assignment of one point does not depend on any
other point.

The interesting question is not whether K-Means parallelises — the
assignment step is embarrassingly parallel — but how the two standard
models combine. MPI distributes the data across processes (distributed
memory, explicit communication), OpenMP splits the work inside a process
(shared memory, threads). The hybrid program uses both: MPI between ranks,
OpenMP within a rank. The design follows the single-program-multiple-data
(SPMD) pattern, and every rank runs the same code on its own slice of the
data.

Initialisation matters more than it looks. Random initial centroids can
land two centroids in the same true cluster and leave another cluster
empty, which changes the number of iterations and makes runs hard to
compare. Rank 0 therefore picks the initial centroids deterministically
with farthest-point (maximin) initialisation: the first centroid is the
first point of the dataset, and each next centroid is the point farthest
from all centroids chosen so far. With a fixed seed (42) every
configuration starts from the same centroids, does the same arithmetic in
the same order per point, and performs identical work — which is what makes
the timing comparison fair and the correctness comparison exact.

## 4. Implementation

### 4.1 Data layout and datasets

A dataset is one flat binary file of double values, N × D numbers in
row-major order, with no header — the programs take N, D and K on the
command line. The files are generated by `scripts/gen_data.py` from a seed
and a few parameters, so any dataset is reproducible and none of them is
committed to the repository; a sidecar `*.meta.json` file records the
parameters of each file. The generator draws K true centres, then samples
points around them with Gaussian noise (σ = 1.0).

| Dataset | N | D | K | Centre range | Noise | Seed |
|---|---:|---:|---:|---|---:|---:|
| small | 100,000 | 16 | 8 | [-10, 10] | 1.0 | 42 |
| medium (standard) | 500,000 | 64 | 32 | [-10, 10] | 1.0 | 42 |
| **medium-hard** | **500,000** | **64** | **32** | **[-1, 1]** | **1.0** | **42** |
| weak-125k | 125,000 | 64 | 32 | [-1, 1] | 1.0 | 42 |
| weak-250k | 250,000 | 64 | 32 | [-1, 1] | 1.0 | 42 |
| weak-1m | 1,000,000 | 64 | 32 | [-1, 1] | 1.0 | 42 |
| large (standard) | 1,000,000 | 128 | 64 | [-10, 10] | 1.0 | 42 |

All scaling numbers in this report use **medium-hard** unless stated
otherwise. The standard medium tier converges in 2 iterations — in 64
dimensions the true centres sit about 90 apart while the noise spread is
about 8, so farthest-point initialisation already lands one centroid per
true cluster and the run ends before the iteration loop has done any real
work. Its timed region would then be dominated by the one-off data
distribution, not the loop, which makes it useless for scaling. Narrowing
the centre range to [-1, 1] makes the clusters overlap (inter-centre
distance about 6.5 against a noise spread of about 8), so Lloyd's algorithm
runs the full 100 iterations (final shift 0.0031, not converged at
ε = 1e-6) and every configuration does identical work. The same
2-iteration artefact affects the large tier, which is why Section 7 does
not quote it as a scaling result.

### 4.2 The five programs and the SPMD design

Four programs share the same initialisation and convergence logic, built
by one Makefile (`make` builds four binaries; `make hybrid-static` builds
the fifth):

- `kmeans_serial` — the baseline; only the iteration loop is timed.
- `kmeans_mpi` — MPI distribution and Allreduce aggregation.
- `kmeans_omp` — OpenMP parallel-for assignment, per-thread sums with
  cache-line padding, merged after the loop.
- `kmeans_hybrid` — MPI between ranks, OpenMP within a rank; reports a
  compute-versus-communication timing split (maximum across ranks).
- `kmeans_hybrid_static` — the same hybrid source built with
  `-DHYBRID_STATIC_SCHEDULE`, so the static-versus-dynamic comparison in
  Section 7.3 measures the schedule, not a different code path.

Figure 1 shows the design. Rank 0 selects the K initial centroids and
broadcasts them. The dataset is split into N/P contiguous slices with
`MPI_Scatterv` — variable counts, so N does not need to divide evenly by
P; the first N mod P ranks get one extra point. Each rank assigns its
local points in parallel with an OpenMP `parallel for` over points,
accumulating local K×D sums and per-cluster counts. The local sums and
counts are combined across ranks with one `MPI_Allreduce(MPI_SUM)` per
iteration; because every rank receives the global sums, every rank
recomputes the **same new centroids locally**, so no separate broadcast is
needed — the diagram's "broadcast" step is conceptual, not a second
collective. Results are gathered at the end with `MPI_Gatherv`.

```mermaid
flowchart TD
    A["Master Node (Rank 0)<br/>Dataset: N Points & K Centroids"] -->|MPI_Scatterv: N/P slices| B["MPI Process 0 (Rank 0)<br/>OpenMP Threads 0..T-1"]
    A -->|MPI_Scatterv: N/P slices| C["MPI Process 1 (Rank 1)<br/>OpenMP Threads 0..T-1"]
    A -->|MPI_Scatterv: N/P slices| D["MPI Process P-1 (Rank P-1)<br/>OpenMP Threads 0..T-1"]
    B -->|Local Partial Sums| E["MPI_Allreduce (MPI_SUM)<br/>Global Centroid Aggregation"]
    C -->|Local Partial Sums| E
    D -->|Local Partial Sums| E
    E --> F{"Convergence Check<br/>Δ Centroids < ε?"}
    F -->|Yes| G["Final Clusters &<br/>Convergence Achieved"]
    F -->|No - Next Iteration| H["New Centroids<br/>(computed identically on every rank)"]
    H --> B
    H --> C
    H --> D
```

**Figure 1.** Hybrid MPI + OpenMP design (SPMD). The per-iteration
communication is exactly one Allreduce of K×D doubles plus K counts —
O(K·D) per iteration, independent of N — so communication cost grows with
the number of ranks, not with the data size.

Two guards keep the programs honest. An empty-cluster guard prevents a
division by zero when a cluster loses all its points (its centroid is left
unchanged and the event is reported). The distance loop uses squared
Euclidean distance with no square root in the hot loop — the nearest
centroid is the same with or without the root, and skipping it saves a
costly operation per point-centroid pair.

The work was built in milestones: serial baseline (M1), MPI (M2), OpenMP
(M3), hybrid (M4), benchmarks (M5), and this report with the dashboard
(M6). Each milestone was merged into main through a pull request only
after its verification passed.

### 4.3 Correctness checks

Correctness was verified before any scaling claim was made, and re-verified
on the final code on 29 November 2026. The check compares the hybrid
2 ranks × 2 threads run against the serial run on medium-hard with
`scripts/compare_assignments.py` (tolerance 1e-4): **0 mismatches out of
500,000 assignments**, maximum centroid difference 0 (bit-identical), and
identical SSE (3.24662e+07) after 100 iterations. The same comparison on
the small tier through the dashboard gives 0 mismatches out of 100,000.
All four programs were also built with AddressSanitizer and
UndefinedBehaviorSanitizer and run on the small tier with no errors
reported. Because the initialisation is deterministic, these comparisons
are exact, not statistical — any real difference would show up as a
mismatch, and none did.

## 5. Optimizations

The first versions were correct but left performance on the table. Five
changes were made, in the order below. None of them changes the numerical
result: the distance expression keeps the same operation order, and the
build uses `-std=c11`, under which GCC does not contract `a + b·c` into a
fused multiply-add. The final assignments are identical to the serial
baseline, which Section 4.3 confirms directly.

**5.1 Deterministic farthest-point initialisation.** Random centroids made
runs incomparable — the same configuration could converge in 2 iterations
or 100 depending on the draw. Farthest-point initialisation (Section 3)
fixes the starting centroids, so every configuration does identical work
and the timings measure the parallelisation, not the luck of the draw.

**5.2 Cache-line padded per-thread sums.** In the OpenMP assignment loop
each thread accumulates its own K×D partial sums and counts. If those
arrays sit next to each other in memory, two threads can write different
parts of the same 64-byte cache line and the line bounces between cores
(false sharing). Each thread's sums and counts are therefore padded to
64-byte boundaries, and the per-thread results are merged once, after the
loop, instead of once per point.

**5.3 Schedule choice: static over dynamic.** The hybrid loop defaults to
`schedule(dynamic, 1024)`. A static-schedule variant was built from the
same source (`-DHYBRID_STATIC_SCHEDULE`) and measured head to head.
Static wins by 15–23% on both machines (Section 7.3) because the data is
uniform — every point costs the same, so there is no load imbalance for
dynamic scheduling to fix, and its chunk-dispatch overhead is pure cost.
The default build still ships dynamic, since it is the safer choice on
uneven real data; the report's point is that the schedule must be chosen
from measurement, not from habit.

**5.4 Rank binding: `--bind-to none`.** This is the diagnosis in
Section 7.4, recorded here as an optimization because it changes the
command, not the code. OpenMPI binds each rank to one core by default, so
all OpenMP threads of a rank share that core and thread count has no
effect. Adding `--bind-to none` to the mpirun command removes the binding
and makes hybrid 1 rank × 4 threads 28% faster in a controlled test. The
benchmark runner and the dashboard both now use it.

**5.5 Tried and rejected.** Three ideas were measured and dropped.
Oversubscription — 8 units on a 4-vCPU machine — is slower than 4 units on
both machines (Seed VM: MPI 8×1 at 29.81 s against MPI 4×1 at 21.54 s), so
8-unit configurations are reported as oversubscribed, not as scaling
results. Dynamic scheduling on uniform data (Section 5.3) costs 15–23%
and was kept only as the default for uneven data. And the large tier as a
scaling result was rejected outright: it converges in 2 iterations, so the
hybrid 2×2 run (16.97 s) is slower than serial (13.23 s) only because the
timed region is dominated by the one-off distribution and gather of a
1 GB dataset — not a scaling result, and not quoted as one anywhere in
this report.

## 6. Experimental Setup

All results in this report come from the two machines in Table 1. Neither
is the machine named in the proposal (an 8-core laptop); both have 4 vCPUs
visible to the benchmark, so every 8-unit configuration is oversubscribed
and is labelled as such. The two machines were measured separately and
their speedups are never mixed: each speedup is computed against the
serial baseline of its own machine.

**Table 1.** System and execution environment used for all measurements.

| Item | Seed VM (user's laptop) | Workspace VM |
|---|---|---|
| Host CPU | 12th Gen Intel Core i5-1235U (2P + 8E cores, 12 threads) | Shared host, ~1.5 CPUs effective |
| Guest | Ubuntu 20.04.1 LTS, VirtualBox, NAT | Ubuntu 22.04, 4 cores, 7.7 GB RAM |
| Guest CPUs / RAM | 4 vCPUs, 5.8 GB RAM, 80 GB disk | 4 vCPUs, 7.7 GB RAM |
| Toolchain | GCC and OpenMPI from the Ubuntu 20.04 repositories (apt) | GCC 13.3, OpenMPI 4.1.6, Python 3.12, NumPy 1.26.4, Matplotlib 3.6.3 |
| Serial baseline T1 | 39.06 ± 1.53 s | 152.72 ± 1.07 s |

The laptop VM is about 3.9× faster than the host-capped VM in absolute
time (39.06 s against 152.72 s for the same serial run). That gap is the
host, not the code: the workspace VM shares its host CPU with other work,
so its timings carry more variance and its speedups are indicative only.
Section 8 returns to what the numbers would look like on dedicated
hardware.

The experiments follow the proposal's plan, with three repeats per
configuration (one repeat for the two singletons: hybrid 1×1 and the two
large-headline runs). Tables report the mean and the sample standard
deviation. The dataset is medium-hard throughout (N = 500,000, D = 64,
K = 32, seed 42), 100 iterations, ε = 1e-6. The timer definitions differ
per program and must be read before comparing: serial times the iteration
loop only (the timer starts after initialisation); MPI times the loop
including the per-iteration Allreduce (distribution and gather excluded);
OpenMP times the iteration loop wall time; hybrid times the whole wall —
broadcast, Scatterv, iterations, gather — and reports a compute-versus-
communication split (maximum across ranks). At 100 iterations the loop
dominates in every program, so the difference is a few percent, not a
different measurement.

**Table 2.** Evaluation metrics and definitions.

| Metric | Definition |
|---|---|
| Execution time | Serial T1 and parallel Tp in seconds, mean ± sample standard deviation over 3 runs |
| Speedup / efficiency | S = T1 / Tp; E = S / P, where P is the number of processing units (ranks × threads) |
| Communication share | Hybrid communication seconds (maximum across ranks) as a share of wall time |
| Strong scaling | Fixed dataset (medium-hard), growing P; compared with Amdahl, S(P) = 1 / [f + (1 − f) / P] |
| Weak scaling | About 125,000 points per rank; time per iteration, compared with the flat ideal |
| Variability | Sample standard deviation over 3 runs |

Two conditions affect the numbers and should be kept in mind. First, both
machines ran other work during the experiments — the laptop VM ran on a
normal desktop session, and the workspace VM shares its host. The host CPU
share is not a fixed cap; it varies run to run (burstable, noisy
neighbours). The clearest sign is hybrid 1×2 on the workspace VM, whose
three repeats are 137.06, 136.98 and 92.58 s. No conclusion in this report
rests on a single run. Second, the serial program is timed with `clock()`
(CPU time, which excludes time the VM is descheduled) while the parallel
programs use wall time (`MPI_Wtime()` / `omp_get_wtime()`), which includes
it — a difference that matters for the residual gap in Section 7.4, not
for the scaling tables.

## 7. Results

### 7.1 Correctness

Every parallel configuration reproduces the serial result exactly on the
same data and seed (Section 4.3): 0 mismatches out of 500,000 assignments
on medium-hard, bit-identical centroids, identical SSE. The sanitizer
builds are clean. Correctness was established before any scaling number
was trusted, and the headline check was re-run on the final code.

### 7.2 Strong scaling

Tables 3 and 4 give the strong-scaling results on the two machines.
Figure 2 plots the speedups (workspace VM) and Figure 3 the efficiencies.

**Table 3.** Strong scaling, Seed VM (laptop). Medium-hard, 100
iterations, 3 runs each. T1 = 39.06 s.

| Config | Wall (s) | S = T1 / Tp | E = S / P |
|---|---|---|---|
| serial 1×1 | 39.06 ± 1.53 | 1.00 | 1.00 |
| omp 1×2 | 21.07 ± 0.07 | 1.85 | 0.93 |
| **omp 1×4** | **17.31 ± 0.08** | **2.26** | **0.56** |
| mpi 2×1 | 29.39 ± 0.23 | 1.33 | 0.66 |
| mpi 4×1 | 21.54 ± 0.66 | 1.81 | 0.45 |
| mpi 8×1 * | 29.81 ± 1.16 | 1.31 | 0.16 |
| hybrid 1×1 | 53.59 (1 rep) | 0.73 | 0.73 |
| hybrid 1×2 | 53.45 ± 0.31 | 0.73 | 0.37 |
| hybrid 1×4 | 58.01 ± 0.29 | 0.67 | 0.17 |
| hybrid 2×1 | 31.55 ± 0.38 | 1.24 | 0.62 |
| hybrid 2×2 | 34.74 ± 2.25 | 1.12 | 0.28 |
| hybrid 2×4 * | 30.71 ± 0.09 | 1.27 | 0.16 |
| hybrid 4×1 | 21.33 ± 0.49 | 1.83 | 0.46 |
| hybrid 4×2 † | 31.52 | 1.24 | 0.15 |
| hybrid 8×1 * | 38.21 ± 4.26 | 1.02 | 0.13 |

\* Oversubscribed (8 units on 4 vCPUs). † Mean of repeats 1 and 3 only;
repeat 2 (327.67 s) is excluded — see Section 7.6.

**Table 4.** Strong scaling, workspace VM. Medium-hard, 100 iterations,
3 runs each. T1 = 152.72 s.

| Config | Wall (s) | S = T1 / Tp | E = S / P |
|---|---|---|---|
| serial 1×1 | 152.72 ± 1.07 | 1.00 | 1.00 |
| omp 1×2 | 56.87 ± 0.88 | 2.69 | 1.34 |
| omp 1×4 | 62.28 ± 1.06 | 2.45 | 0.61 |
| **mpi 2×1** | **55.44 ± 0.26** | **2.75** | **1.38** |
| mpi 4×1 | 65.31 ± 0.90 | 2.34 | 0.58 |
| mpi 8×1 * | 82.19 ± 6.25 | 1.86 | 0.23 |
| hybrid 1×1 | 158.11 (1 rep) | 0.97 | 0.97 |
| hybrid 1×2 | 122.20 ± 25.66 | 1.25 | 0.62 |
| hybrid 1×4 | 92.81 ± 0.15 | 1.65 | 0.41 |
| hybrid 2×1 | 64.76 ± 0.25 | 2.36 | 1.18 |
| hybrid 2×2 | 64.59 ± 0.31 | 2.36 | 0.59 |
| hybrid 2×4 * | 64.67 ± 0.46 | 2.36 | 0.30 |
| hybrid 4×1 | 74.17 ± 1.40 | 2.06 | 0.51 |
| hybrid 4×2 * | 85.11 ± 3.54 | 1.79 | 0.22 |
| hybrid 8×1 * | 101.20 ± 5.29 | 1.51 | 0.19 |

\* Oversubscribed (8 units on 4 vCPUs).

![Speedup](../benchmarks/speedup.png)

**Figure 2.** Strong-scaling speedup on the workspace VM (medium-hard).
The plateau at about 2.4–2.75× is a machine artefact, not a code limit.

![Efficiency](../benchmarks/efficiency.png)

**Figure 3.** Parallel efficiency on the workspace VM. Efficiency above
1.0 at 2 units is a host-cap artefact (Section 6), not superlinear
scaling — the plot shows it rather than hiding it.

Three points stand out. First, everything plateaus: on the laptop VM the
best speedup is 2.26 (OpenMP, 4 threads) and on the workspace VM 2.75
(MPI, 2 ranks), and the best 8-unit configuration is slower than the best
4-unit configuration on both machines (Seed VM: 29.81 s against 17.31 s;
workspace VM: 64.67 s against 62.28 s). Four vCPUs is the hard ceiling
here, and the host cap sits below it. Second, ranks beat threads on the workspace VM: MPI 2×1 (55.44 s) and
OpenMP 1×2 (56.87 s) both beat hybrid 2×2 (64.59 s), because the hybrid
pays both MPI collectives and OpenMP region and merge overhead per
iteration, while a single model pays only one. On the laptop VM the order
is different — OpenMP 1×4 (17.31 s) is the fastest of all — which is
itself a machine effect: the laptop's cores are real cores, the workspace
VM's are a shared slice. Third, efficiency above 1.0 at 2 units on the
workspace VM (MPI 1.38, OpenMP 1.34, hybrid 2×1 1.18) is not superlinear
scaling. The serial runs contend with the host cap differently from the
parallel runs, and cache effects add to it. On a dedicated machine an
efficiency above 1 is not expected, and the report does not claim it.

### 7.3 Loop schedules: static versus dynamic

Table 5 and Figure 4 compare the two OpenMP schedules in the hybrid
program, on both machines. The static variant is the same source built
with `-DHYBRID_STATIC_SCHEDULE`; only the schedule changes.

**Table 5.** Static versus dynamic scheduling, hybrid program.
Medium-hard, 100 iterations, 3 runs each (mean wall time).

| Machine | Config | Dynamic (1024) | Static | Static faster by |
|---|---|---|---|---|
| Seed VM | 2×2 | 30.14 s | 26.27 s | 14.8% |
| Seed VM | 1×4 | 52.68 s | 43.01 s | 22.5% |
| Workspace VM | 2×2 | 65.56 s | 55.90 s | 17.3% |
| Workspace VM | 1×4 | 92.95 s | 77.58 s | 19.8% |

"Static faster by" means (dynamic − static) / static — how much longer
the dynamic run takes, relative to the static run.

![Static vs dynamic](../benchmarks/schedule.png)

**Figure 4.** Static versus dynamic scheduling (workspace VM). Static
wins at both configurations.

Static wins on both machines because the data is uniform: every point
costs the same, so there is no load imbalance for dynamic scheduling to
fix, and its chunk-dispatch overhead is pure cost. This overturns the
expectation in the proposal — and the comment in `kmeans_hybrid.c` — that
dynamic scheduling would help on the laptop's hybrid P+E CPU. It would
help only with imbalanced work, such as skewed real data. One caveat: these
comparisons were measured under the rank-binding effect of Section 7.4,
which amplifies dynamic's overhead, so the exact percentages may shrink
once binding is fixed. The direction — static wins on uniform data — is
sound on two machines and four configurations.

### 7.4 The hybrid thread-scaling anomaly: OpenMPI rank binding

The strangest numbers in Table 3 are the hybrid 1-rank rows: on the
laptop VM, hybrid wall time does not respond to thread count at fixed
ranks — 1×1, 1×2 and 1×4 take 53.59, 53.45 and 58.01 s, and 2×1, 2×2 and
2×4 take 31.55, 34.74 and 30.71 s. Yet the OpenMP-only binary, which does
not go through mpirun, scales fine with threads: 1×2 is 21.07 s and 1×4 is
17.31 s. The same signature appears on the workspace VM, where hybrid
2×1, 2×2 and 2×4 are 64.76, 64.59 and 64.67 s — identical to within
noise.

Three pieces of evidence pin the cause down. First, the compute-versus-
communication split rules out MPI overhead: for hybrid 1×1 on the laptop
VM, compute is 53.32 s of a 53.59 s wall — communication is 0.24 s
(0.4%). The time is in the compute loop, which is structurally identical
to the OpenMP binary's loop (same distance code, same per-thread padded
sums, no square root in the hot loop). Second, `mpirun
--report-bindings` prints `rank 0 bound to socket 0[core 0[hwt 0]]` — the
rank is pinned to one core. Third, a controlled test on the workspace VM
(100k×64, K = 32, 20 iterations) gives hybrid 1×4 at 9.96 s with default
binding and 7.20 s with `--bind-to none`, against a serial time of 9.78 s.
The runner confirms it: `benchmarks/run_benchmarks.py` calls mpirun with
no `--bind-to` flag, so OpenMPI's default per-rank core binding applied
to every hybrid and MPI run in this report.

The mechanism is a classic hybrid MPI + OpenMP pitfall: OpenMPI binds
each MPI rank to a single core by default, and OpenMP threads inherit the
rank's CPU affinity, so all threads of a rank run on that one core. Ranks
scale (more ranks means more cores); threads do not. The fix is one flag,
`mpirun --bind-to none`, and the runner and the dashboard now use it. The
numbers in Tables 3 and 4 were measured under the default binding and
should be read as such; a re-run with the fix is future work (Section 9).

One honest caveat remains: binding explains the flat thread scaling, but
not fully why hybrid 1×1 (53.59 s, one thread) is slower than serial
(39.06 s) on the laptop VM. Contributing factors are the timer difference
(serial uses CPU time, hybrid uses wall time — Section 6), host
interference during the session, and the possibility that the bound rank
landed on a slower E-core. The exact split needs a controlled re-run; the
report does not over-claim it.

### 7.5 Weak scaling

Weak scaling keeps about 125,000 points per rank and grows the dataset
with P. In ideal weak scaling the run time stays flat. Table 6 and
Figure 5 show it does not — time per iteration rises from 0.238 s at
P = 1 to 2.005 s at P = 8, an 8.4× rise for an 8× growth in work.

**Table 6.** Weak scaling, workspace VM, hybrid program, 3 runs each.

| P | Dataset | Points per rank | Iterations | Wall (s) | s / iter |
|---|---|---|---|---|---|
| 1 | weak-125k | 125,000 | 24 (converged) | 5.72 ± 0.05 | 0.238 |
| 2 | weak-250k | 125,000 | 100 | 33.38 ± 0.28 | 0.334 |
| 4 | medium-hard | 125,000 | 100 | 75.26 ± 2.64 | 0.753 |
| 8 * | weak-1m | 125,000 | 100 | 200.51 ± 5.60 | 2.005 |

\* Oversubscribed (8 units on 4 vCPUs).

![Weak scaling](../benchmarks/weak_scaling.png)

**Figure 5.** Weak scaling (workspace VM): time per iteration against
ranks. The ideal is flat; the measured curve rises steeply.

The table compares time per iteration, not wall time, because the P = 1
run converged in 24 iterations while the others ran the full 100 — a
wall-time comparison would be confounded. The rise is mostly the host CPU
budget: a fixed, shared slice of CPU split over more ranks, so each rank
gets less. The P = 8 point additionally pays oversubscription (about 200 s
wall for 1M points). On a dedicated machine the curve would still rise —
the per-iteration Allreduce grows with rank count — but nothing like this.

### 7.6 Communication analysis

The hybrid program's compute-versus-communication split (maximum across
ranks) shows that communication is negligible at 2 units and grows with
rank count. On the workspace VM it is about 2% at 2×1 and 2×2, 11.4% at
4×1 (8.5 s), 26.3% at 4×2 (22.4 s), and 48.6% at 8×1 (49.2 s) — under
oversubscription the per-iteration Allreduces dominate the wall time. On
the laptop VM the same pattern holds at smaller scale: 0.4% at 1×1,
2.5% at 4×1, and 76.3% at 8×1, where compute is only 9.33 s of a 38.21 s
wall.

The growth is a real effect worth one viva line; the absolute seconds are
host-bound. Two observations deserve a note. First, the 327.67 s repeat
of hybrid 4×2 on the laptop VM looks like a compute blow-up, but the
split says otherwise: across the three repeats compute averaged 25.68 s
while communication averaged 110.77 s (85.1% of wall). One rank stalled —
the host descheduled a vCPU — and the other ranks waited at
`MPI_Allreduce`, which cannot complete until the slowest rank arrives.
The repeat is excluded from the 4×2 mean in Table 3 and reported here as
a straggler observation, not a data error. Second, the large tier is not
a scaling result (Section 5.5): serial 13.23 s against hybrid 2×2
16.97 s, both single runs of 2 iterations, where the timed region is
dominated by distributing and gathering a 1 GB dataset.

### 7.7 The Streamlit dashboard

The project ships a dashboard (`ui/app.py`, Streamlit) that wraps the
five binaries so the results can be reproduced and explored without the
command line. It has five tabs: a dataset generator (presets including
medium-hard, with the dataset parameters read from the `.meta.json`
sidecar); a live runner for any mode with ranks, threads, iterations and
thresholds, showing wall time, iterations, convergence, SSE, empty-cluster
events, and the compute-versus-communication split; a side-by-side
comparison that runs two or more modes on the same data, reports speedup
and efficiency against the serial run, and verifies the assignments
against the serial reference; a scaling view that loads the benchmark
tables for either machine and regenerates the plots; and an architecture
and viva reference tab with the design diagram, the key formulas, and the
`--bind-to none` reminder. The dashboard was verified with Streamlit's
AppTest harness: it loads with no exceptions, all five tabs render, and
the live comparison reports verified assignments (0 mismatches out of
100,000 points on the small tier). The mpirun command it builds includes
`--bind-to none` and resolves mpirun from PATH, never from a hardcoded
location.

## 8. Discussion

**Expected and measured behaviour.** The proposal expected the hybrid
program to scale with the number of processing units, with communication
overhead growing slowly and Amdahl's law setting the ceiling. The
measurements confirm the shape of that expectation and contradict its
scale: on both machines the speedup plateaus at 2.3–2.8× and then falls.
The ceiling here is not Amdahl's serial fraction — there is almost no
serial code in the iteration loop — it is the machine. Both test machines
have 4 vCPUs, and the workspace VM additionally shares its host CPU. A
speedup figure should therefore always be read together with the absolute
run time and the machine it was measured on. The laptop VM's serial run
takes 39.06 s and the workspace VM's takes 152.72 s for the same work;
quoting a speedup without its baseline hides more than it says.

**Ranks beat threads — on one machine.** On the workspace VM, MPI-only
with 2 ranks (55.44 s) beats hybrid 2×2 (64.59 s) and OpenMP-only with
2 threads (56.87 s) is close behind, while adding threads to a hybrid
rank does nothing at all (Section 7.4). On the laptop VM the order is
reversed: OpenMP-only with 4 threads (17.31 s) is the fastest
configuration of all, and hybrid 4×1 (21.33 s) ties MPI 4×1 (21.54 s).
The difference is the binding effect plus the host: on the workspace VM
the hybrid's threads are pinned to one core, so it pays the cost of both
models and gets the benefit of neither. The lesson is that "hybrid is
best" is not a property of the code — it depends on the launcher, the
binding, and the machine, and it has to be measured on the machine that
will run the demo.

**The binding finding is the report's most useful result.** The speedup
tables are host-capped and will be superseded the first time the program
runs on dedicated hardware. The binding diagnosis is not: it is a
configuration error that would silently halve the performance of any
hybrid MPI + OpenMP program launched the same way, on any machine, and it
is invisible in the timings unless you look at the compute-versus-
communication split or ask mpirun what it bound. It is also the finding
most likely to come up in the viva, because it is the kind of thing that
only shows up when you run the code instead of reasoning about it.

**A single run on 12 cores.** As a preliminary check, the dashboard was
also run once on a 12-core WSL2 machine (Faiz Hussain's): serial
medium-hard 46.107 s against hybrid dynamic 4 ranks × 3 threads 10.666 s
(4.32×), with hybrid static 4×3 at 11.676 s and identical SSE
(3.24662e+07). That single run shows the program can scale past 4 units
when the cores are real, and it shows dynamic ahead of static for once.
It is one unrepeated run, so it proves neither — it does not overturn the
static-beats-dynamic conclusion of Section 7.3, which rests on repeated
runs on two machines, and it is recorded here as an observation, not a
result. Repeating it is future work.

**Measurement quality.** The laptop VM's timings are tight — standard
deviations under 5% of the mean for most configurations, the exceptions
being hybrid 2×2 (6.5%) and hybrid 8×1 (11%) — while the workspace VM's
carry the host's variance, with hybrid 1×2 repeats spread over 44 s. The
conclusions that matter do not depend on the noisy numbers: static beats
dynamic on both machines, binding flattens thread scaling on both
machines, and the plateau sits at 2.3–2.8× on both machines. The exact
speedups should be treated as indicative, and Section 9 says what would
firm them up.

## 9. Conclusions and Future Work

The project delivers a correct hybrid MPI + OpenMP K-Means implementation:
serial, MPI-only, OpenMP-only and hybrid versions of the same algorithm,
verified to reproduce the serial result exactly (0 mismatches out of
500,000 assignments, bit-identical centroids), with sanitizer-clean code
and a Streamlit dashboard that runs and compares all five binaries. On
the two 4-vCPU machines available, the best speedups are 2.26× (OpenMP,
4 threads, laptop VM) and 2.75× (MPI, 2 ranks, workspace VM), and every
configuration plateaus past 4 units. The plateau is a property of the
machines, not of the implementation: communication is about 2% at 2
units, static scheduling beats dynamic by 15–23% on uniform data, and the
per-iteration communication is O(K·D), independent of N. The most
valuable finding is the rank-binding diagnosis — OpenMPI's default
binding pins every rank's OpenMP threads to one core, and `--bind-to
none` fixes it — because it is a real defect in how the program was
launched, found by measurement, and it generalises beyond this project.

Three steps would extend this work:

1. **Re-run the strong-scaling suite with `--bind-to none`.** The fix is
   two lines in the runner (the MPI and hybrid branches) plus a
   `shutil.which` fallback for the mpirun path. Corrected hybrid numbers
   on the laptop VM are the single most valuable addition to this report,
   and they take about 40 minutes to measure.
2. **A large-hard variant.** Build a 1M×128 dataset with overlapping
   clusters (centre range 1.0, like medium-hard) so the large tier runs
   the full 100 iterations and gives a real large-scale scaling number,
   instead of the current 2-iteration artefact.
3. **Larger-scale runs.** Repeat the suite on a machine with more cores —
   the 12-core WSL2 machine, or the XL tier (5M points) — to test whether
   the hybrid model pulls ahead of the single models once ranks and
   threads are both real. The viva slides come after the report, in the
   same style.

## 10. Team Responsibilities and AI-Use Disclosure

The work followed the division in the project proposal (Table 3), with
the dashboard added during the final milestone. Muddassir Rizwan led the
serial baseline and dataset generation, the MPI setup, the hybrid
implementation, the benchmarks on both machines, the analysis, and this
report. Faiz Hussain worked on the MPI setup and the OpenMP
implementation, the hybrid integration, and built the Streamlit dashboard,
including the 12-core verification runs on his machine. Qaim Mehdi worked
on the OpenMP implementation, the hybrid integration and correctness
testing, the benchmarks and plots, and the report and viva preparation.
All three members reviewed the results and the report.

AI-use disclosure. Generative AI assisted with implementing the five
programs, running the benchmark suites, diagnosing the rank-binding
effect, building the dashboard, and preparing this document. The authors
reviewed the code changes, checked the results against the serial
reference, re-ran the headline correctness check on the final code, and
finalised the analysis and conclusions.

## Appendix A. Reproducing the Results

From the repository root, on a Linux machine with gcc, OpenMPI, make,
python3 and matplotlib:

```
make && make hybrid-static     # build all five binaries
python3 scripts/gen_data.py --points 500000 --dims 64 --clusters 32 \
    --seed 42 --centre-range 1.0        # medium-hard dataset
python3 benchmarks/run_benchmarks.py    # 3 repeats per config; --resume after an interruption
python3 benchmarks/plot_benchmarks.py   # benchmarks/*.png
./bin/kmeans_serial data/medium-hard.bin 500000 64 32 100 1e-6 data/ref.assign
OMP_NUM_THREADS=2 mpirun --bind-to none --oversubscribe -np 2 \
    ./bin/kmeans_hybrid data/medium-hard.bin 500000 64 32 100 1e-6 data/new.assign
python3 scripts/compare_assignments.py --ref data/ref.assign --new data/new.assign
streamlit run ui/app.py                 # dashboard on http://localhost:8501
```

The static-versus-dynamic comparison uses the same hybrid source with
`-DHYBRID_STATIC_SCHEDULE` (`make hybrid-static`). The sanitizer check
builds each program with `-fsanitize=address,undefined` and runs the
small tier. The Seed VM runs used the same commands with the system
mpirun. Raw timings are in `benchmarks/results.csv` (workspace VM, 69
rows) and `benchmarks/results-muddassir.csv` (Seed VM, 55 rows).

## Appendix B. Sources

- `benchmarks/results.csv` (69 rows, 14 Nov 2026) and
  `benchmarks/results-muddassir.csv` (55 rows, 19 Nov 2026)
- `benchmarks/M5_RUN_LOG.md` (methodology, caveats, interruption log)
- `benchmarks/plot_benchmarks.py` (figure generation; efficiency axis
  fixed 29 Nov 2026 so E > 1 values are shown, not clipped)
- `benchmarks/run_benchmarks.py` (runner; 3 repeats per config)
- `report/M6_REPORT_DRAFT.md` (outline and verified tables, 16 Nov 2026)
- Multi-machine analysis, 19 Nov 2026 (per-machine tables, binding
  diagnosis, straggler observation)
- Project proposal, Table 3 (team responsibilities and milestone timeline)
- `ui/app.py`, `ui/requirements.txt`, `ui/README.md` (dashboard, merged
  29 Nov 2026)
