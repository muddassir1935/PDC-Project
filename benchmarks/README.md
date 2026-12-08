# benchmarks/ — Benchmark Runner & Team-Machine Results

## Committed Result CSVs

Only team-machine benchmark runs are committed to the repository (one CSV per machine):

| File | Machine | Rows | Experiments / Configurations |
|---|---|---:|---|
| `results-muddassir.csv` | Seed Ubuntu VM (i5-1235U, 4 vCPUs, 5.8 GB RAM) | 55 | Strong scaling (`medium-hard`, 1–8 units, 3 repeats; 1 repeat for hybrid 1×1) + static vs dynamic (`1×4`, `2×2`) |
| `results-faiz.csv` | Faiz WSL2 Ubuntu 22.04 (i5-1235U, 12 vCPUs, 7.6 GiB RAM) | 103 | `WEAK` (12) + `LARGE-HARD` (24) + `XL` (24) + `STRONG` (43), 3 repeats per config (1 repeat for hybrid 1×1), with `mpirun --bind-to none` |

## Benchmark Runner (`run_benchmarks.py`)

Run experiments incrementally (rows are flushed after each run):

```bash
python3 benchmarks/run_benchmarks.py --only <GROUP> --repeats 3 --csv /tmp/repro.csv
```

Options:
- `--only` — `STRONG` | `WEAK` | `LARGE` | `STATIC` | `LARGE-HARD` | `XL` | `ALL` (default: `ALL`)
- `--repeats` — number of repeats per configuration (default: `3`)
- `--resume` — skip configurations already completed in the target `--csv`
- `--csv` — output CSV path (use a fresh file for a clean reproduction run)
- `--cores` — core count used to set the `oversubscribed` column (default: detected CPU count)

## Figures

Scaling and scheduling figures are included directly in [report/PDC_Project_Report.pdf](../report/PDC_Project_Report.pdf) rather than committed as standalone PNG files in `benchmarks/`.
