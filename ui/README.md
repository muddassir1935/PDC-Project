# PDC K-Means Streamlit Dashboard (`ui/`)

Interactive Streamlit dashboard that wraps the compiled C binaries (`bin/kmeans_*`) and project scripts (`scripts/`, `benchmarks/`) via `subprocess`. It does **not** modify any C code or timing logic — all timings are measured inside the C programs via `MPI_Wtime()` / `omp_get_wtime()` / `clock()`.

---

## Setup on WSL2 (Ubuntu on Windows)

Run all commands below **inside your WSL2 Ubuntu terminal** (not Windows PowerShell).

### 1. Clone the repository
```bash
cd ~
git clone https://github.com/muddassir1935/PDC-Project.git
cd PDC-Project
git log --oneline -1
```

### 2. Install C/MPI build tools and pip
```bash
sudo apt update
sudo apt install -y gcc openmpi-bin libopenmpi-dev make python3-pip
which gcc mpicc mpirun
```
All three (`gcc`, `mpicc`, `mpirun`) must resolve to valid paths.

### 3. Install Python UI dependencies
First check your Python version:
```bash
python3 --version
```

- **Python 3.8 – 3.11 (e.g. Ubuntu 22.04):**
  ```bash
  pip install -r ui/requirements.txt
  ```
- **Python 3.12+ (e.g. Ubuntu 24.04):**
  ```bash
  pip install streamlit pandas plotly numpy matplotlib
  ```

### 4. Build all 5 C binaries
> **Note:** `make all` alone does **not** build `kmeans_hybrid_static`. You must run both targets:

```bash
make all && make hybrid-static
ls bin/
```
Verify all 5 binaries exist:
`kmeans_serial`, `kmeans_omp`, `kmeans_mpi`, `kmeans_hybrid`, `kmeans_hybrid_static`.

### 5. Generate the `medium-hard` dataset
```bash
python3 scripts/gen_data.py --points 500000 --dims 64 --clusters 32 --seed 42 --centre-range 1.0 --out data/medium-hard.bin
ls -lh data/medium-hard.bin*
```
Confirm both `data/medium-hard.bin` and `data/medium-hard.bin.meta.json` exist.

### 6. Smoke test the toolchain
```bash
./bin/kmeans_serial data/medium-hard.bin 500000 64 32 2 1e-6
OMP_NUM_THREADS=2 mpirun --bind-to none --oversubscribe -np 2 ./bin/kmeans_hybrid data/medium-hard.bin 500000 64 32 2 1e-6
```
Both runs should print the same SSE.

> **Why `--bind-to none`?** OpenMPI binds each rank to a single CPU core by default, which pins all OpenMP threads inside a rank onto that same core and makes thread scaling flat. Passing `--bind-to none` allows OpenMP threads to spread across cores properly.

### 7. Launch the Dashboard
```bash
streamlit run ui/app.py
```
WSL2 forwards `localhost` to Windows automatically — open **`http://localhost:8501`** directly in Windows Chrome or Edge.
