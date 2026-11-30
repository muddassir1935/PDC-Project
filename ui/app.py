#!/usr/bin/env python3
"""Streamlit Dashboard for Parallel K-Means Clustering (Hybrid MPI + OpenMP).

This UI is a lightweight wrapper around the existing C binaries in bin/ and
helper scripts in scripts/ and benchmarks/. It does not perform K-Means in
Python: every run executes the compiled C binary via subprocess and parses
its stdout, so all reported timings come directly from the C implementation.

Run from the repository root inside WSL2 / Linux:
    streamlit run ui/app.py
"""

from __future__ import annotations

import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = REPO_ROOT / "bin"
DATA_DIR = REPO_ROOT / "data"
SCRIPTS_DIR = REPO_ROOT / "scripts"
BENCH_DIR = REPO_ROOT / "benchmarks"
UI_ASSETS_DIR = REPO_ROOT / "ui" / "assets"

ALL_BINARIES = [
    "kmeans_serial",
    "kmeans_omp",
    "kmeans_mpi",
    "kmeans_hybrid",
    "kmeans_hybrid_static",
]

MODE_CONFIG: Dict[str, Dict[str, Any]] = {
    "Serial": {
        "binary": "kmeans_serial",
        "uses_mpi": False,
        "uses_omp": False,
        "is_hybrid": False,
        "slug": "serial",
    },
    "OpenMP": {
        "binary": "kmeans_omp",
        "uses_mpi": False,
        "uses_omp": True,
        "is_hybrid": False,
        "slug": "omp",
    },
    "MPI": {
        "binary": "kmeans_mpi",
        "uses_mpi": True,
        "uses_omp": False,
        "is_hybrid": False,
        "slug": "mpi",
    },
    "Hybrid Dynamic(1024)": {
        "binary": "kmeans_hybrid",
        "uses_mpi": True,
        "uses_omp": True,
        "is_hybrid": True,
        "slug": "hybrid_dynamic",
    },
    "Hybrid Static": {
        "binary": "kmeans_hybrid_static",
        "uses_mpi": True,
        "uses_omp": True,
        "is_hybrid": True,
        "slug": "hybrid_static",
    },
}

DATASET_PRESETS: Dict[str, Dict[str, Any]] = {
    "Small (100k x 16, K=8)": {
        "points": 100_000,
        "dims": 16,
        "clusters": 8,
        "centre_range": 10.0,
        "noise_std": 1.0,
        "seed": 42,
        "filename": "small.bin",
    },
    "Medium (500k x 64, K=32)": {
        "points": 500_000,
        "dims": 64,
        "clusters": 32,
        "centre_range": 10.0,
        "noise_std": 1.0,
        "seed": 42,
        "filename": "medium.bin",
    },
    "Medium-Hard (500k x 64, K=32, R=1.0)": {
        "points": 500_000,
        "dims": 64,
        "clusters": 32,
        "centre_range": 1.0,
        "noise_std": 1.0,
        "seed": 42,
        "filename": "medium-hard.bin",
    },
    "Large (1M x 128, K=64)": {
        "points": 1_000_000,
        "dims": 128,
        "clusters": 64,
        "centre_range": 10.0,
        "noise_std": 1.0,
        "seed": 42,
        "filename": "large.bin",
    },
}

# Generous timeout (10 minutes) because a single medium-hard serial run
# can take 30-160 seconds depending on the host CPU.
SUBPROCESS_TIMEOUT_S = 600


# ---------------------------------------------------------------------------
# Helper Functions (Subprocess, Parsing, Metadata)
# ---------------------------------------------------------------------------
def format_command(cmd: List[str], env_prefix: Optional[Dict[str, str]] = None) -> str:
    """Return a clean, copy-pasteable shell string for display."""
    parts: List[str] = []
    if env_prefix:
        for k, v in env_prefix.items():
            parts.append(f"{k}={v}")
    parts.extend(shlex.quote(str(arg)) for arg in cmd)
    return " ".join(parts)


def run_subprocess(
    cmd: List[str],
    env_overrides: Optional[Dict[str, str]] = None,
    timeout: int = SUBPROCESS_TIMEOUT_S,
) -> Dict[str, Any]:
    """Run a command safely from REPO_ROOT without raising raw tracebacks."""
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)

    cmd_display = format_command(cmd, env_overrides)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "command": cmd_display,
            "error": None
            if proc.returncode == 0
            else (proc.stderr.strip() or f"Process exited with code {proc.returncode}"),
        }
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "returncode": -1,
            "stdout": "",
            "stderr": str(exc),
            "command": cmd_display,
            "error": f"Executable not found: {cmd[0]}. Check your toolchain setup.",
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "returncode": -1,
            "stdout": "",
            "stderr": "",
            "command": cmd_display,
            "error": f"Command timed out after {timeout} seconds.",
        }
    except Exception as exc:  # pragma: no cover - defensive fallback
        return {
            "ok": False,
            "returncode": -1,
            "stdout": "",
            "stderr": str(exc),
            "command": cmd_display,
            "error": f"Unexpected error: {exc}",
        }


def get_binary_path(binary_name: str) -> Path:
    """Return the path to a compiled binary in bin/ (supports .exe on Windows)."""
    direct = BIN_DIR / binary_name
    if direct.exists():
        return direct
    exe_variant = BIN_DIR / f"{binary_name}.exe"
    if exe_variant.exists():
        return exe_variant
    return direct


def list_datasets() -> List[Path]:
    """Return sorted list of .bin dataset files inside data/."""
    if not DATA_DIR.exists():
        return []
    return sorted(DATA_DIR.glob("*.bin"))


def load_dataset_meta(bin_path: Path) -> Optional[Dict[str, Any]]:
    """Load <file>.meta.json if present and valid; return None otherwise."""
    meta_path = Path(f"{bin_path}.meta.json")
    if not meta_path.exists():
        return None
    try:
        with meta_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        # Support both gen_data.py keys (points/dims/clusters) and N/D/K aliases.
        n = raw.get("points", raw.get("N"))
        d = raw.get("dims", raw.get("D"))
        k = raw.get("clusters", raw.get("K"))
        if n is None or d is None or k is None:
            return None
        return {
            "N": int(n),
            "D": int(d),
            "K": int(k),
            "seed": raw.get("seed"),
            "centre_range": raw.get("centre_range"),
            "noise_std": raw.get("noise_std"),
            "raw": raw,
        }
    except Exception:
        return None


def parse_kmeans_output(stdout: str) -> Dict[str, Any]:
    """Parse KPI metrics, compute/comm split, and cluster counts from C stdout."""
    parsed: Dict[str, Any] = {
        "wall_s": None,
        "iterations": None,
        "converged": None,
        "shift": None,
        "sse": None,
        "empty_events": None,
        "compute_s": None,
        "comm_s": None,
        "comm_pct": None,
        "cluster_counts": [],
    }

    # Matches: "time: 12.345 s", "time (wall): 12.345 s", "time: 12.345 s (...)"
    m_time = re.search(r"time(?:\s*\(wall\))?:\s*([0-9]+(?:\.[0-9]+)?)\s*s", stdout)
    if m_time:
        parsed["wall_s"] = float(m_time.group(1))

    m_iter = re.search(
        r"iterations:\s*(\d+)\s+converged:\s*(yes|no)\s+final max centroid shift:\s*([0-9.eE+-]+)",
        stdout,
    )
    if m_iter:
        parsed["iterations"] = int(m_iter.group(1))
        parsed["converged"] = m_iter.group(2).lower() == "yes"
        parsed["shift"] = float(m_iter.group(3))

    m_sse = re.search(
        r"SSE:\s*([0-9.eE+-]+)\s+empty-cluster events:\s*(\d+)",
        stdout,
    )
    if m_sse:
        parsed["sse"] = float(m_sse.group(1))
        parsed["empty_events"] = int(m_sse.group(2))

    # Hybrid binary line:
    # "compute: X s  communication: Y s (Z% of wall; max across ranks)"
    m_split = re.search(
        r"compute:\s*([0-9]+(?:\.[0-9]+)?)\s*s\s+communication:\s*([0-9]+(?:\.[0-9]+)?)\s*s\s*\(([0-9]+(?:\.[0-9]+)?)%",
        stdout,
    )
    if m_split:
        parsed["compute_s"] = float(m_split.group(1))
        parsed["comm_s"] = float(m_split.group(2))
        parsed["comm_pct"] = float(m_split.group(3))

    m_counts = re.search(r"cluster counts:\s*([0-9 ]+)", stdout)
    if m_counts:
        parsed["cluster_counts"] = [int(x) for x in m_counts.group(1).split()]

    return parsed


def build_kmeans_command(
    mode: str,
    datafile: Path,
    n: int,
    d: int,
    k: int,
    max_iters: int,
    epsilon: str,
    ranks: int,
    threads: int,
    oversubscribe: bool,
    assign_file: Optional[Path] = None,
) -> Tuple[Optional[List[str]], Dict[str, str], Optional[str]]:
    """Build the exact CLI command + env vars for the selected K-Means mode."""
    cfg = MODE_CONFIG[mode]
    bin_path = get_binary_path(cfg["binary"])
    if not bin_path.exists():
        return (
            None,
            {},
            f"Binary `{bin_path.relative_to(REPO_ROOT)}` is not built yet. "
            "Click 'Build All' in the sidebar first.",
        )

    rel_bin = str(bin_path.relative_to(REPO_ROOT))
    rel_data = str(datafile.relative_to(REPO_ROOT))
    base_args = [rel_bin, rel_data, str(n), str(d), str(k), str(max_iters), str(epsilon)]
    if assign_file is not None:
        base_args.append(str(assign_file.relative_to(REPO_ROOT)))

    env_overrides: Dict[str, str] = {}
    if cfg["uses_omp"]:
        env_overrides["OMP_NUM_THREADS"] = str(threads)

    if cfg["uses_mpi"]:
        mpirun_path = shutil.which("mpirun")
        if not mpirun_path:
            return (
                None,
                env_overrides,
                "`mpirun` was not found in PATH. Install OpenMPI (`sudo apt install openmpi-bin libopenmpi-dev`).",
            )
        # --bind-to none is mandatory: OpenMPI defaults to binding each rank to
        # one core, which pins all OpenMP threads onto a single core and flattens scaling.
        # --allow-run-as-root is a no-op for non-root users (e.g. WSL) and lets the
        # dashboard work on machines that run as root (mpirun refuses otherwise).
        cmd = [mpirun_path, "--allow-run-as-root", "--bind-to", "none"]
        if oversubscribe:
            cmd.append("--oversubscribe")
        cmd.extend(["-np", str(ranks)])
        cmd.extend(base_args)
        return cmd, env_overrides, None

    return [f"./{rel_bin}" if os.name != "nt" else str(bin_path)] + base_args[1:], env_overrides, None


def verify_assignments(ref_path: Path, new_path: Path) -> Dict[str, Any]:
    """Run scripts/compare_assignments.py and parse mismatch counts."""
    script = SCRIPTS_DIR / "compare_assignments.py"
    cmd = [
        sys.executable,
        str(script.relative_to(REPO_ROOT)),
        "--ref",
        str(ref_path.relative_to(REPO_ROOT)),
        "--new",
        str(new_path.relative_to(REPO_ROOT)),
    ]
    res = run_subprocess(cmd, timeout=120)
    mismatches = None
    total_n = None
    m = re.search(r"assignments:\s*N=(\d+)\s+mismatches=(\d+)", res["stdout"])
    if m:
        total_n = int(m.group(1))
        mismatches = int(m.group(2))
    passed = res["ok"] and ("PASS" in res["stdout"])
    return {
        "passed": passed,
        "mismatches": mismatches,
        "total_n": total_n,
        "command": res["command"],
        "stdout": res["stdout"],
        "error": res["error"],
    }


def show_image(container: Any, img_path: Path, caption: Optional[str] = None) -> None:
    """Display an image across both Streamlit 1.37 (use_column_width) and 1.40+ (use_container_width)."""
    params = inspect.signature(container.image).parameters
    kwargs: Dict[str, Any] = {}
    if caption:
        kwargs["caption"] = caption
    if "use_container_width" in params:
        kwargs["use_container_width"] = True
    elif "use_column_width" in params:
        kwargs["use_column_width"] = True
    container.image(str(img_path), **kwargs)


def init_session_state() -> None:
    """Initialize all persistent session_state keys once."""
    defaults: Dict[str, Any] = {
        "is_running": False,
        "build_log": None,
        "gen_result": None,
        "last_run": None,
        "compare_results": None,
        "plot_regen_log": None,
        # Preset-controlled form values for Tab 1
        "gen_points": 500_000,
        "gen_dims": 64,
        "gen_clusters": 32,
        "gen_centre_range": 1.0,
        "gen_noise_std": 1.0,
        "gen_seed": 42,
        "gen_filename": "medium-hard.bin",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> Tuple[Optional[Path], Optional[int], Optional[int], Optional[int]]:
    """Render system status, build buttons, and active dataset selector."""
    st.sidebar.title("PDC K-Means Control")
    st.sidebar.caption("Hybrid MPI + OpenMP Dashboard")

    # 1. System & Toolchain Badges
    st.sidebar.subheader("System & Toolchain")
    nproc = os.cpu_count() or 1
    tools = {
        "gcc": shutil.which("gcc") is not None,
        "mpicc": shutil.which("mpicc") is not None,
        "mpirun": shutil.which("mpirun") is not None,
    }
    st.sidebar.markdown(
        f"**CPU Cores (`nproc`):** `{nproc}`  \n"
        f"{'✅' if tools['gcc'] else '❌'} `gcc` &nbsp; "
        f"{'✅' if tools['mpicc'] else '❌'} `mpicc` &nbsp; "
        f"{'✅' if tools['mpirun'] else '❌'} `mpirun`"
    )

    # 2. Binary Checklist
    st.sidebar.subheader("Compiled Binaries (`bin/`)")
    checklist_lines = []
    for name in ALL_BINARIES:
        exists = get_binary_path(name).exists()
        checklist_lines.append(f"{'✅' if exists else '❌'} `{name}`")
    st.sidebar.markdown("  \n".join(checklist_lines))

    # 3. Build / Clean Buttons
    col_b1, col_b2 = st.sidebar.columns(2)
    build_clicked = col_b1.button(
        "Build All",
        use_container_width=True,
        disabled=st.session_state["is_running"],
        help="Runs `make all && make hybrid-static`",
    )
    clean_clicked = col_b2.button(
        "Clean",
        use_container_width=True,
        disabled=st.session_state["is_running"],
        help="Runs `make clean`",
    )

    if build_clicked:
        st.session_state["is_running"] = True
        try:
            with st.sidebar.status("Building all 5 binaries...", expanded=True):
                r1 = run_subprocess(["make", "all"], timeout=180)
                r2 = run_subprocess(["make", "hybrid-static"], timeout=180)
            st.session_state["build_log"] = {
                "ok": r1["ok"] and r2["ok"],
                "command": f"{r1['command']} && {r2['command']}",
                "stdout": (r1["stdout"] + "\n" + r2["stdout"]).strip(),
                "error": r1["error"] or r2["error"],
            }
        finally:
            st.session_state["is_running"] = False
        st.rerun()

    if clean_clicked:
        st.session_state["is_running"] = True
        try:
            res = run_subprocess(["make", "clean"], timeout=60)
            st.session_state["build_log"] = res
        finally:
            st.session_state["is_running"] = False
        st.rerun()

    if st.session_state["build_log"]:
        blog = st.session_state["build_log"]
        if blog["ok"]:
            st.sidebar.success("Build / Clean succeeded.")
        else:
            st.sidebar.error(f"Build error: {blog['error']}")
        with st.sidebar.expander("Last Build Output"):
            st.code(blog["command"], language="bash")
            if blog["stdout"]:
                st.code(blog["stdout"], language="text")

    st.sidebar.divider()

    # 4. Active Dataset Selector
    st.sidebar.subheader("Active Dataset")
    datasets = list_datasets()
    if not datasets:
        st.sidebar.info("No `.bin` datasets found in `data/`. Generate a dataset in **Tab 1**.")
        return None, None, None, None

    dataset_names = [p.name for p in datasets]
    default_idx = dataset_names.index("medium-hard.bin") if "medium-hard.bin" in dataset_names else 0
    selected_name = st.sidebar.selectbox(
        "Select dataset (`data/*.bin`)",
        options=dataset_names,
        index=default_idx,
    )
    selected_path = DATA_DIR / selected_name
    size_mb = selected_path.stat().st_size / (1024 * 1024)
    meta = load_dataset_meta(selected_path)

    if meta is not None:
        st.sidebar.caption(
            f"**N** = {meta['N']:,} | **D** = {meta['D']} | **K** = {meta['K']}  \n"
            f"Size: {size_mb:.2f} MB (from `.meta.json`)"
        )
        return selected_path, meta["N"], meta["D"], meta["K"]

    # Fallback when .meta.json sidecar is missing — never crash.
    st.sidebar.warning(
        f"Missing `{selected_name}.meta.json`. Enter N, D, K manually below:"
    )
    n_manual = st.sidebar.number_input("Points (N)", min_value=1, value=100_000, step=10_000)
    d_manual = st.sidebar.number_input("Dimensions (D)", min_value=1, value=16, step=1)
    k_manual = st.sidebar.number_input("Clusters (K)", min_value=1, value=8, step=1)
    st.sidebar.caption(f"File size: {size_mb:.2f} MB")
    return selected_path, int(n_manual), int(d_manual), int(k_manual)


# ---------------------------------------------------------------------------
# Tab 1: Dataset Generator
# ---------------------------------------------------------------------------
def render_tab_generator() -> None:
    st.header("Dataset Generator")
    st.write("Generate reproducible binary `float64` datasets (each writes a `.meta.json` sidecar).")

    st.subheader("Quick Presets")
    pcols = st.columns(len(DATASET_PRESETS))
    for col, (label, preset) in zip(pcols, DATASET_PRESETS.items()):
        if col.button(label, use_container_width=True, disabled=st.session_state["is_running"]):
            st.session_state["gen_points"] = preset["points"]
            st.session_state["gen_dims"] = preset["dims"]
            st.session_state["gen_clusters"] = preset["clusters"]
            st.session_state["gen_centre_range"] = preset["centre_range"]
            st.session_state["gen_noise_std"] = preset["noise_std"]
            st.session_state["gen_seed"] = preset["seed"]
            st.session_state["gen_filename"] = preset["filename"]
            st.rerun()

    st.subheader("Parameters")
    c1, c2, c3 = st.columns(3)
    points = c1.number_input("Points (N)", min_value=10, step=10_000, key="gen_points")
    dims = c2.number_input("Dimensions (D)", min_value=1, step=1, key="gen_dims")
    clusters = c3.number_input("Clusters (K)", min_value=1, step=1, key="gen_clusters")

    c4, c5, c6 = st.columns(3)
    centre_range = c4.number_input(
        "Centre Range [-R, R]",
        min_value=0.1,
        step=0.5,
        format="%.2f",
        key="gen_centre_range",
        help="Use 1.0 for overlapping 'hard' datasets that run all 100 iterations.",
    )
    noise_std = c5.number_input(
        "Noise Std (sigma)", min_value=0.01, step=0.1, format="%.2f", key="gen_noise_std"
    )
    seed = c6.number_input("Random Seed", min_value=0, step=1, key="gen_seed")

    filename = st.text_input("Output Filename (saved inside `data/`)", key="gen_filename").strip()
    if filename and not filename.endswith(".bin"):
        filename = f"{filename}.bin"

    est_mb = (int(points) * int(dims) * 8) / (1024 * 1024)
    st.caption(f"Estimated binary size: **{est_mb:.2f} MB**")

    invalid = int(clusters) > int(points) or not filename
    if int(clusters) > int(points):
        st.error("Clusters (K) must not exceed Points (N).")

    if st.button(
        "Generate Dataset",
        type="primary",
        disabled=st.session_state["is_running"] or invalid,
    ):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_DIR / Path(filename).name
        # Always pass explicit flags (Medium-Hard is not a --tier preset).
        cmd = [
            sys.executable,
            str((SCRIPTS_DIR / "gen_data.py").relative_to(REPO_ROOT)),
            "--points",
            str(int(points)),
            "--dims",
            str(int(dims)),
            "--clusters",
            str(int(clusters)),
            "--seed",
            str(int(seed)),
            "--centre-range",
            str(float(centre_range)),
            "--noise-std",
            str(float(noise_std)),
            "--out",
            str(out_path.relative_to(REPO_ROOT)),
        ]
        st.session_state["is_running"] = True
        try:
            with st.spinner(f"Generating `{out_path.name}` ({est_mb:.1f} MB)..."):
                res = run_subprocess(cmd, timeout=SUBPROCESS_TIMEOUT_S)
            res["out_path"] = str(out_path)
            st.session_state["gen_result"] = res
        finally:
            st.session_state["is_running"] = False
        st.rerun()

    if st.session_state["gen_result"]:
        gres = st.session_state["gen_result"]
        if gres["ok"]:
            out_path = Path(gres["out_path"])
            size_mb = out_path.stat().st_size / (1024 * 1024) if out_path.exists() else 0.0
            st.success(f"Generated `{out_path.name}` ({size_mb:.2f} MB).")
        else:
            st.error(f"Dataset generation failed: {gres['error']}")
        with st.expander("Executed command"):
            st.code(gres["command"], language="bash")


# ---------------------------------------------------------------------------
# Tab 2: Live Runner
# ---------------------------------------------------------------------------
def render_tab_runner(
    datafile: Optional[Path], n: Optional[int], d: Optional[int], k: Optional[int]
) -> None:
    st.header("Live Runner")
    if datafile is None or n is None or d is None or k is None:
        st.info("Select or generate a dataset first (see sidebar / Tab 1).")
        return

    nproc = os.cpu_count() or 1
    mode = st.selectbox("Execution Mode", options=list(MODE_CONFIG.keys()))
    cfg = MODE_CONFIG[mode]

    col1, col2, col3 = st.columns(3)
    ranks = 1
    threads = 1
    # Read the persisted Advanced-options value before the slider, so the
    # slider's max tracks the checkbox without a one-rerun lag (the checkbox
    # itself lives in the expander below).
    oversubscribe = st.session_state.get("run_oversubscribe", True)

    if cfg["uses_mpi"]:
        max_ranks = max(nproc * 2, 8) if oversubscribe else max(nproc, 1)
        default_ranks = min(2, max_ranks)
        ranks = col1.slider("MPI Ranks (P)", min_value=1, max_value=max_ranks, value=default_ranks)
    else:
        col1.metric("MPI Ranks (P)", "1 (N/A)")

    if cfg["uses_omp"]:
        max_threads = max(nproc, 8)
        default_threads = min(2 if cfg["uses_mpi"] else min(4, nproc), max_threads)
        threads = col2.slider(
            "OpenMP Threads (OMP_NUM_THREADS)",
            min_value=1,
            max_value=max_threads,
            value=max(1, default_threads),
        )
    else:
        col2.metric("OpenMP Threads", "1 (N/A)")

    max_iters = col3.number_input("Max Iterations", min_value=1, max_value=1000, value=100, step=10)

    with st.expander("Advanced options"):
        if cfg["uses_mpi"]:
            oversubscribe = st.checkbox(
                "Enable `--oversubscribe`",
                value=True,
                key="run_oversubscribe",
                help="Required if MPI ranks exceed physical/logical core slots.",
            )
        epsilon = st.text_input("Epsilon (convergence threshold)", value="1e-6").strip()
        save_assign = st.checkbox(
            "Save assignments for verification (`data/.ui_<mode>.assign`)",
            value=True,
        )

    if cfg["uses_mpi"] and ranks * threads > nproc:
        st.warning(
            f"Oversubscribed configuration: {ranks} ranks x {threads} threads = "
            f"{ranks * threads} units on {nproc} detected cores."
        )

    assign_path = DATA_DIR / f".ui_{cfg['slug']}.assign" if save_assign else None
    cmd, env_overrides, err = build_kmeans_command(
        mode=mode,
        datafile=datafile,
        n=n,
        d=d,
        k=k,
        max_iters=int(max_iters),
        epsilon=epsilon,
        ranks=ranks,
        threads=threads,
        oversubscribe=oversubscribe,
        assign_file=assign_path,
    )

    if err:
        st.warning(err)
    elif cmd:
        with st.expander("Command preview"):
            st.code(format_command(cmd, env_overrides), language="bash")

    if st.button(
        f"Run {mode}",
        type="primary",
        disabled=st.session_state["is_running"] or err is not None,
    ):
        st.session_state["is_running"] = True
        try:
            with st.spinner(f"Running {mode} on `{datafile.name}`..."):
                res = run_subprocess(cmd, env_overrides=env_overrides, timeout=SUBPROCESS_TIMEOUT_S)
            res["mode"] = mode
            res["is_hybrid"] = cfg["is_hybrid"]
            res["parsed"] = parse_kmeans_output(res["stdout"])
            st.session_state["last_run"] = res
        finally:
            st.session_state["is_running"] = False
        st.rerun()

    # Display persisted results
    last = st.session_state["last_run"]
    if last is None:
        return

    st.divider()
    st.subheader(f"Last Run Result: {last['mode']}")
    with st.expander("Executed command"):
        st.code(last["command"], language="bash")

    if not last["ok"]:
        st.error(f"Run failed: {last['error']}")
        with st.expander("Raw Terminal Output", expanded=True):
            st.code((last["stdout"] + "\n" + last["stderr"]).strip() or "(no output)", language="text")
        return

    p = last["parsed"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Wall Time", f"{p['wall_s']:.3f} s" if p["wall_s"] is not None else "N/A")
    k2.metric("Iterations", str(p["iterations"]) if p["iterations"] is not None else "N/A")
    k3.metric("Converged", "Yes" if p["converged"] else ("No" if p["converged"] is False else "N/A"))
    k4.metric("SSE", f"{p['sse']:.4g}" if p["sse"] is not None else "N/A")
    k5.metric("Empty Clusters", str(p["empty_events"]) if p["empty_events"] is not None else "N/A")

    # Hybrid compute vs communication chart
    if last["is_hybrid"] and p["compute_s"] is not None and p["comm_s"] is not None:
        st.subheader("Compute vs Communication Breakdown (Max Across Ranks)")
        c_left, c_right = st.columns([1, 1])
        split_df = pd.DataFrame(
            {
                "Phase": ["Compute", "Communication"],
                "Seconds": [p["compute_s"], p["comm_s"]],
            }
        )
        fig_donut = px.pie(
            split_df,
            names="Phase",
            values="Seconds",
            hole=0.45,
            title=f"Comm Share: {p['comm_pct']:.1f}% of Wall Time",
        )
        c_left.plotly_chart(fig_donut, use_container_width=True)

        fig_bar = px.bar(
            split_df,
            x="Phase",
            y="Seconds",
            color="Phase",
            text_auto=".3f",
            title="Compute vs Communication Time (s)",
        )
        c_right.plotly_chart(fig_bar, use_container_width=True)

    # Cluster counts bar chart
    if p["cluster_counts"]:
        st.subheader("Cluster Point Distribution")
        counts_df = pd.DataFrame(
            {
                "Cluster": [f"C{i}" for i in range(len(p["cluster_counts"]))],
                "Points": p["cluster_counts"],
            }
        )
        fig_counts = px.bar(counts_df, x="Cluster", y="Points", title="Assigned Points per Cluster")
        st.plotly_chart(fig_counts, use_container_width=True)

    with st.expander("Raw Terminal Output"):
        st.code(last["stdout"], language="text")


# ---------------------------------------------------------------------------
# Tab 3: Side-by-Side Compare & Correctness
# ---------------------------------------------------------------------------
def render_tab_compare(
    datafile: Optional[Path], n: Optional[int], d: Optional[int], k: Optional[int]
) -> None:
    st.header("Side-by-Side Compare & Correctness Verification")
    if datafile is None or n is None or d is None or k is None:
        st.info("Select or generate a dataset first (see sidebar / Tab 1).")
        return

    nproc = os.cpu_count() or 1
    selected_modes = st.multiselect(
        "Select 2 or more modes to compare sequentially",
        options=list(MODE_CONFIG.keys()),
        default=["Serial", "OpenMP", "Hybrid Dynamic(1024)"],
    )

    c1, c2, c3 = st.columns(3)
    ranks = c1.slider("MPI Ranks (for MPI/Hybrid)", 1, max(nproc * 2, 8), min(2, max(nproc, 1)))
    threads = c2.slider("OpenMP Threads (for OMP/Hybrid)", 1, max(nproc, 8), min(2, max(nproc, 1)))
    max_iters = c3.number_input("Compare Max Iters", min_value=1, max_value=1000, value=100, step=10)

    with st.expander("Advanced options"):
        epsilon = st.text_input("Compare Epsilon", value="1e-6").strip()
        oversubscribe = st.checkbox("Use `--oversubscribe` for MPI runs", value=True, key="cmp_oversub")
        save_assign = st.checkbox(
            "Save assignments to verify correctness against Serial",
            value=True,
            key="cmp_save_assign",
        )

    if len(selected_modes) < 2:
        st.info("Pick at least **2 modes** to run a side-by-side comparison.")

    if "Serial" not in selected_modes and len(selected_modes) >= 2:
        st.warning(
            "Tip: Include **Serial** in your selection to compute Speedup (S = T1/Tp) "
            "and verify parallel assignments against the serial reference."
        )

    # Check if all selected binaries exist
    missing_bins = [
        MODE_CONFIG[m]["binary"]
        for m in selected_modes
        if not get_binary_path(MODE_CONFIG[m]["binary"]).exists()
    ]
    if missing_bins:
        st.warning(f"Missing binaries: {', '.join(missing_bins)}. Click 'Build All' in the sidebar.")

    if st.button(
        "Run & Compare",
        type="primary",
        disabled=st.session_state["is_running"] or len(selected_modes) < 2 or bool(missing_bins),
    ):
        st.session_state["is_running"] = True
        rows: List[Dict[str, Any]] = []
        assign_map: Dict[str, Path] = {}
        try:
            progress = st.progress(0.0, text="Starting comparison...")
            for idx, mode in enumerate(selected_modes):
                cfg = MODE_CONFIG[mode]
                progress.progress(idx / len(selected_modes), text=f"Running {mode}...")
                a_path = DATA_DIR / f".ui_cmp_{cfg['slug']}.assign" if save_assign else None
                cmd, env_overrides, err = build_kmeans_command(
                    mode=mode,
                    datafile=datafile,
                    n=n,
                    d=d,
                    k=k,
                    max_iters=int(max_iters),
                    epsilon=epsilon,
                    ranks=ranks,
                    threads=threads,
                    oversubscribe=oversubscribe,
                    assign_file=a_path,
                )
                if err or cmd is None:
                    rows.append({"mode": mode, "ok": False, "error": err, "command": ""})
                    continue

                res = run_subprocess(cmd, env_overrides=env_overrides, timeout=SUBPROCESS_TIMEOUT_S)
                parsed = parse_kmeans_output(res["stdout"])
                units = (ranks if cfg["uses_mpi"] else 1) * (threads if cfg["uses_omp"] else 1)
                if res["ok"] and a_path is not None and a_path.exists():
                    assign_map[mode] = a_path

                rows.append(
                    {
                        "mode": mode,
                        "ok": res["ok"],
                        "error": res["error"],
                        "command": res["command"],
                        "units": units,
                        "wall_s": parsed["wall_s"],
                        "iterations": parsed["iterations"],
                        "sse": parsed["sse"],
                    }
                )
            progress.progress(1.0, text="Comparison complete.")

            # Run correctness checks automatically if Serial reference was saved.
            verifications: Dict[str, Dict[str, Any]] = {}
            if save_assign and "Serial" in assign_map:
                ref_path = assign_map["Serial"]
                for mode, new_path in assign_map.items():
                    if mode == "Serial":
                        continue
                    verifications[mode] = verify_assignments(ref_path, new_path)

            st.session_state["compare_results"] = {
                "dataset": datafile.name,
                "saved_assignments": save_assign,
                "rows": rows,
                "assign_map": {k_m: str(v_p) for k_m, v_p in assign_map.items()},
                "verifications": verifications,
            }
        finally:
            st.session_state["is_running"] = False
        st.rerun()

    # Render stored comparison results
    cmp_data = st.session_state["compare_results"]
    if cmp_data is None:
        return

    st.divider()
    st.subheader(f"Comparison Results (`{cmp_data['dataset']}`)")

    rows = cmp_data["rows"]
    failed = [r for r in rows if not r["ok"]]
    for f in failed:
        st.error(f"**{f['mode']}** failed: {f['error']}")

    ok_rows = [r for r in rows if r["ok"] and r["wall_s"] is not None]
    if not ok_rows:
        return

    # Reference T1: Serial wall_s if present, else first successful run
    serial_rows = [r for r in ok_rows if r["mode"] == "Serial"]
    t1 = serial_rows[0]["wall_s"] if serial_rows else None

    table_records = []
    for r in ok_rows:
        speedup = (t1 / r["wall_s"]) if (t1 and r["wall_s"] > 0) else None
        efficiency = (speedup / r["units"]) if speedup is not None else None
        table_records.append(
            {
                "Mode": r["mode"],
                "Units (P x T)": r["units"],
                "Wall Time (s)": round(r["wall_s"], 3),
                "Speedup (S = T1/Tp)": round(speedup, 2) if speedup is not None else None,
                "Efficiency (E = S/P)": round(efficiency, 2) if efficiency is not None else None,
                "Iterations": r["iterations"],
                "SSE": f"{r['sse']:.6g}" if r["sse"] is not None else "N/A",
            }
        )

    df_cmp = pd.DataFrame(table_records)
    st.dataframe(df_cmp, use_container_width=True, hide_index=True)

    if t1 is not None:
        fig_sp = px.bar(
            df_cmp,
            x="Mode",
            y="Speedup (S = T1/Tp)",
            color="Mode",
            text_auto=".2f",
            title="Live Speedup Comparison (Baseline: Serial)",
        )
        st.plotly_chart(fig_sp, use_container_width=True)

    # Correctness Verification Badges
    st.subheader("Correctness Verification (`scripts/compare_assignments.py`)")
    if not cmp_data["saved_assignments"]:
        st.button("Verify Assignments", disabled=True)
        st.info(
            "Verification disabled: assignments were not saved during this comparison. "
            "Check 'Save assignments' above and re-run."
        )
    elif "Serial" not in cmp_data["assign_map"]:
        st.button("Verify Assignments", disabled=True)
        st.info("Verification disabled: include **Serial** in the comparison to create the reference assignments.")
    else:
        for mode, v in cmp_data["verifications"].items():
            if v["passed"] and v["mismatches"] == 0:
                st.success(f"**{mode}** — ✅ VERIFIED: 0 mismatches / {v['total_n']:,} points")
            elif v["passed"]:
                st.warning(
                    f"**{mode}** — ✅ PASS within tolerance: {v['mismatches']:,} mismatches / {v['total_n']:,} points"
                )
            else:
                m_str = (
                    f"{v['mismatches']:,} mismatches / {v['total_n']:,} points"
                    if v["mismatches"] is not None
                    else (v["error"] or "comparison failed")
                )
                st.error(f"**{mode}** — ❌ FAIL: {m_str}")

    with st.expander("Executed Commands"):
        for r in rows:
            st.markdown(f"**{r['mode']}**")
            st.code(r["command"] or "(not run)", language="bash")


# ---------------------------------------------------------------------------
# Tab 4: Scaling Benchmarks & Plots
# ---------------------------------------------------------------------------
def render_tab_benchmarks() -> None:
    st.header("Scaling Benchmarks & Plots")

    machine = st.radio(
        "Select Benchmark Machine",
        options=["Muse VM", "Seed VM"],
        horizontal=True,
    )

    if machine == "Muse VM":
        csv_path = BENCH_DIR / "results.csv"
        st.caption("Source: `benchmarks/results.csv` — 69 runs.")
    else:
        csv_path = BENCH_DIR / "results-muddassir.csv"
        st.caption("Source: `benchmarks/results-muddassir.csv` — 55 runs.")

    if not csv_path.exists():
        st.warning(
            f"`{csv_path.relative_to(REPO_ROOT)}` was not found in this checkout. "
            "Run `git pull origin main` to fetch the latest benchmark CSV."
        )
        return

    df = pd.read_csv(csv_path)

    # Search & filter controls
    f1, f2, f3, f4 = st.columns(4)
    exp_opts = ["All"] + sorted(df["experiment"].dropna().astype(str).unique().tolist())
    impl_opts = ["All"] + sorted(df["implementation"].dropna().astype(str).unique().tolist())
    ds_opts = ["All"] + sorted(df["dataset"].dropna().astype(str).unique().tolist())

    sel_exp = f1.selectbox("Experiment", exp_opts)
    sel_impl = f2.selectbox("Implementation", impl_opts)
    sel_ds = f3.selectbox("Dataset", ds_opts)
    search_text = f4.text_input("Search table", value="").strip().lower()

    filtered = df.copy()
    if sel_exp != "All":
        filtered = filtered[filtered["experiment"].astype(str) == sel_exp]
    if sel_impl != "All":
        filtered = filtered[filtered["implementation"].astype(str) == sel_impl]
    if sel_ds != "All":
        filtered = filtered[filtered["dataset"].astype(str) == sel_ds]
    if search_text:
        mask = filtered.astype(str).apply(
            lambda col: col.str.lower().str.contains(search_text, regex=False)
        ).any(axis=1)
        filtered = filtered[mask]

    st.caption(f"Showing **{len(filtered)}** of **{len(df)}** rows.")
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    st.divider()

    # Plots section (Muse VM only — plot_benchmarks.py reads results.csv only)
    if machine == "Seed VM":
        st.info(
            "`benchmarks/plot_benchmarks.py` generates plots from `benchmarks/results.csv` (Muse VM) only. "
            "For Seed VM, inspect the verified 55-row table above."
        )
        return

    st.subheader("Scaling Plots (Muse VM)")
    if st.button("Regenerate Plots", disabled=st.session_state["is_running"]):
        st.session_state["is_running"] = True
        try:
            cmd = [sys.executable, str((BENCH_DIR / "plot_benchmarks.py").relative_to(REPO_ROOT))]
            with st.spinner("Regenerating PNG plots from `benchmarks/results.csv`..."):
                res = run_subprocess(cmd, timeout=120)
            st.session_state["plot_regen_log"] = res
        finally:
            st.session_state["is_running"] = False
        st.rerun()

    if st.session_state["plot_regen_log"]:
        plog = st.session_state["plot_regen_log"]
        if plog["ok"]:
            st.success("Plots regenerated successfully.")
        else:
            st.error(f"Plot generation failed: {plog['error']}")
        with st.expander("Executed command"):
            st.code(plog["command"], language="bash")

    plot_specs = [
        (
            "speedup.png",
            "Strong Scaling — Speedup vs Units",
            "Note: Amdahl curves (s = 0.02, s = 0.05) are reference curves — not measured serial fractions.",
        ),
        ("efficiency.png", "Parallel Efficiency (E = S / P)", ""),
        ("weak_scaling.png", "Weak Scaling (125k points/rank)", ""),
        ("schedule.png", "Scheduling Policy: Static vs Dynamic(1024)", ""),
    ]

    missing_pngs = [fname for fname, _, _ in plot_specs if not (BENCH_DIR / fname).exists()]
    if missing_pngs:
        st.warning(
            f"Missing plot files in `benchmarks/`: {', '.join(missing_pngs)}. "
            "Click **Regenerate Plots** above to generate them."
        )

    p_col1, p_col2 = st.columns(2)
    for idx, (fname, title, note) in enumerate(plot_specs):
        target_col = p_col1 if idx % 2 == 0 else p_col2
        img_path = BENCH_DIR / fname
        target_col.markdown(f"**{title}**")
        if img_path.exists():
            show_image(target_col, img_path)
            if note:
                target_col.caption(note)
        else:
            target_col.info(f"`benchmarks/{fname}` not found. Click **Regenerate Plots** above.")


# ---------------------------------------------------------------------------
# Tab 5: Architecture & Viva Quick Reference
# ---------------------------------------------------------------------------
def render_tab_architecture() -> None:
    st.header("Architecture & Viva Quick Reference")

    arch_img = UI_ASSETS_DIR / "architecture.png"
    if arch_img.exists():
        show_image(st, arch_img, caption="Hybrid MPI + OpenMP Architecture")

    st.subheader("SPMD Execution Flow (Hybrid MPI + OpenMP)")
    steps = [
        (
            "1. Initialization & Broadcast (`MPI_Bcast`)",
            "Rank 0 loads the binary `float64` dataset and selects K initial centroids using "
            "deterministic **Farthest-Point (Maximin)** initialization. `MPI_Bcast` sends the "
            "initial `K x D` centroids to all P ranks.",
        ),
        (
            "2. Data Distribution (`MPI_Scatterv`)",
            "Dataset rows are partitioned into contiguous `N / P` slices (first `N % P` ranks get "
            "1 extra point) and sent with `MPI_Scatterv`. Rank 0 frees the full dataset afterward.",
        ),
        (
            "3. Local Assignment (`#pragma omp parallel for`)",
            "Inside each rank, OpenMP threads assign local points in parallel (`schedule(dynamic, 1024)` "
            "or `schedule(static)`). Each thread accumulates into **64-byte cache-line padded private "
            "arrays** (`tsums`, `tcounts`) — eliminating data races and false sharing — then merges "
            "serially after the implicit barrier.",
        ),
        (
            "4. Global Aggregation (`MPI_Allreduce(MPI_SUM)`)",
            "Three `MPI_Allreduce` calls sum local `K x D` coordinate sums, `K` counts, and `SSE` "
            "across all ranks. Per-iteration communication is **O(K * D)**, independent of N.",
        ),
        (
            "5. Replicated Centroid Update & Convergence (No Separate `MPI_Bcast`!)",
            "Because `MPI_Allreduce` delivers identical global sums and counts to **every** rank, "
            "each rank independently computes the exact same new centroids (keeping the old centroid "
            "if a cluster is empty) and checks `max_shift < epsilon`. No extra `MPI_Bcast` is needed "
            "and all ranks exit on the same iteration (preventing deadlocks).",
        ),
        (
            "6. Final Collection (`MPI_Gatherv`)",
            "After convergence or `max_iters`, `MPI_Gatherv` gathers each rank's local assignments "
            "back to Rank 0 in file order (`int32` per point).",
        ),
    ]

    for title, body in steps:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(body)

    st.subheader("Key Parallel Computing Formulas")
    f1, f2, f3 = st.columns(3)
    with f1:
        with st.container(border=True):
            st.markdown("**Speedup**")
            st.latex(r"S(P) = \frac{T_1}{T_P}")
            st.caption("Ratio of serial time to parallel time on P units.")
    with f2:
        with st.container(border=True):
            st.markdown("**Parallel Efficiency**")
            st.latex(r"E(P) = \frac{S(P)}{P} = \frac{T_1}{P \cdot T_P}")
            st.caption("Fraction of ideal speedup achieved per processing unit.")
    with f3:
        with st.container(border=True):
            st.markdown("**Amdahl's Law**")
            st.latex(r"S(P) \le \frac{1}{s + \frac{1 - s}{P}}")
            st.caption("Theoretical strong-scaling cap given serial fraction s.")

    st.info(
        "**Viva Reminder (`--bind-to none`):** OpenMPI binds each rank to a single CPU core by default, "
        "which pins all OpenMP threads inside a rank onto that one core and flattens thread scaling. "
        "Always run hybrid MPI + OpenMP with `mpirun --bind-to none`."
    )


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="PDC K-Means — Hybrid MPI + OpenMP",
        page_icon="⚡",
        layout="wide",
    )
    init_session_state()

    datafile, n, d, k = render_sidebar()

    st.title("Parallel K-Means Clustering (Hybrid MPI + OpenMP)")
    st.caption("FAST-NUCES Karachi — Parallel & Distributed Computing (PDC) Project Dashboard")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Dataset Generator",
            "2. Live Runner",
            "3. Side-by-Side Compare",
            "4. Benchmarks & Plots",
            "5. Architecture & Viva",
        ]
    )

    with tab1:
        render_tab_generator()
    with tab2:
        render_tab_runner(datafile, n, d, k)
    with tab3:
        render_tab_compare(datafile, n, d, k)
    with tab4:
        render_tab_benchmarks()
    with tab5:
        render_tab_architecture()


if __name__ == "__main__":
    main()
