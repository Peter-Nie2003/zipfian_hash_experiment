"""Dense grid data collection for building f(s, K, M) → (s_zm, q_zm).

Runs simulations over a dense (s, K/M) grid, computes ZM fits + theoretical
quantities (η, CV_theory, DR), and saves everything to CSV.  No plots.

Usage
-----
python collect_data.py              # full run, overwrites grid_data.csv
python collect_data.py --append     # incremental: skip existing rows, append new
"""
from __future__ import annotations

import argparse, os, csv, time, warnings
from pathlib import Path

_project_cache_dir = Path(__file__).resolve().parent / ".cache"
_mpl_cache_dir = _project_cache_dir / "matplotlib"
_project_cache_dir.mkdir(parents=True, exist_ok=True)
_mpl_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_project_cache_dir))
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache_dir))

import numpy as np
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Generalized harmonic number  H_{K,s} = sum_{k=1}^{K} 1/k^s
# ---------------------------------------------------------------------------

def generalized_harmonic(K: int, s: float) -> float:
    if s == 0:
        return float(K)
    return np.sum(1.0 / np.arange(1, K + 1) ** s)


# ---------------------------------------------------------------------------
# Core simulation (streamlined — no plot data, higher s bound for ZM fit)
# ---------------------------------------------------------------------------

def run_single(K: int, M: int, s_initial: float, N_requests: int) -> dict:
    key_ranks = np.arange(1, K + 1)
    unnormalized_probs = 1.0 / (key_ranks ** s_initial)
    probabilities = unnormalized_probs / unnormalized_probs.sum()
    key_frequencies = probabilities * N_requests

    bucket_frequencies = np.zeros(M)
    for i in range(K):
        bucket_idx = hash(f"item_{i+1}") % M
        bucket_frequencies[bucket_idx] += key_frequencies[i]

    sorted_freq = np.sort(bucket_frequencies)[::-1]
    non_zero = sorted_freq[sorted_freq > 0]
    n_non_empty = len(non_zero)
    bucket_ranks = np.arange(1, n_non_empty + 1)
    relative_freq = non_zero / N_requests

    # --- Inequality metrics ---
    mean_load = non_zero.mean()
    std_load = non_zero.std()
    cv = std_load / mean_load if mean_load > 0 else 0.0
    max_load = non_zero[0]
    min_load = non_zero[-1]
    imbalance_ratio = max_load / min_load if min_load > 0 else float("inf")

    n = len(non_zero)
    sorted_asc = np.sort(non_zero)
    index = np.arange(1, n + 1)
    gini = (2 * np.sum(index * sorted_asc) / (n * np.sum(sorted_asc))) - (n + 1) / n

    top_k = max(1, n // 10)
    top10_share = non_zero[:top_k].sum() / non_zero.sum()

    # --- Standard Zipf fit (log-log linear regression) ---
    log_ranks = np.log(bucket_ranks)
    log_freqs = np.log(relative_freq)
    poly = np.polyfit(log_ranks, log_freqs, 1)
    s_zipf = -poly[0]

    # --- Zipf-Mandelbrot fit (s upper bound raised to 10) ---
    def zm(r, c, q, s):
        return c / ((r + q) ** s)

    c_zm, q_zm, s_zm = None, None, None
    try:
        popt, _ = curve_fit(
            zm, bucket_ranks, relative_freq,
            p0=[relative_freq[0], 1.0, max(s_zipf, 0.01)],
            bounds=([0, 0, 0], [np.inf, np.inf, 10.0]),
            maxfev=20000,
        )
        c_zm, q_zm, s_zm = popt
    except Exception:
        pass

    # --- Theoretical quantities ---
    H_Ks = generalized_harmonic(K, s_initial)
    H_K2s = generalized_harmonic(K, 2 * s_initial)
    eta = H_Ks ** 2 / (M * H_K2s)
    cv_theory = np.sqrt(M * H_K2s / H_Ks ** 2)  # = 1/sqrt(eta)

    DR = None
    if s_zm is not None and s_zm > 0:
        DR = ((M + q_zm) / (1 + q_zm)) ** s_zm
    q_over_M = q_zm / M if q_zm is not None else None

    return {
        "s_initial": s_initial,
        "K": K,
        "M": M,
        "K_over_M": K / M,
        "n_non_empty": n_non_empty,
        "empty_ratio": round(1 - n_non_empty / M, 4),
        "gini": round(gini, 6),
        "cv": round(cv, 6),
        "cv_theory": round(cv_theory, 6),
        "imbalance_ratio": round(imbalance_ratio, 4),
        "top10_share": round(top10_share, 6),
        "fitted_s_zipf": round(s_zipf, 6),
        "fitted_s_zm": round(s_zm, 6) if s_zm is not None else None,
        "fitted_q_zm": round(q_zm, 6) if q_zm is not None else None,
        "fitted_c_zm": round(c_zm, 6) if c_zm is not None else None,
        "eta": round(eta, 6),
        "DR": round(DR, 4) if DR is not None else None,
        "q_over_M": round(q_over_M, 6) if q_over_M is not None else None,
    }


# ---------------------------------------------------------------------------
# Parameter grid
# ---------------------------------------------------------------------------

N_REQUESTS = 10_000_000

S_VALUES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0]

# Primary grid: fixed M=1000, vary K to get target K/M ratios
KM_RATIOS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 200, 500, 1000]
PRIMARY_M = 1000

# Extra K/M density for small-s values where s_zm changes most rapidly.
# These fill gaps between existing integer ratios and extend to K/M < 1.
SMALL_S_VALUES = [0.3, 0.4]
SMALL_S_EXTRA_KM = [0.5, 4, 6, 8]   # 0.5→K=500, 4→K=4000, 6→K=6000, 8→K=8000

# Verification grid: same K/M but different (K, M) to test K/M hypothesis
VERIFY_KM_RATIOS = [5, 20, 100]
VERIFY_S_VALUES = [0.5, 1.0, 1.5]
VERIFY_M_VALUES = [200, 500, 2000, 5000]

CSV_COLUMNS = [
    "s_initial", "K", "M", "K_over_M",
    "n_non_empty", "empty_ratio",
    "gini", "cv", "cv_theory",
    "imbalance_ratio", "top10_share",
    "fitted_s_zipf", "fitted_s_zm", "fitted_q_zm", "fitted_c_zm",
    "eta", "DR", "q_over_M",
]


def build_run_list() -> list[dict]:
    """Build the list of (K, M, s) parameter combos to run."""
    runs: list[dict] = []
    seen: set[tuple] = set()

    def add(s, K, M):
        key = (s, K, M)
        if key not in seen:
            seen.add(key)
            runs.append({"s_initial": s, "K": K, "M": M})

    for s in S_VALUES:
        for km in KM_RATIOS:
            add(s, km * PRIMARY_M, PRIMARY_M)

    # Extra density for small-s values
    for s in SMALL_S_VALUES:
        for km in SMALL_S_EXTRA_KM:
            K = int(km * PRIMARY_M)
            if K > 0:
                add(s, K, PRIMARY_M)

    for s in VERIFY_S_VALUES:
        for km in VERIFY_KM_RATIOS:
            for m in VERIFY_M_VALUES:
                add(s, km * m, m)

    return runs


def load_existing_keys(csv_path: Path) -> set[tuple]:
    """Return the set of (s_initial, K, M) tuples already present in the CSV."""
    if not csv_path.exists():
        return set()
    keys: set[tuple] = set()
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                keys.add((float(row["s_initial"]), int(row["K"]), int(row["M"])))
            except (KeyError, ValueError):
                pass
    return keys


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect Zipf grid data.")
    parser.add_argument(
        "--append", action="store_true",
        help="Incremental mode: skip rows already in grid_data.csv and append new ones.",
    )
    args = parser.parse_args()

    out_path = Path(__file__).resolve().parent / "grid_data.csv"

    all_runs = build_run_list()

    if args.append:
        existing = load_existing_keys(out_path)
        runs = [
            r for r in all_runs
            if (r["s_initial"], r["K"], r["M"]) not in existing
        ]
        print(f"Append mode: {len(existing)} existing rows, {len(runs)} new to run.")
    else:
        runs = all_runs
        print(f"Full mode: {len(runs)} runs planned.")

    total = len(runs)
    if total == 0:
        print("Nothing new to compute. Exiting.")
        raise SystemExit(0)

    print("=" * 70)

    t_start = time.time()
    results = []

    for idx, params in enumerate(runs):
        s, K, M = params["s_initial"], params["K"], params["M"]
        km_str = f"{K/M:.2f}" if K / M < 10 else f"{K/M:.0f}"
        tag = f"[{idx+1}/{total}] s={s:.1f} K={K:>9,} M={M:>5,} K/M={km_str:>7}"
        t0 = time.time()
        print(f"  {tag} ...", end=" ", flush=True)
        row = run_single(K, M, s, N_REQUESTS)
        elapsed = time.time() - t0
        results.append(row)
        s_zm_str = f"{row['fitted_s_zm']:.4f}" if row["fitted_s_zm"] is not None else "FAIL"
        q_zm_str = f"{row['fitted_q_zm']:.2f}" if row["fitted_q_zm"] is not None else "FAIL"
        dr_str = f"{row['DR']:.1f}" if row["DR"] is not None else "-"
        print(f"s_zm={s_zm_str}  q_zm={q_zm_str}  DR={dr_str}  ({elapsed:.1f}s)")

    if args.append:
        # Append new rows to existing CSV (preserve header from existing file)
        write_header = not out_path.exists()
        with open(out_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            for r in results:
                writer.writerow({k: r.get(k) for k in CSV_COLUMNS})
    else:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for r in results:
                writer.writerow({k: r.get(k) for k in CSV_COLUMNS})

    total_time = time.time() - t_start
    n_valid = sum(1 for r in results if r["DR"] is not None and r["DR"] > 3)
    n_zm = sum(1 for r in results
               if r["fitted_q_zm"] is not None and r["fitted_q_zm"] > 0.5
               and r["DR"] is not None and r["DR"] > 3)

    print("=" * 70)
    print(f"Done in {total_time:.1f}s")
    print(f"New rows computed:    {total}")
    print(f"Valid (DR > 3):       {n_valid}")
    print(f"Genuine ZM (q>0.5 & DR>3): {n_zm}")
    print(f"{'Appended to' if args.append else 'Saved to'}: {out_path}")
