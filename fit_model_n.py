"""Refit Model N:  s_zm = (s + a·η^b / s^c) · exp(−d·s^e · η^f)

Uses the updated grid_data.csv (254 rows, including the new dense
s=0.3 / s=0.4 points) and runs an aggressive multi-start optimiser.
"""
from __future__ import annotations

import os, csv, warnings
from pathlib import Path

_project_cache_dir = Path(__file__).resolve().parent / ".cache"
_mpl_cache_dir     = _project_cache_dir / "matplotlib"
_project_cache_dir.mkdir(parents=True, exist_ok=True)
_mpl_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_project_cache_dir))
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache_dir))

import numpy as np
from scipy.optimize import minimize, differential_evolution

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

CSV_PATH = Path(__file__).resolve().parent / "grid_data.csv"


def load_data(path: Path = CSV_PATH):
    """Load valid DR>3, s_zm<9.99 rows from grid_data.csv."""
    rows = list(csv.DictReader(open(path)))
    data = []
    for r in rows:
        if r["fitted_s_zm"] == "" or r["DR"] == "":
            continue
        s_zm = float(r["fitted_s_zm"])
        dr   = float(r["DR"])
        if s_zm >= 9.99 or dr <= 3:
            continue
        data.append({
            "s":    float(r["s_initial"]),
            "eta":  float(r["eta"]),
            "km":   float(r["K_over_M"]),
            "s_zm": s_zm,
        })
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Model N
# ─────────────────────────────────────────────────────────────────────────────

def pw(base, exp_):
    """Safe power: clips base to [ε, ∞) before raising."""
    return np.clip(base, 1e-12, None) ** exp_


def model_n(s, eta, params):
    """(s + a·η^b / s^c) · exp(−d·s^e · η^f)"""
    a, b, c, d, e, f = params
    boost = s + a * pw(eta, b) / pw(s, c)
    decay = np.exp(-d * pw(s, e) * pw(eta, f))
    return np.clip(boost * decay, 1e-9, None)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def r2(y, yp):
    ss_res = np.sum((y - yp) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def rmse(y, yp):
    return np.sqrt(np.mean((y - yp) ** 2))


def mape(y, yp):
    mask = y > 0.01
    return np.mean(np.abs((y[mask] - yp[mask]) / y[mask])) * 100


def log_sq_loss(y, yp):
    """Sum of squared log-ratio errors (scale-invariant, good for wide ranges)."""
    return np.sum((np.log(y) - np.log(np.clip(yp, 1e-9, None))) ** 2)


# ─────────────────────────────────────────────────────────────────────────────
# Optimiser
# ─────────────────────────────────────────────────────────────────────────────

# Bounds: a, b, c, d, e, f
BOUNDS = [
    (1e-6, 200.0),   # a  — additive boost amplitude
    (0.01,   5.0),   # b  — η power in boost
    (0.0,   10.0),   # c  — s power in denominator of boost
    (1e-6,  50.0),   # d  — decay amplitude
    (0.01,  10.0),   # e  — s power in decay
    (0.01,   5.0),   # f  — η power in decay
]

P0_CANDIDATES = [
    # from previous run (before new data)
    [0.1,  1.0, 2.0,  0.10, 1.0, 0.5],
    [0.5,  1.2, 3.0,  0.05, 0.8, 0.6],
    [1.0,  0.8, 4.0,  0.20, 1.2, 0.4],
    [0.05, 1.5, 5.0,  0.01, 0.5, 0.8],
    [2.0,  0.6, 2.5,  0.30, 1.5, 0.3],
]


def fit_model_n(s, eta, s_zm, verbose=True):
    """Fit Model N; return (params, predictions)."""

    def loss(p):
        yp = model_n(s, eta, p)
        return log_sq_loss(s_zm, yp)

    best = None

    # --- 1. Multiple L-BFGS-B restarts from hand-picked starting points ---
    for p0 in P0_CANDIDATES:
        r = minimize(loss, p0, method="L-BFGS-B", bounds=BOUNDS,
                     options={"maxiter": 30000, "ftol": 1e-15, "gtol": 1e-11})
        if best is None or r.fun < best.fun:
            best = r

    # --- 2. Random restarts ---
    rng = np.random.default_rng(42)
    lo  = np.array([b[0] for b in BOUNDS])
    hi  = np.array([b[1] for b in BOUNDS])
    for _ in range(10):
        p0 = lo + rng.random(6) * (hi - lo)
        r  = minimize(loss, p0, method="L-BFGS-B", bounds=BOUNDS,
                      options={"maxiter": 30000, "ftol": 1e-15, "gtol": 1e-11})
        if r.fun < best.fun:
            best = r

    # --- 3. Differential evolution (global) ---
    if verbose:
        print("  Running differential_evolution …", flush=True)
    rd = differential_evolution(
        loss, BOUNDS, seed=42, maxiter=2000, tol=1e-13,
        polish=True, workers=1, popsize=20,
    )
    if rd.fun < best.fun:
        best = rd

    # --- Polish the DE result with L-BFGS-B ---
    rp = minimize(loss, best.x, method="L-BFGS-B", bounds=BOUNDS,
                  options={"maxiter": 50000, "ftol": 1e-16, "gtol": 1e-12})
    if rp.fun < best.fun:
        best = rp

    params = best.x
    preds  = model_n(s, eta, params)
    return params, preds


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SEP  = "=" * 100
    SEP2 = "─" * 100

    data = load_data()
    print(f"Loaded {len(data)} valid points (DR>3, s_zm<9.99)")

    s_arr   = np.array([d["s"]    for d in data])
    eta_arr = np.array([d["eta"]  for d in data])
    km_arr  = np.array([d["km"]   for d in data])
    s_zm    = np.array([d["s_zm"] for d in data])

    s_vals = sorted(set(d["s"] for d in data))

    print(f"\n  s_zm range:  [{s_zm.min():.4f}, {s_zm.max():.4f}]"
          f"  mean={s_zm.mean():.4f}  std={s_zm.std():.4f}")
    print(f"  s values:    {s_vals}")
    print(f"\n  Per-s point counts:")
    for sv in s_vals:
        idx = np.where(np.isclose(s_arr, sv))[0]
        print(f"    s={sv:.1f}  n={len(idx)}")

    # ── Fit ───────────────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  FITTING Model N:  (s + a·η^b / s^c) · exp(−d·s^e · η^f)")
    print(SEP)
    params, preds = fit_model_n(s_arr, eta_arr, s_zm)

    a, b, c, d, e, f = params
    print(f"\n  Fitted parameters:")
    print(f"    a = {a:.6f}   (boost amplitude)")
    print(f"    b = {b:.6f}   (η exponent in boost numerator)")
    print(f"    c = {c:.6f}   (s exponent in boost denominator)")
    print(f"    d = {d:.6f}   (decay amplitude)")
    print(f"    e = {e:.6f}   (s exponent in decay)")
    print(f"    f = {f:.6f}   (η exponent in decay)")
    print(f"\n  Formula:")
    print(f"    s_zm = (s + {a:.4f}·η^{b:.4f} / s^{c:.4f})"
          f" · exp(−{d:.4f}·s^{e:.4f}·η^{f:.4f})")

    # ── Global metrics ────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  GLOBAL METRICS")
    print(SEP)
    print(f"  R²   = {r2(s_zm, preds):.6f}")
    print(f"  RMSE = {rmse(s_zm, preds):.6f}")
    print(f"  MAPE = {mape(s_zm, preds):.2f}%")

    # ── Per-s breakdown ───────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  PER-s BREAKDOWN")
    print(SEP)
    print(f"  {'s':>5}  {'n':>4}  {'MAPE':>9}  {'RMSE':>10}  {'R²':>10}"
          f"  {'max_err':>10}  {'min_pred':>10}  {'max_pred':>10}")
    print("  " + SEP2)
    for sv in s_vals:
        idx = np.where(np.isclose(s_arr, sv))[0]
        yt  = s_zm[idx]
        yp  = preds[idx]
        print(f"  {sv:>5.1f}  {len(idx):>4}  {mape(yt,yp):>8.1f}%"
              f"  {rmse(yt,yp):>10.4f}  {r2(yt,yp):>10.4f}"
              f"  {np.max(np.abs(yt-yp)):>10.4f}"
              f"  {yp.min():>10.4f}  {yp.max():>10.4f}")

    # ── Detailed predictions ───────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  DETAILED PREDICTIONS  (sorted by s, then K/M)")
    print(SEP)
    print(f"  {'s':>5}  {'K/M':>8}  {'η':>12}  {'s_zm_true':>12}"
          f"  {'s_zm_pred':>12}  {'abs_err':>10}  {'pct_err':>9}")
    print("  " + SEP2)

    order = np.lexsort((km_arr, s_arr))
    for i in order:
        d   = data[i]
        err = s_zm[i] - preds[i]
        pct = abs(err / s_zm[i]) * 100 if s_zm[i] > 0.01 else 0.0
        flag = "  ←" if pct > 30 else ""
        print(f"  {d['s']:>5.1f}  {d['km']:>8.2f}  {d['eta']:>12.4f}"
              f"  {s_zm[i]:>12.4f}  {preds[i]:>12.4f}"
              f"  {err:>+10.4f}  {pct:>8.1f}%{flag}")

    # ── Comparison with previous parameters ───────────────────────────────────
    # Previous best (before adding new data points) — from last run of improved_szm_v2
    PREV_PARAMS = None   # set to list [a,b,c,d,e,f] if you have them
    if PREV_PARAMS is not None:
        preds_prev = model_n(s_arr, eta_arr, PREV_PARAMS)
        print(f"\n{SEP}")
        print("  COMPARISON: new fit vs. previous fit")
        print(SEP)
        print(f"  {'':35}  {'R²':>10}  {'RMSE':>10}  {'MAPE':>8}")
        print(f"  {'Previous params':35}  {r2(s_zm, preds_prev):>10.6f}"
              f"  {rmse(s_zm, preds_prev):>10.6f}  {mape(s_zm, preds_prev):>7.1f}%")
        print(f"  {'New params (updated data)':35}  {r2(s_zm, preds):>10.6f}"
              f"  {rmse(s_zm, preds):>10.6f}  {mape(s_zm, preds):>7.1f}%")

    # ── Quick sanity: model behaviour at key (s, η) combos ────────────────────
    print(f"\n{SEP}")
    print("  MODEL SANITY CHECK  —  predicted s_zm at representative (s, η) values")
    print(SEP)
    print(f"  {'s':>5}  {'η':>10}  {'s_zm_pred':>12}  note")
    checks = [
        (0.3, 0.85,  "s=0.3, η≈1 (K/M≈1)"),
        (0.3, 1.69,  "s=0.3, η≈2 (K/M≈2)"),
        (0.3, 2.52,  "s=0.3, η≈3 (K/M≈3)"),
        (0.4, 0.70,  "s=0.4, K/M≈1"),
        (0.4, 1.36,  "s=0.4, K/M≈2"),
        (0.5, 0.51,  "s=0.5, K/M≈1"),
        (0.5, 4.03,  "s=0.5, K/M≈10"),
        (1.0, 0.034, "s=1.0, K/M≈1"),
        (1.0, 0.34,  "s=1.0, K/M≈10"),
        (2.0, 0.002, "s=2.0, K/M≈1"),
    ]
    for sv, etav, note in checks:
        yp = model_n(np.array([sv]), np.array([etav]), params)[0]
        print(f"  {sv:>5.1f}  {etav:>10.4f}  {yp:>12.4f}  {note}")
