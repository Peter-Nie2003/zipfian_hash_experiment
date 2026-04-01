"""Piecewise model for s_zm prediction.

Strategy
--------
Split data at s_cutoff = 0.45:
  LOW  (s < 0.45): Amplification regime — s_zm often >> s, model tuned for
                   steep/explosive growth.  Tested: L1–L5.
  HIGH (s ≥ 0.45): Compression regime   — re-fit Model N on this subset only.

Hard split at s=0.45 (data only has discrete s values: 0.3, 0.4, 0.5, ...).

Usage
-----
  python piecewise_model.py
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

CSV_PATH   = Path(__file__).resolve().parent / "grid_data.csv"
S_CUTOFF   = 0.45   # hard boundary between LOW and HIGH segments


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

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
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def pw(base, exp_):
    """Safe power: clips base to [ε, ∞) before raising."""
    return np.clip(base, 1e-12, None) ** exp_


def r2(y, yp):
    ss_res = np.sum((y - yp) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan


def rmse(y, yp):
    return np.sqrt(np.mean((y - yp) ** 2))


def mape(y, yp):
    mask = y > 0.01
    return np.mean(np.abs((y[mask] - yp[mask]) / y[mask])) * 100


def log_sq_loss(y, yp):
    """Scale-invariant loss: sum of squared log-ratio errors."""
    return np.sum((np.log(y) - np.log(np.clip(yp, 1e-9, None))) ** 2)


def fit_model(loss_fn, bounds, n_random=15, de_popsize=20, de_maxiter=3000, seed=42):
    """Multi-start optimiser: hand picks + random restarts + DE."""
    rng = np.random.default_rng(seed)
    lo  = np.array([b[0] for b in bounds])
    hi  = np.array([b[1] for b in bounds])
    best = None

    def _try(p0):
        nonlocal best
        r = minimize(loss_fn, p0, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 30000, "ftol": 1e-15, "gtol": 1e-11})
        if best is None or r.fun < best.fun:
            best = r

    # Random restarts
    for _ in range(n_random):
        _try(lo + rng.random(len(bounds)) * (hi - lo))

    # Differential evolution (global search)
    rd = differential_evolution(
        loss_fn, bounds, seed=seed, maxiter=de_maxiter, tol=1e-13,
        polish=True, workers=1, popsize=de_popsize,
    )
    if best is None or rd.fun < best.fun:
        best = rd

    # Final polish
    rp = minimize(loss_fn, best.x, method="L-BFGS-B", bounds=bounds,
                  options={"maxiter": 50000, "ftol": 1e-16, "gtol": 1e-12})
    if rp.fun < best.fun:
        best = rp

    return best.x


# ─────────────────────────────────────────────────────────────────────────────
# LOW segment models  (s < 0.45)
# ─────────────────────────────────────────────────────────────────────────────
#
# All five candidates are simple (≤4 parameters) to avoid overfitting on
# only 17 data points.

LOW_MODELS = {}   # name → (predict_fn, bounds, description)


def _register_low(name, fn, bounds, desc):
    LOW_MODELS[name] = (fn, bounds, desc)


# L1: pure power law in η and s
def _l1(s, eta, p):
    a, b, c = p
    return np.clip(a * pw(eta, b) * pw(s, c), 1e-9, None)

_register_low("L1", _l1,
    [(1e-6, 200), (0.01, 5), (-10, 5)],
    "a · η^b · s^c  (pure power law)")


# L2: additive boost, no decay  (s is floor)
def _l2(s, eta, p):
    a, b, c = p
    return np.clip(s + a * pw(eta, b) / pw(s, c), 1e-9, None)

_register_low("L2", _l2,
    [(1e-8, 200), (0.01, 5), (0.0, 12)],
    "s + a·η^b / s^c  (additive, no decay)")


# L3: power law + linear floor: keeps s_zm > s at small η
def _l3(s, eta, p):
    a, b, c, k = p
    return np.clip(a * pw(eta, b) / pw(s, c) + k * s, 1e-9, None)

_register_low("L3", _l3,
    [(1e-8, 200), (0.01, 5), (0.0, 12), (0.0, 5)],
    "a·η^b / s^c + k·s  (power law + linear floor)")


# L4: exponential amplification relative to s
def _l4(s, eta, p):
    a, b, c = p
    return np.clip(s * np.exp(a * pw(eta, b) / pw(s, c)), 1e-9, None)

_register_low("L4", _l4,
    [(1e-8, 20), (0.01, 5), (0.0, 10)],
    "s · exp(a · η^b / s^c)  (relative exponential)")


# L5: two-power additive — separate η regimes
def _l5(s, eta, p):
    a, b, c, d = p
    return np.clip(a * pw(eta, b) / pw(s, c) + d * pw(eta, 0.5), 1e-9, None)

_register_low("L5", _l5,
    [(1e-8, 200), (0.5, 5), (0.0, 12), (1e-8, 200)],
    "a·η^b / s^c + d·η^0.5  (two-power)")


# ─────────────────────────────────────────────────────────────────────────────
# HIGH segment model  (s ≥ 0.45) — Model N re-fitted
# ─────────────────────────────────────────────────────────────────────────────

def model_n(s, eta, p):
    """(s + a·η^b / s^c) · exp(−d·s^e · η^f)"""
    a, b, c, d, e, f = p
    boost = s + a * pw(eta, b) / pw(s, c)
    decay = np.exp(-d * pw(s, e) * pw(eta, f))
    return np.clip(boost * decay, 1e-9, None)


MODEL_N_BOUNDS = [
    (1e-6, 200.0),   # a
    (0.01,   5.0),   # b
    (0.0,   10.0),   # c
    (1e-6,  50.0),   # d
    (0.01,  10.0),   # e
    (0.01,   5.0),   # f
]


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SEP  = "=" * 105
    SEP2 = "─" * 105

    data = load_data()
    print(f"Loaded {len(data)} valid points (DR>3, s_zm<9.99)")

    s_arr   = np.array([d["s"]    for d in data])
    eta_arr = np.array([d["eta"]  for d in data])
    km_arr  = np.array([d["km"]   for d in data])
    s_zm    = np.array([d["s_zm"] for d in data])

    low_mask  = s_arr <  S_CUTOFF
    high_mask = s_arr >= S_CUTOFF

    print(f"\n  Split at s={S_CUTOFF}: "
          f"LOW={low_mask.sum()} pts (s∈{{0.3,0.4}}), "
          f"HIGH={high_mask.sum()} pts (s≥0.5)")

    s_low,   eta_low,   szm_low   = s_arr[low_mask],  eta_arr[low_mask],  s_zm[low_mask]
    s_high,  eta_high,  szm_high  = s_arr[high_mask], eta_arr[high_mask], s_zm[high_mask]
    km_low,  km_high               = km_arr[low_mask], km_arr[high_mask]

    # ── Per-s summary ─────────────────────────────────────────────────────────
    print(f"\n  Per-s point counts & s_zm ranges:")
    for sv in sorted(set(s_arr)):
        idx = np.where(np.isclose(s_arr, sv))[0]
        seg = "LOW " if sv < S_CUTOFF else "HIGH"
        print(f"    [{seg}] s={sv:.1f}  n={len(idx):3d}"
              f"  s_zm∈[{s_zm[idx].min():.3f}, {s_zm[idx].max():.3f}]"
              f"  η∈[{eta_arr[idx].min():.3f}, {eta_arr[idx].max():.3f}]")

    # ═══════════════════════════════════════════════════════════════════════════
    # Part 1 — Fit all LOW models
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n{SEP}")
    print("  PART 1: LOW SEGMENT  (s < 0.45)")
    print(SEP)

    low_results = {}  # name → (params, preds, mape_val)

    for name, (fn, bounds, desc) in LOW_MODELS.items():
        print(f"\n  [{name}] {desc}", flush=True)

        def loss(p, _fn=fn):
            yp = _fn(s_low, eta_low, p)
            return log_sq_loss(szm_low, yp)

        params = fit_model(loss, bounds)
        preds  = fn(s_low, eta_low, params)
        mp     = mape(szm_low, preds)
        rms    = rmse(szm_low, preds)
        r2_val = r2(szm_low, preds)
        low_results[name] = (params, preds, mp)

        print(f"    params: {[f'{v:.5g}' for v in params]}")
        print(f"    R²={r2_val:.4f}  RMSE={rms:.4f}  MAPE={mp:.1f}%")

        # Per-s breakdown within LOW
        for sv in sorted(set(s_low)):
            idx = np.where(np.isclose(s_low, sv))[0]
            print(f"      s={sv:.1f}: MAPE={mape(szm_low[idx], preds[idx]):.1f}%"
                  f"  RMSE={rmse(szm_low[idx], preds[idx]):.4f}"
                  f"  R²={r2(szm_low[idx], preds[idx]):.4f}")

    # Best LOW model
    best_low_name  = min(low_results, key=lambda n: low_results[n][2])
    best_low_params, best_low_preds_on_low, _ = low_results[best_low_name]
    best_low_fn    = LOW_MODELS[best_low_name][0]
    print(f"\n  ★ Best LOW model: [{best_low_name}]  "
          f"MAPE={low_results[best_low_name][2]:.1f}%")

    # ═══════════════════════════════════════════════════════════════════════════
    # Part 2 — Refit Model N on HIGH segment only
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n{SEP}")
    print("  PART 2: HIGH SEGMENT  (s ≥ 0.45) — Model N re-fitted")
    print(SEP)

    def loss_high(p):
        yp = model_n(s_high, eta_high, p)
        return log_sq_loss(szm_high, yp)

    print("\n  Fitting Model N on HIGH data …", flush=True)
    high_params = fit_model(loss_high, MODEL_N_BOUNDS, n_random=20, de_popsize=25)
    high_preds_on_high = model_n(s_high, eta_high, high_params)

    a, b, c, d, e, f = high_params
    print(f"\n  HIGH Model N params:")
    print(f"    a={a:.6f}  b={b:.6f}  c={c:.6f}")
    print(f"    d={d:.6f}  e={e:.6f}  f={f:.6f}")
    print(f"\n  Formula:  s_zm = (s + {a:.4f}·η^{b:.4f} / s^{c:.4f})"
          f" · exp(−{d:.4f}·s^{e:.4f}·η^{f:.4f})")
    print(f"\n  HIGH segment overall:  "
          f"R²={r2(szm_high, high_preds_on_high):.4f}  "
          f"RMSE={rmse(szm_high, high_preds_on_high):.4f}  "
          f"MAPE={mape(szm_high, high_preds_on_high):.1f}%")

    print(f"\n  Per-s (HIGH):")
    for sv in sorted(set(s_high)):
        idx = np.where(np.isclose(s_high, sv))[0]
        print(f"    s={sv:.1f}: n={len(idx):3d}"
              f"  MAPE={mape(szm_high[idx], high_preds_on_high[idx]):.1f}%"
              f"  RMSE={rmse(szm_high[idx], high_preds_on_high[idx]):.4f}"
              f"  R²={r2(szm_high[idx], high_preds_on_high[idx]):.4f}")

    # ═══════════════════════════════════════════════════════════════════════════
    # Part 3 — Combined piecewise model evaluation
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n{SEP}")
    print("  PART 3: COMBINED PIECEWISE MODEL")
    print(SEP)

    preds_combined = np.empty_like(s_zm)
    preds_combined[low_mask]  = best_low_fn(s_low, eta_low, best_low_params)
    preds_combined[high_mask] = model_n(s_high, eta_high, high_params)

    print(f"\n  Global (combined piecewise):")
    print(f"    R²   = {r2(s_zm, preds_combined):.4f}")
    print(f"    RMSE = {rmse(s_zm, preds_combined):.4f}")
    print(f"    MAPE = {mape(s_zm, preds_combined):.2f}%")

    print(f"\n  Per-s breakdown:")
    print(f"  {'s':>5}  {'seg':>4}  {'n':>4}  {'MAPE':>9}  {'RMSE':>10}  {'R²':>10}")
    print("  " + "─" * 60)
    for sv in sorted(set(s_arr)):
        idx = np.where(np.isclose(s_arr, sv))[0]
        seg = "LOW" if sv < S_CUTOFF else "HIGH"
        print(f"  {sv:>5.1f}  {seg:>4}  {len(idx):>4}"
              f"  {mape(s_zm[idx], preds_combined[idx]):>8.1f}%"
              f"  {rmse(s_zm[idx], preds_combined[idx]):>10.4f}"
              f"  {r2(s_zm[idx], preds_combined[idx]):>10.4f}")

    # ═══════════════════════════════════════════════════════════════════════════
    # Part 4 — Comparison: unified Model N vs piecewise
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n{SEP}")
    print("  PART 4: COMPARISON — Unified Model N (all data) vs Piecewise")
    print(SEP)

    # Re-fit Model N on ALL data for fair comparison
    print("\n  Fitting unified Model N on ALL data …", flush=True)

    def loss_all(p):
        yp = model_n(s_arr, eta_arr, p)
        return log_sq_loss(s_zm, yp)

    unified_params = fit_model(loss_all, MODEL_N_BOUNDS, n_random=20, de_popsize=25)
    preds_unified  = model_n(s_arr, eta_arr, unified_params)

    a2, b2, c2, d2, e2, f2 = unified_params
    print(f"\n  Unified Model N params:")
    print(f"    a={a2:.6f}  b={b2:.6f}  c={c2:.6f}")
    print(f"    d={d2:.6f}  e={e2:.6f}  f={f2:.6f}")

    print(f"\n  {'Model':35}  {'R²':>10}  {'RMSE':>10}  {'MAPE':>8}")
    print("  " + "─" * 70)
    print(f"  {'Unified Model N':35}  {r2(s_zm, preds_unified):>10.4f}"
          f"  {rmse(s_zm, preds_unified):>10.4f}  {mape(s_zm, preds_unified):>7.1f}%")
    print(f"  {'Piecewise (best LOW + HIGH N)':35}  {r2(s_zm, preds_combined):>10.4f}"
          f"  {rmse(s_zm, preds_combined):>10.4f}  {mape(s_zm, preds_combined):>7.1f}%")

    # Per-s comparison
    print(f"\n  Per-s comparison:")
    print(f"  {'s':>5}  {'Unified MAPE':>14}  {'Piecewise MAPE':>16}  {'Δ (neg=better)':>16}")
    print("  " + "─" * 60)
    for sv in sorted(set(s_arr)):
        idx = np.where(np.isclose(s_arr, sv))[0]
        m_uni  = mape(s_zm[idx], preds_unified[idx])
        m_pw   = mape(s_zm[idx], preds_combined[idx])
        delta  = m_pw - m_uni
        flag   = " ←" if delta < -2 else ""
        print(f"  {sv:>5.1f}  {m_uni:>13.1f}%  {m_pw:>15.1f}%  {delta:>+15.1f}%{flag}")

    # ═══════════════════════════════════════════════════════════════════════════
    # Part 5 — Detailed predictions (low-s focus)
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n{SEP}")
    print("  PART 5: DETAILED PREDICTIONS  (sorted by s, then K/M)")
    print(f"  Showing LOW (s<{S_CUTOFF}) with all models + HIGH top offenders")
    print(SEP)

    print(f"\n  --- LOW segment: all candidate models ---")
    header = (f"  {'s':>5}  {'K/M':>7}  {'η':>10}  {'true':>9}  "
              + "".join(f"  [{n}]{'' :>3}" for n in LOW_MODELS) + "")
    print(header)
    print("  " + "─" * 105)

    order_low = np.lexsort((km_low, s_low))
    for i in order_low:
        true_val = szm_low[i]
        preds_row = "  ".join(
            f"[{n}]{LOW_MODELS[n][0](np.array([s_low[i]]), np.array([eta_low[i]]), p)[0]:>7.3f}"
            for n, (_, _, _) in LOW_MODELS.items()
            for p in [low_results[n][0]]
        )
        print(f"  {s_low[i]:>5.1f}  {km_low[i]:>7.2f}  {eta_low[i]:>10.4f}"
              f"  {true_val:>9.4f}  {preds_row}")

    print(f"\n  --- HIGH segment: preds (s≥0.45), top 10 worst ---")
    print(f"  {'s':>5}  {'K/M':>7}  {'η':>10}  {'true':>9}  {'pred':>9}  {'pct_err':>9}")
    print("  " + "─" * 65)
    errs_high = np.abs(szm_high - high_preds_on_high) / szm_high * 100
    worst_idx = np.argsort(errs_high)[::-1][:15]
    for i in worst_idx:
        print(f"  {s_high[i]:>5.1f}  {km_high[i]:>7.2f}  {eta_high[i]:>10.4f}"
              f"  {szm_high[i]:>9.4f}  {high_preds_on_high[i]:>9.4f}"
              f"  {errs_high[i]:>8.1f}%")

    # ═══════════════════════════════════════════════════════════════════════════
    # Part 6 — Summary formulas
    # ═══════════════════════════════════════════════════════════════════════════
    print(f"\n{SEP}")
    print("  PART 6: FINAL PIECEWISE FORMULAS")
    print(SEP)

    blf  = LOW_MODELS[best_low_name][0]
    blp  = best_low_params
    desc = LOW_MODELS[best_low_name][2]

    print(f"\n  For s < {S_CUTOFF}  [{best_low_name}]:  {desc}")
    print(f"    params = {[f'{v:.6f}' for v in blp]}")
    print(f"\n  For s ≥ {S_CUTOFF}  [Model N]:")
    print(f"    s_zm = (s + {a:.4f}·η^{b:.4f} / s^{c:.4f})"
          f" · exp(−{d:.4f}·s^{e:.4f}·η^{f:.4f})")

    # Quick sanity check at representative points
    print(f"\n  Sanity checks (piecewise prediction):")
    checks = [
        (0.3, 0.43, "s=0.3, K/M=0.5  [LOW]"),
        (0.3, 0.85, "s=0.3, K/M=1    [LOW]"),
        (0.3, 1.69, "s=0.3, K/M=2    [LOW]"),
        (0.3, 2.52, "s=0.3, K/M=3    [LOW]"),
        (0.3, 5.00, "s=0.3, K/M=6    [LOW]"),
        (0.3, 6.66, "s=0.3, K/M=8    [LOW]"),
        (0.4, 0.36, "s=0.4, K/M=0.5  [LOW]"),
        (0.4, 0.70, "s=0.4, K/M=1    [LOW]"),
        (0.4, 3.29, "s=0.4, K/M=5    [LOW]"),
        (0.5, 0.51, "s=0.5, K/M=1    [HIGH]"),
        (0.5, 4.03, "s=0.5, K/M=10   [HIGH]"),
        (1.0, 0.034,"s=1.0, K/M=1    [HIGH]"),
        (2.0, 0.002,"s=2.0, K/M=1    [HIGH]"),
    ]
    print(f"  {'s':>5}  {'η':>10}  {'pred':>10}  note")
    for sv, etav, note in checks:
        s_v   = np.array([sv])
        eta_v = np.array([etav])
        if sv < S_CUTOFF:
            yp = blf(s_v, eta_v, blp)[0]
        else:
            yp = model_n(s_v, eta_v, high_params)[0]
        print(f"  {sv:>5.1f}  {etav:>10.4f}  {yp:>10.4f}  {note}")
