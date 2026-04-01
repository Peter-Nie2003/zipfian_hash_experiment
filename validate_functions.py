"""Validate candidate equations f(s, K, M) → (s_zm, q_zm) against grid_data.csv."""
from __future__ import annotations

import os, csv, warnings
from pathlib import Path

_project_cache_dir = Path(__file__).resolve().parent / ".cache"
_mpl_cache_dir = _project_cache_dir / "matplotlib"
os.environ.setdefault("XDG_CACHE_HOME", str(_project_cache_dir))
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache_dir))

import numpy as np
from scipy.optimize import curve_fit, minimize

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_data(path: str = "grid_data.csv"):
    with open(path) as f:
        rows = list(csv.DictReader(f))

    data = []
    for r in rows:
        if r["fitted_s_zm"] == "" or r["fitted_q_zm"] == "":
            continue
        s_zm = float(r["fitted_s_zm"])
        q_zm = float(r["fitted_q_zm"])
        # Exclude degenerate fits: s_zm hitting upper bound (10.0) or DR <= 1.5
        if s_zm >= 9.99:
            continue
        dr = float(r["DR"]) if r["DR"] else 0
        data.append({
            "s": float(r["s_initial"]),
            "K": int(r["K"]),
            "M": int(r["M"]),
            "km": float(r["K_over_M"]),
            "eta": float(r["eta"]),
            "cv": float(r["cv"]),
            "cv_theory": float(r["cv_theory"]),
            "gini": float(r["gini"]),
            "s_zm": s_zm,
            "q_zm": q_zm,
            "s_zipf": float(r["fitted_s_zipf"]),
            "DR": dr,
        })
    return data


def generalized_harmonic(K: int, s: float) -> float:
    if s == 0:
        return float(K)
    return np.sum(1.0 / np.arange(1, K + 1) ** s)


# ---------------------------------------------------------------------------
# Candidate models for s_zm
# ---------------------------------------------------------------------------

def model_1_power(params, s, eta):
    """s_zm = s / (1 + c1 * eta)^c2"""
    c1, c2 = params
    return s / (1 + c1 * eta) ** c2

def model_2_sigmoid(params, s, eta):
    """s_zm = s / (1 + (eta / eta0)^alpha)"""
    eta0, alpha = params
    return s / (1 + (eta / eta0) ** alpha)

def model_3_cv_power(params, s, cv_theory):
    """s_zm = s * cv_theory^beta  (only valid when cv_theory > 0)"""
    beta, = params
    return s * cv_theory ** beta

def model_4_log(params, s, eta):
    """s_zm = s * (1 + a * ln(1 + eta))^(-b)"""
    a, b = params
    return s * (1 + a * np.log(1 + eta)) ** (-b)

def model_5_eta_direct(params, s, eta):
    """s_zm = s * exp(-a * eta^b)"""
    a, b = params
    return s * np.exp(-a * eta ** b)

def model_6_harmonic(data_points, params):
    """s_zm via CV matching: find s_zm such that CV_Zipf(s_zm, M) ≈ CV_bucket(s, K, M)
    Uses: s_zm = a * s^b * cv_theory^c  (more flexible parametric)"""
    a, b, c = params
    results = []
    for d in data_points:
        results.append(a * d["s"] ** b * d["cv_theory"] ** c)
    return np.array(results)

def model_7_full(params, s, eta, km):
    """s_zm = s / (1 + c1 * eta^c2 * km^c3)  — uses both eta and K/M"""
    c1, c2, c3 = params
    return s / (1 + c1 * eta ** c2 * km ** c3)

def model_8_eta_only(params, s, eta):
    """s_zm = s * (c1 / (c1 + eta^c2))  — another sigmoid form"""
    c1, c2 = params
    return s * (c1 / (c1 + eta ** c2))


# ---------------------------------------------------------------------------
# Fit + evaluate
# ---------------------------------------------------------------------------

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot

def mape(y_true, y_pred):
    mask = np.abs(y_true) > 0.01
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def fit_model(model_fn, x_arrays, y_true, p0, bounds=None):
    """Generic fitter using least-squares minimization."""
    def loss(params):
        y_pred = model_fn(params, *x_arrays)
        return np.sum((y_true - y_pred) ** 2)

    if bounds is None:
        bounds_opt = None
    else:
        bounds_opt = bounds

    result = minimize(loss, p0, method="L-BFGS-B", bounds=bounds_opt)
    return result.x


def evaluate(name, y_true, y_pred, params_str=""):
    r2 = r_squared(y_true, y_pred)
    rm = rmse(y_true, y_pred)
    ma = mae(y_true, y_pred)
    mp = mape(y_true, y_pred)
    max_err = np.max(np.abs(y_true - y_pred))
    print(f"  {name:<45} R²={r2:.6f}  RMSE={rm:.6f}  MAE={ma:.6f}  MAPE={mp:.1f}%  MaxErr={max_err:.4f}")
    if params_str:
        print(f"    params: {params_str}")
    return r2


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    data = load_data()
    print(f"Loaded {len(data)} valid data points (excluding degenerate/failed fits)")

    # Split into subsets for analysis
    all_pts = data
    valid_dr3 = [d for d in data if d["DR"] > 3]
    zm_pts = [d for d in valid_dr3 if d["q_zm"] > 0.5]
    zipf_pts = [d for d in valid_dr3 if d["q_zm"] <= 0.5]

    print(f"  DR > 3: {len(valid_dr3)}  (pure Zipf: {len(zipf_pts)}, genuine ZM: {len(zm_pts)})")
    print()

    # ===== Fit s_zm models on ALL valid points (DR > 3) =====
    pts = valid_dr3
    s_arr = np.array([d["s"] for d in pts])
    eta_arr = np.array([d["eta"] for d in pts])
    cv_arr = np.array([d["cv_theory"] for d in pts])
    km_arr = np.array([d["km"] for d in pts])
    s_zm_true = np.array([d["s_zm"] for d in pts])

    print("=" * 110)
    print(f"  PREDICTING s_zm  —  {len(pts)} points with DR > 3")
    print("=" * 110)

    # --- Model 1: s / (1 + c1*eta)^c2 ---
    p1 = fit_model(model_1_power, (s_arr, eta_arr), s_zm_true,
                   p0=[0.1, 0.5], bounds=[(1e-6, 10), (0.01, 5)])
    pred1 = model_1_power(p1, s_arr, eta_arr)
    evaluate("M1: s/(1+c1·η)^c2", s_zm_true, pred1, f"c1={p1[0]:.6f}, c2={p1[1]:.6f}")

    # --- Model 2: s / (1 + (eta/eta0)^alpha) ---
    p2 = fit_model(model_2_sigmoid, (s_arr, eta_arr), s_zm_true,
                   p0=[1.0, 0.5], bounds=[(1e-4, 1000), (0.01, 5)])
    pred2 = model_2_sigmoid(p2, s_arr, eta_arr)
    evaluate("M2: s/(1+(η/η₀)^α)", s_zm_true, pred2, f"η₀={p2[0]:.6f}, α={p2[1]:.6f}")

    # --- Model 3: s * cv^beta ---
    p3 = fit_model(model_3_cv_power, (s_arr, cv_arr), s_zm_true,
                   p0=[0.5], bounds=[(0.01, 5)])
    pred3 = model_3_cv_power(p3, s_arr, cv_arr)
    evaluate("M3: s·CV_theory^β", s_zm_true, pred3, f"β={p3[0]:.6f}")

    # --- Model 4: s * (1 + a*ln(1+eta))^(-b) ---
    p4 = fit_model(model_4_log, (s_arr, eta_arr), s_zm_true,
                   p0=[1.0, 0.5], bounds=[(1e-4, 100), (0.01, 5)])
    pred4 = model_4_log(p4, s_arr, eta_arr)
    evaluate("M4: s·(1+a·ln(1+η))^(-b)", s_zm_true, pred4, f"a={p4[0]:.6f}, b={p4[1]:.6f}")

    # --- Model 5: s * exp(-a * eta^b) ---
    p5 = fit_model(model_5_eta_direct, (s_arr, eta_arr), s_zm_true,
                   p0=[0.1, 0.3], bounds=[(1e-6, 10), (0.01, 3)])
    pred5 = model_5_eta_direct(p5, s_arr, eta_arr)
    evaluate("M5: s·exp(-a·η^b)", s_zm_true, pred5, f"a={p5[0]:.6f}, b={p5[1]:.6f}")

    # --- Model 6: a * s^b * cv^c ---
    def m6_loss(params):
        pred = model_6_harmonic(pts, params)
        return np.sum((s_zm_true - pred) ** 2)
    from scipy.optimize import minimize as sp_minimize
    res6 = sp_minimize(m6_loss, [1.0, 1.0, 0.5], method="L-BFGS-B",
                       bounds=[(1e-4, 100), (0.1, 5), (0.01, 5)])
    p6 = res6.x
    pred6 = model_6_harmonic(pts, p6)
    evaluate("M6: a·s^b·CV^c", s_zm_true, pred6, f"a={p6[0]:.6f}, b={p6[1]:.6f}, c={p6[2]:.6f}")

    # --- Model 7: s / (1 + c1 * eta^c2 * km^c3) ---
    p7 = fit_model(model_7_full, (s_arr, eta_arr, km_arr), s_zm_true,
                   p0=[0.1, 0.5, 0.0], bounds=[(1e-6, 100), (0.01, 5), (-2, 2)])
    pred7 = model_7_full(p7, s_arr, eta_arr, km_arr)
    evaluate("M7: s/(1+c1·η^c2·(K/M)^c3)", s_zm_true, pred7,
             f"c1={p7[0]:.6f}, c2={p7[1]:.6f}, c3={p7[2]:.6f}")

    # --- Model 8: s * c1/(c1 + eta^c2) ---
    p8 = fit_model(model_8_eta_only, (s_arr, eta_arr), s_zm_true,
                   p0=[1.0, 0.5], bounds=[(1e-4, 1000), (0.01, 5)])
    pred8 = model_8_eta_only(p8, s_arr, eta_arr)
    evaluate("M8: s·c1/(c1+η^c2)", s_zm_true, pred8, f"c1={p8[0]:.6f}, c2={p8[1]:.6f}")

    # ===== Detailed error analysis for best models =====
    print()
    print("=" * 110)
    print("  DETAILED ERROR BY s VALUE (best 2 models)")
    print("=" * 110)

    # Find top 2 by R²
    models_r2 = []
    for name, pred, params in [
        ("M1", pred1, p1), ("M2", pred2, p2), ("M3", pred3, p3),
        ("M4", pred4, p4), ("M5", pred5, p5), ("M6", pred6, p6),
        ("M7", pred7, p7), ("M8", pred8, p8),
    ]:
        models_r2.append((name, r_squared(s_zm_true, pred), pred))
    models_r2.sort(key=lambda x: -x[1])
    best_two = models_r2[:2]

    for model_name, _, pred_all in best_two:
        print(f"\n  --- {model_name} error breakdown by s ---")
        print(f"  {'s':>5} {'n':>4} {'RMSE':>10} {'MAE':>10} {'MAPE':>8} {'MaxErr':>10}")
        s_unique = sorted(set(d["s"] for d in pts))
        for sv in s_unique:
            idx = [i for i, d in enumerate(pts) if d["s"] == sv]
            if not idx:
                continue
            yt = s_zm_true[idx]
            yp = pred_all[idx]
            print(f"  {sv:>5.1f} {len(idx):>4} {rmse(yt,yp):>10.6f} {mae(yt,yp):>10.6f} "
                  f"{mape(yt,yp):>8.1f}% {np.max(np.abs(yt-yp)):>10.6f}")

    # ===== Predict q_zm (on genuine ZM points only) =====
    print()
    print("=" * 110)
    print(f"  PREDICTING q_zm  —  {len(zm_pts)} genuine ZM points (q > 0.5, DR > 3)")
    print("=" * 110)

    if len(zm_pts) > 3:
        s_q = np.array([d["s"] for d in zm_pts])
        eta_q = np.array([d["eta"] for d in zm_pts])
        km_q = np.array([d["km"] for d in zm_pts])
        M_q = np.array([d["M"] for d in zm_pts])
        q_true = np.array([d["q_zm"] for d in zm_pts])

        # Q1: q = a * eta^b
        def q_model_1(params, eta):
            a, b = params
            return a * eta ** b
        pq1 = fit_model(q_model_1, (eta_q,), q_true,
                        p0=[1.0, 1.0], bounds=[(1e-6, 1e6), (-5, 5)])
        predq1 = q_model_1(pq1, eta_q)
        evaluate("Q1: a·η^b", q_true, predq1, f"a={pq1[0]:.4f}, b={pq1[1]:.4f}")

        # Q2: q = a * (K/M)^b * s^c
        def q_model_2(params, km, s):
            a, b, c = params
            return a * km ** b * s ** c
        pq2 = fit_model(q_model_2, (km_q, s_q), q_true,
                        p0=[1.0, -0.5, -1.0], bounds=[(1e-6, 1e6), (-5, 5), (-10, 10)])
        predq2 = q_model_2(pq2, km_q, s_q)
        evaluate("Q2: a·(K/M)^b·s^c", q_true, predq2, f"a={pq2[0]:.4f}, b={pq2[1]:.4f}, c={pq2[2]:.4f}")

        # Q3: q = a / (s^b * M^c) * K^d  — full 4-param
        def q_model_3(params, s, K, M):
            a, b, c = params
            return a * (K / M) ** b / s ** c
        pq3 = fit_model(q_model_3, (s_q, np.array([d["K"] for d in zm_pts]).astype(float), M_q.astype(float)), q_true,
                        p0=[10.0, 0.5, 2.0], bounds=[(1e-6, 1e6), (-5, 5), (-10, 10)])
        predq3 = q_model_3(pq3, s_q, np.array([d["K"] for d in zm_pts]).astype(float), M_q.astype(float))
        evaluate("Q3: a·(K/M)^b/s^c", q_true, predq3, f"a={pq3[0]:.4f}, b={pq3[1]:.4f}, c={pq3[2]:.4f}")

        # Q4: q = a * eta^b / s^c
        def q_model_4(params, eta, s):
            a, b, c = params
            return a * eta ** b / s ** c
        pq4 = fit_model(q_model_4, (eta_q, s_q), q_true,
                        p0=[1.0, 0.5, 2.0], bounds=[(1e-6, 1e6), (-5, 5), (-10, 10)])
        predq4 = q_model_4(pq4, eta_q, s_q)
        evaluate("Q4: a·η^b/s^c", q_true, predq4, f"a={pq4[0]:.4f}, b={pq4[1]:.4f}, c={pq4[2]:.4f}")

        # Show actual vs predicted for best q model
        print()
        print("  --- Detailed q_zm predictions (Q4) ---")
        print(f"  {'s':>5} {'K':>8} {'M':>6} {'K/M':>6} {'η':>10} {'q_actual':>10} {'q_pred':>10} {'error':>10}")
        for i, d in enumerate(zm_pts):
            pred_val = predq4[i]
            err = q_true[i] - pred_val
            print(f"  {d['s']:>5.1f} {d['K']:>8,} {d['M']:>6,} {d['km']:>6.0f} {d['eta']:>10.3f} "
                  f"{q_true[i]:>10.2f} {pred_val:>10.2f} {err:>+10.2f}")

    # ===== Show sample predictions for the best s_zm model =====
    print()
    print("=" * 110)
    print("  SAMPLE PREDICTIONS — best s_zm model on verification points (different M)")
    print("=" * 110)
    best_name = models_r2[0][0]
    best_pred_full = models_r2[0][2]

    verify_pts = [(i, d) for i, d in enumerate(pts) if d["M"] != 1000]
    if verify_pts:
        print(f"  {'s':>5} {'K':>8} {'M':>6} {'K/M':>6} {'η':>10} {'s_zm_true':>10} {'s_zm_pred':>10} {'error':>10} {'pct_err':>10}")
        for i, d in verify_pts:
            err = s_zm_true[i] - best_pred_full[i]
            pct = abs(err / s_zm_true[i]) * 100 if s_zm_true[i] > 0.01 else 0
            print(f"  {d['s']:>5.1f} {d['K']:>8,} {d['M']:>6,} {d['km']:>6.0f} {d['eta']:>10.3f} "
                  f"{s_zm_true[i]:>10.4f} {best_pred_full[i]:>10.4f} {err:>+10.4f} {pct:>9.1f}%")
