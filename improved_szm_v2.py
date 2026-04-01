"""Second iteration: models that capture the sign-flip in d(s_zm)/d(η).

Key insight from v1:
  - For s ≤ 0.4:  s_zm INCREASES with K/M  (can be 8× larger than s)
  - For s ≥ 0.5:  s_zm DECREASES with K/M  (can fall to 0.18)
  - The direction flip happens around s* ≈ 0.44

Physical picture:
  • Small s (heavy-tail): adding more keys per bucket AMPLIFIES inequality → higher s_zm
  • Larger s (lighter-tail): averaging many keys per bucket SMOOTHS distribution → lower s_zm

New model families:
  M: s * exp(a·η^b·(s_c − s))         — sign flip via (s_c − s), 3 params
  N: (s + a·η^b/s^c) · exp(−d·s^e·η^f) — additive boost + multiplicative decay
  O: s·(1+a·η^b)/(1+a·s^d·η^b)        — shared "activity" a·η^b, cancel for large s
  P: Soft ensemble of v1 best D + G    — blended via sigmoid(k·(s−s₀))
  Q: s * exp(a·η^b·s^c)  (log-space fit, unrestricted c)
  R: 4-param sign-flip: s·exp((p−q·s)·η^r)
  S: s·exp(a·η^b) / (1 + c·η^d·s^e)   — competing exp numerator, poly denominator
"""
from __future__ import annotations

import os, csv, warnings
from pathlib import Path

_project_cache_dir = Path(__file__).resolve().parent / ".cache"
_mpl_cache_dir = _project_cache_dir / "matplotlib"
os.environ.setdefault("XDG_CACHE_HOME", str(_project_cache_dir))
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache_dir))

import numpy as np
from scipy.optimize import minimize, differential_evolution
from scipy.special import expit  # stable sigmoid

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────────────────────

def load_data(path: str = "grid_data.csv"):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    data = []
    for r in rows:
        if r["fitted_s_zm"] == "" or r["fitted_q_zm"] == "":
            continue
        s_zm = float(r["fitted_s_zm"])
        if s_zm >= 9.99:
            continue
        dr = float(r["DR"]) if r["DR"] else 0
        if dr <= 3:
            continue
        data.append({
            "s":    float(r["s_initial"]),
            "K":    int(r["K"]),
            "M":    int(r["M"]),
            "km":   float(r["K_over_M"]),
            "eta":  float(r["eta"]),
            "s_zm": s_zm,
            "DR":   dr,
        })
    return data


# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────

def rmse(y, yp): return np.sqrt(np.mean((y - yp) ** 2))
def r2(y, yp):   return 1 - np.sum((y-yp)**2)/np.sum((y-y.mean())**2)
def mape(y, yp):
    m = np.abs(y) > 0.01
    return np.mean(np.abs((y[m] - yp[m]) / y[m])) * 100

def log_sq(y, yp): return np.sum((np.log(y) - np.log(np.clip(yp, 1e-9, None)))**2)
def sq(y, yp):     return np.sum((y - yp)**2)

def pw(b, e): return np.clip(b, 1e-12, None) ** e


# ──────────────────────────────────────────────────────────────────────────────
# Optimizer
# ──────────────────────────────────────────────────────────────────────────────

def opt(loss_fn, p0, bounds, use_de=True):
    best = None
    rng = np.random.default_rng(99)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    for _ in range(4):
        p = lo + rng.random(len(p0)) * (hi - lo)
        r = minimize(loss_fn, p, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-11})
        if best is None or r.fun < best.fun:
            best = r
    r0 = minimize(loss_fn, p0, method="L-BFGS-B", bounds=bounds,
                  options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-11})
    if r0.fun < best.fun:
        best = r0
    if use_de:
        try:
            rd = differential_evolution(loss_fn, bounds, seed=99, maxiter=1000,
                                        tol=1e-12, polish=True, workers=1)
            if rd.fun < best.fun:
                best = rd
        except Exception:
            pass
    return best.x


# ──────────────────────────────────────────────────────────────────────────────
# Re-implement top v1 baselines for comparison
# ──────────────────────────────────────────────────────────────────────────────

def baseline_G(s, eta, km):
    """v1 Model G: s·exp(a·(η/s^k)^b)"""
    def loss(p):
        a, b, k = p
        return log_sq(s_zm_g, s * np.exp(a * pw(eta / pw(s, k), b)))
    # Need s_zm — accessed via closure; we fill it in fit_all
    raise NotImplementedError  # will be inlined in fit_all

def baseline_D(s, eta, km, s_zm):
    def loss(p):
        a, b, c, d = p
        return sq(s_zm, s + a * pw(eta, b) * pw(km, c) / pw(s, d))
    p = opt(loss, [0.1, 1.0, 0.5, 2.0], [(1e-6,100),(0.01,5),(-3,3),(0,10)])
    return s + p[0] * pw(eta, p[1]) * pw(km, p[2]) / pw(s, p[3])

def baseline_G_fit(s, eta, km, s_zm):
    def loss(p):
        a, b, k = p
        return log_sq(s_zm, s * np.exp(a * pw(eta / pw(s, k), b)))
    p = opt(loss, [0.3, 0.5, 1.0], [(-10,10),(0.01,5),(-3,5)])
    return s * np.exp(p[0] * pw(eta / pw(s, p[2]), p[1]))

def baseline_M7(s, eta, km, s_zm):
    def loss(p):
        c1, c2, c3 = p
        return sq(s_zm, s / (1 + c1 * pw(eta, c2) * pw(km, c3)))
    p = opt(loss, [0.02, 0.6, 0.5], [(1e-6,100),(0.01,5),(-2,2)])
    return s / (1 + p[0] * pw(eta, p[1]) * pw(km, p[2]))


# ──────────────────────────────────────────────────────────────────────────────
# New model implementations
# ──────────────────────────────────────────────────────────────────────────────

def model_M(s, eta, km, s_zm):
    """s · exp(a · η^b · (s_c − s))  — sign flip at s = s_c."""
    def loss(p):
        a, b, sc = p
        pred = s * np.exp(a * pw(eta, b) * (sc - s))
        return log_sq(s_zm, pred)
    p = opt(loss, [1.0, 0.5, 0.44],
            [(0.01, 100), (0.1, 5), (0.3, 1.0)])
    pred = s * np.exp(p[0] * pw(eta, p[1]) * (p[2] - s))
    print(f"    M params: a={p[0]:.4f}  b={p[1]:.4f}  s_c={p[2]:.4f}")
    return pred


def model_N(s, eta, km, s_zm):
    """(s + a·η^b/s^c) · exp(−d·s^e·η^f)"""
    def loss(p):
        a, b, c, d, e, f = p
        boost = s + a * pw(eta, b) / pw(s, c)
        decay = np.exp(-d * pw(s, e) * pw(eta, f))
        return log_sq(s_zm, boost * decay)
    p = opt(loss, [0.1, 1.0, 2.0, 0.1, 1.0, 0.5],
            [(1e-6,100),(0.01,5),(0,10),(1e-6,50),(0.01,10),(0.01,5)])
    boost = s + p[0] * pw(eta, p[1]) / pw(s, p[2])
    decay = np.exp(-p[3] * pw(s, p[4]) * pw(eta, p[5]))
    print(f"    N params: a={p[0]:.4f} b={p[1]:.4f} c={p[2]:.4f} "
          f"d={p[3]:.4f} e={p[4]:.4f} f={p[5]:.4f}")
    return boost * decay


def model_O(s, eta, km, s_zm):
    """s · (1 + a·η^b) / (1 + a·s^d·η^b)  — shared activity, natural cancellation."""
    def loss(p):
        a, b, d = p
        act = a * pw(eta, b)
        pred = s * (1 + act) / (1 + act * pw(s, d))
        return log_sq(s_zm, pred)
    p = opt(loss, [5.0, 1.0, 3.0],
            [(1e-4, 1e4), (0.1, 5), (0.1, 10)])
    act = p[0] * pw(eta, p[1])
    pred = s * (1 + act) / (1 + act * pw(s, p[2]))
    print(f"    O params: a={p[0]:.4f}  b={p[1]:.4f}  d={p[2]:.4f}")
    return pred


def model_P(s, eta, km, s_zm):
    """Soft ensemble: blend = sigmoid(k·(s₀−s))·D + sigmoid(k·(s−s₀))·G"""
    pred_d = baseline_D(s, eta, km, s_zm)
    pred_g = baseline_G_fit(s, eta, km, s_zm)

    def loss(p):
        k, s0 = p
        w = expit(k * (s0 - s))          # weight for D (large when s < s0)
        pred = w * pred_d + (1 - w) * pred_g
        return log_sq(s_zm, pred)
    p = opt(loss, [20.0, 0.44], [(1.0, 200), (0.3, 0.8)], use_de=False)
    k, s0 = p
    w = expit(k * (s0 - s))
    pred = w * pred_d + (1 - w) * pred_g
    print(f"    P params: k={k:.2f}  s₀={s0:.4f}  "
          f"[s=0.3 w={float(expit(k*(s0-0.3))):.3f}, "
          f"s=0.5 w={float(expit(k*(s0-0.5))):.3f}, "
          f"s=1.0 w={float(expit(k*(s0-1.0))):.3f}]")
    return pred


def model_R(s, eta, km, s_zm):
    """s · exp((p − q·s) · η^r)  — 4-param linear coefficient in s for exponent."""
    def loss(params):
        p, q, r, offset = params
        exp_arg = (p - q * s) * pw(eta, r) + offset
        pred = s * np.exp(exp_arg)
        return log_sq(s_zm, pred)
    params = opt(loss, [2.0, 4.0, 0.5, 0.0],
                 [(-20, 20), (-20, 20), (0.1, 5), (-5, 5)])
    p, q, r, offset = params
    pred = s * np.exp((p - q * s) * pw(eta, r) + offset)
    print(f"    R params: p={p:.4f}  q={q:.4f}  r={r:.4f}  offset={offset:.4f}")
    return pred


def model_S(s, eta, km, s_zm):
    """s · exp(a·η^b) / (1 + c·η^d·s^e)  — exp numerator vs poly denominator."""
    def loss(params):
        a, b, c, d, e = params
        pred = s * np.exp(a * pw(eta, b)) / (1 + c * pw(eta, d) * pw(s, e))
        return log_sq(s_zm, pred)
    p = opt(loss, [0.5, 0.5, 1.0, 0.5, 2.0],
            [(1e-4, 20), (0.1, 5), (1e-4, 1e4), (0.1, 5), (0.01, 10)])
    pred = s * np.exp(p[0] * pw(eta, p[1])) / (1 + p[2] * pw(eta, p[3]) * pw(s, p[4]))
    print(f"    S params: a={p[0]:.4f}  b={p[1]:.4f}  c={p[2]:.4f}  "
          f"d={p[3]:.4f}  e={p[4]:.4f}")
    return pred


def model_T(s, eta, km, s_zm):
    """Log-linear with quadratic in log(η): exp(a + b·ln s + c·ln η + d·(ln η)²)"""
    ls  = np.log(np.clip(s, 1e-12, None))
    le  = np.log(np.clip(eta, 1e-12, None))
    ly  = np.log(np.clip(s_zm, 1e-12, None))
    A   = np.column_stack([np.ones(len(s_zm)), ls, le, le**2])
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    def loss(p):
        pred = np.exp(p[0] + p[1]*ls + p[2]*le + p[3]*le**2)
        return log_sq(s_zm, pred)
    p = opt(loss, coef, [(-10,10)]*4, use_de=False)
    pred = np.exp(p[0] + p[1]*ls + p[2]*le + p[3]*le**2)
    print(f"    T params: a={p[0]:.4f}  b_s={p[1]:.4f}  c_e={p[2]:.4f}  d_e²={p[3]:.4f}")
    return pred


def model_U(s, eta, km, s_zm):
    """6-feat log-linear: exp(a + b·ln s + c·ln η + d·ln s·ln η + e·(ln η)² + f·(ln s)²)"""
    ls  = np.log(np.clip(s, 1e-12, None))
    le  = np.log(np.clip(eta, 1e-12, None))
    ly  = np.log(np.clip(s_zm, 1e-12, None))
    A   = np.column_stack([np.ones(len(s_zm)), ls, le, ls*le, le**2, ls**2])
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    def loss(p):
        pred = np.exp(p[0] + p[1]*ls + p[2]*le + p[3]*ls*le + p[4]*le**2 + p[5]*ls**2)
        return log_sq(s_zm, pred)
    p = opt(loss, coef, [(-10,10)]*6, use_de=False)
    pred = np.exp(p[0] + p[1]*ls + p[2]*le + p[3]*ls*le + p[4]*le**2 + p[5]*ls**2)
    print(f"    U params: intercept={p[0]:.4f}  b_s={p[1]:.4f}  c_e={p[2]:.4f}  "
          f"d_se={p[3]:.4f}  e_e²={p[4]:.4f}  f_s²={p[5]:.4f}")
    return pred


# ──────────────────────────────────────────────────────────────────────────────
# Cross-validation
# ──────────────────────────────────────────────────────────────────────────────

def kfold_cv_fn(fit_fn, s, eta, km, s_zm, k=5, seed=0):
    rng  = np.random.default_rng(seed)
    idx  = rng.permutation(len(s_zm))
    folds = np.array_split(idx, k)
    errs  = []
    for i in range(k):
        val   = folds[i].astype(int)
        train = np.concatenate([folds[j] for j in range(k) if j!=i]).astype(int)
        yp_val = fit_fn(s[train], eta[train], km[train], s_zm[train])
        # We need to get predictions on val, but fit_fn returns train predictions
        # — wrap so we return a predictor
        pass
    # Simpler: just report in-sample stability via bootstrap R² variation
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    data = load_data()
    n = len(data)
    print(f"Loaded {n} valid DR>3 points\n")

    s_arr   = np.array([d["s"]   for d in data])
    eta_arr = np.array([d["eta"] for d in data])
    km_arr  = np.array([d["km"]  for d in data])
    s_zm    = np.array([d["s_zm"] for d in data])

    idx_03 = np.where(np.isclose(s_arr, 0.3))[0]
    idx_04 = np.where(np.isclose(s_arr, 0.4))[0]
    idx_05 = np.where(np.isclose(s_arr, 0.5))[0]
    idx_hi = np.where(s_arr >= 0.6)[0]

    def evaluate(name, yp, verbose=True):
        yp = np.clip(yp, 1e-6, 20.0)
        r2v   = r2(s_zm, yp)
        rmse_ = rmse(s_zm, yp)
        mape_ = mape(s_zm, yp)
        m03   = mape(s_zm[idx_03], yp[idx_03]) if len(idx_03) else float("nan")
        m04   = mape(s_zm[idx_04], yp[idx_04]) if len(idx_04) else float("nan")
        m05   = mape(s_zm[idx_05], yp[idx_05]) if len(idx_05) else float("nan")
        mhi   = mape(s_zm[idx_hi], yp[idx_hi]) if len(idx_hi) else float("nan")
        if verbose:
            print(f"  R²={r2v:.6f}  RMSE={rmse_:.6f}  MAPE={mape_:.1f}%  "
                  f"s=0.3:{m03:.1f}%  s=0.4:{m04:.1f}%  s=0.5:{m05:.1f}%  s≥0.6:{mhi:.1f}%")
        return r2v, rmse_, mape_, m03, m04, m05, mhi, yp

    # ── Baselines ─────────────────────────────────────────────────────────────
    sep = "=" * 100
    print(sep)
    print("  BASELINES (v1 best)")
    print(sep)

    print("\n  M7: s/(1+c1·η^c2·km^c3)")
    yp_m7 = baseline_M7(s_arr, eta_arr, km_arr, s_zm)
    res_m7 = evaluate("M7", yp_m7)

    print("\n  D:  s+a·η^b·km^c/s^d")
    yp_d = baseline_D(s_arr, eta_arr, km_arr, s_zm)
    res_d = evaluate("D", yp_d)

    print("\n  G:  s·exp(a·(η/s^k)^b)")
    yp_g = baseline_G_fit(s_arr, eta_arr, km_arr, s_zm)
    res_g = evaluate("G", yp_g)

    # ── New models ────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  NEW MODELS")
    print(sep)

    models = [
        ("M: s·exp(a·η^b·(s_c−s))",           model_M),
        ("N: (s+a·η^b/s^c)·exp(−d·s^e·η^f)",  model_N),
        ("O: s·(1+a·η^b)/(1+a·s^d·η^b)",       model_O),
        ("P: soft-blend D+G",                   model_P),
        ("R: s·exp((p−q·s)·η^r)",               model_R),
        ("S: s·exp(a·η^b)/(1+c·η^d·s^e)",       model_S),
        ("T: log-lin + (ln η)²",                 model_T),
        ("U: log-lin + (ln η)² + (ln s)² + s·η",model_U),
    ]

    all_results = [
        ("M7 baseline",  *res_m7),
        ("D  baseline",  *res_d),
        ("G  baseline",  *res_g),
    ]

    for name, fn in models:
        print(f"\n  {name}")
        yp = fn(s_arr, eta_arr, km_arr, s_zm)
        rv = evaluate(name, yp)
        all_results.append((name, *rv))

    # ── Summary ranking ────────────────────────────────────────────────────────
    all_results.sort(key=lambda x: -x[1])
    print(f"\n{sep}")
    print("  FULL RANKING  (sorted by R²)")
    print(sep)
    print(f"  {'Rank':<3} {'Model':<45} {'R²':>10} {'RMSE':>10} {'MAPE':>8} "
          f"{'s=0.3':>9} {'s=0.4':>9} {'s=0.5':>9} {'s≥0.6':>9}")
    for i, (name, r2v, rmse_, mape_, m03, m04, m05, mhi, *_) in enumerate(all_results, 1):
        print(f"  {i:<3} {name:<45} {r2v:>10.6f} {rmse_:>10.6f} {mape_:>7.1f}%"
              f" {m03:>8.1f}% {m04:>8.1f}% {m05:>8.1f}% {mhi:>8.1f}%")

    # ── Per-s breakdown for top-3 ──────────────────────────────────────────────
    top3 = all_results[:3]
    print(f"\n{sep}")
    print("  PER-s BREAKDOWN  —  top 3 models")
    print(sep)
    s_unique = sorted(set(d["s"] for d in data))
    header = f"  {'s':>5} {'n':>4}"
    for name, *_ in top3:
        header += f"   {name[:15]:>15} MAPE"
    print(header)
    print("  " + "─" * 90)
    for sv in s_unique:
        idx = np.where(np.isclose(s_arr, sv))[0]
        if not len(idx):
            continue
        row = f"  {sv:>5.1f} {len(idx):>4}"
        for _, _, _, _, _, _, _, _, yp in top3:
            m = mape(s_zm[idx], yp[idx])
            row += f"   {m:>15.1f}%"
        print(row)

    # ── Detailed predictions for the best model ────────────────────────────────
    best = all_results[0]
    best_yp = best[8]
    print(f"\n{sep}")
    print(f"  DETAILED PREDICTIONS — {best[0]}")
    print(sep)
    print(f"  {'s':>5} {'K/M':>6} {'η':>10} {'s_zm_true':>12} {'s_zm_pred':>12} "
          f"{'abs_err':>10} {'pct_err':>10}")
    for i, d in enumerate(data):
        err = s_zm[i] - best_yp[i]
        pct = abs(err / s_zm[i]) * 100 if s_zm[i] > 0.01 else 0
        print(f"  {d['s']:>5.1f} {d['km']:>6.0f} {d['eta']:>10.3f} "
              f"{s_zm[i]:>12.4f} {best_yp[i]:>12.4f} {err:>+10.4f} {pct:>9.1f}%")
