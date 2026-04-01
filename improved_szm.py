"""Improved s_zm prediction — systematic search for models that handle s_zm > s.

Root cause of current failure (M7 MAPE 76% at s=0.3):
  The form  s/(1 + ...)  can NEVER produce s_zm > s.
  But for small s (0.3, 0.4) with large K/M, s_zm can be 5–9× larger than s.

Strategy:
  Try models whose outputs are unrestricted w.r.t. s:
    A. Pure power law  (log-linear)    : a · s^b · η^c
    B. Power law + K/M                 : a · s^b · η^c · km^d
    C. Multiplicative correction       : s · exp(a · η^b · s^c)  (can go up or down)
    D. Additive / ratio                : s + a · η^b · km^c / s^d
    E. Log-linear with 4 features      : exp(a + b·ln(s) + c·ln(η) + d·ln(km))
    F. Log-linear with interaction term: exp(a + b·ln(s) + c·ln(η) + d·ln(s)·ln(η))
    G. Rational-exponential            : s · exp(a · (η/s)^b)
    H. Sigmoid-free power              : a · (s · η)^b / km^c
    I. Original M7 (baseline)          : s / (1 + c1·η^c2·km^c3)
    J. s^a / (b + η^c)                 : different ratio form
    K. Piecewise: power-law if η>thr, decay otherwise

All models fitted on ALL valid DR>3 points (217 pts).
Evaluated with: R², RMSE, MAPE, per-s breakdown, 5-fold CV.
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
            "s":   float(r["s_initial"]),
            "K":   int(r["K"]),
            "M":   int(r["M"]),
            "km":  float(r["K_over_M"]),
            "eta": float(r["eta"]),
            "cv_theory": float(r["cv_theory"]),
            "s_zm": s_zm,
            "q_zm": float(r["fitted_q_zm"]),
            "DR":  dr,
        })
    return data


# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────

def rmse(y, yp):  return np.sqrt(np.mean((y - yp) ** 2))
def mae(y, yp):   return np.mean(np.abs(y - yp))
def r2(y, yp):
    return 1 - np.sum((y - yp) ** 2) / np.sum((y - y.mean()) ** 2)
def mape(y, yp):
    m = np.abs(y) > 0.01
    return np.mean(np.abs((y[m] - yp[m]) / y[m])) * 100

def kfold_cv(pred_fn, X, y, k=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    cv_rmse = []
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i]).astype(int)
        p = pred_fn(X[train], y[train])
        yp_val = p(X[val])
        cv_rmse.append(rmse(y[val], yp_val))
    return np.mean(cv_rmse), np.std(cv_rmse)


# ──────────────────────────────────────────────────────────────────────────────
# Generic optimizer helper
# ──────────────────────────────────────────────────────────────────────────────

def fit_lbfgs(loss_fn, p0, bounds, n_restarts=3, seed=42):
    """L-BFGS-B with multiple restarts; also try differential evolution."""
    best = None
    rng = np.random.default_rng(seed)
    candidates = [p0]
    for _ in range(n_restarts - 1):
        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
        candidates.append(lo + rng.random(len(p0)) * (hi - lo))

    for p in candidates:
        res = minimize(loss_fn, p, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 10000, "ftol": 1e-14, "gtol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res

    # Also try global DE on the first call
    try:
        de = differential_evolution(loss_fn, bounds, seed=seed,
                                    maxiter=800, tol=1e-10, polish=True, workers=1)
        if de.fun < best.fun:
            best = de
    except Exception:
        pass

    return best.x


def sq_loss(y_true, pred_arr):
    return np.sum((y_true - pred_arr) ** 2)

def log_sq_loss(y_true, pred_arr):
    """Loss in log space — penalises relative error, handles wide range."""
    safe = np.clip(pred_arr, 1e-9, None)
    return np.sum((np.log(y_true) - np.log(safe)) ** 2)


# ──────────────────────────────────────────────────────────────────────────────
# Model definitions
# ──────────────────────────────────────────────────────────────────────────────

# Helper: safe power (clip negatives in base)
def pw(base, exp):
    return np.clip(base, 1e-12, None) ** exp


# ── A: a · s^b · η^c  (pure 3-param power law) ────────────────────────────
def fit_A(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    def loss(p):
        a, b, c = p
        return log_sq_loss(y, a * pw(s, b) * pw(eta, c))
    p = fit_lbfgs(loss, [1.4, 0.4, 1.0],
                  [(1e-4, 20), (-3, 3), (-3, 3)])
    def predict(Xv):
        sv, etav = Xv[:, 0], Xv[:, 1]
        return p[0] * pw(sv, p[1]) * pw(etav, p[2])
    return predict

# ── B: a · s^b · η^c · km^d  (4-param power law) ──────────────────────────
def fit_B(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    def loss(p):
        a, b, c, d = p
        return log_sq_loss(y, a * pw(s, b) * pw(eta, c) * pw(km, d))
    p = fit_lbfgs(loss, [1.4, 0.4, 1.0, 0.0],
                  [(1e-4, 20), (-3, 3), (-3, 3), (-3, 3)])
    def predict(Xv):
        sv, etav, kmv = Xv[:, 0], Xv[:, 1], Xv[:, 2]
        return p[0] * pw(sv, p[1]) * pw(etav, p[2]) * pw(kmv, p[3])
    return predict

# ── C: s · exp(a · η^b · s^c)  (multiplicative correction) ────────────────
def fit_C(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    def loss(p):
        a, b, c = p
        pred = s * np.exp(a * pw(eta, b) * pw(s, c))
        return log_sq_loss(y, pred)
    p = fit_lbfgs(loss, [0.5, 0.5, -1.0],
                  [(-10, 10), (0.01, 5), (-5, 5)])
    def predict(Xv):
        sv, etav = Xv[:, 0], Xv[:, 1]
        return sv * np.exp(p[0] * pw(etav, p[1]) * pw(sv, p[2]))
    return predict

# ── D: s + a · η^b · km^c / s^d  (additive physical correction) ───────────
def fit_D(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    def loss(p):
        a, b, c, d = p
        pred = s + a * pw(eta, b) * pw(km, c) / pw(s, d)
        return sq_loss(y, pred)
    p = fit_lbfgs(loss, [0.1, 1.0, 0.5, 2.0],
                  [(1e-6, 100), (0.01, 5), (-3, 3), (0, 10)])
    def predict(Xv):
        sv, etav, kmv = Xv[:, 0], Xv[:, 1], Xv[:, 2]
        return sv + p[0] * pw(etav, p[1]) * pw(kmv, p[2]) / pw(sv, p[3])
    return predict

# ── E: exp(a + b·ln s + c·ln η + d·ln km)  (log-linear 4 features) ────────
def fit_E(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    log_s   = np.log(np.clip(s, 1e-12, None))
    log_eta = np.log(np.clip(eta, 1e-12, None))
    log_km  = np.log(np.clip(km, 1e-12, None))
    # OLS in log space as good init
    log_y = np.log(y)
    A_mat = np.column_stack([np.ones(len(y)), log_s, log_eta, log_km])
    try:
        coef, *_ = np.linalg.lstsq(A_mat, log_y, rcond=None)
    except Exception:
        coef = [0.3, 0.4, 1.0, 0.0]
    def loss(p):
        pred = np.exp(p[0] + p[1]*log_s + p[2]*log_eta + p[3]*log_km)
        return log_sq_loss(y, pred)
    p = fit_lbfgs(loss, coef, [(-5, 5), (-5, 5), (-5, 5), (-5, 5)])
    def predict(Xv):
        sv, etav, kmv = Xv[:, 0], Xv[:, 1], Xv[:, 2]
        ls = np.log(np.clip(sv, 1e-12, None))
        le = np.log(np.clip(etav, 1e-12, None))
        lk = np.log(np.clip(kmv, 1e-12, None))
        return np.exp(p[0] + p[1]*ls + p[2]*le + p[3]*lk)
    return predict

# ── F: log-linear with interaction ln(s)·ln(η) ────────────────────────────
def fit_F(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    log_s   = np.log(np.clip(s, 1e-12, None))
    log_eta = np.log(np.clip(eta, 1e-12, None))
    log_y = np.log(y)
    A_mat = np.column_stack([np.ones(len(y)), log_s, log_eta, log_s * log_eta])
    try:
        coef, *_ = np.linalg.lstsq(A_mat, log_y, rcond=None)
    except Exception:
        coef = [0.3, 0.4, 1.0, 0.0]
    def loss(p):
        pred = np.exp(p[0] + p[1]*log_s + p[2]*log_eta + p[3]*log_s*log_eta)
        return log_sq_loss(y, pred)
    p = fit_lbfgs(loss, coef, [(-5, 5), (-5, 5), (-5, 5), (-5, 5)])
    def predict(Xv):
        sv, etav = Xv[:, 0], Xv[:, 1]
        ls = np.log(np.clip(sv, 1e-12, None))
        le = np.log(np.clip(etav, 1e-12, None))
        return np.exp(p[0] + p[1]*ls + p[2]*le + p[3]*ls*le)
    return predict

# ── G: s · exp(a · (η/s^k)^b)  (load-relative correction) ────────────────
def fit_G(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    def loss(p):
        a, b, k = p
        ratio = pw(eta / pw(s, k), b)
        pred = s * np.exp(a * ratio)
        return log_sq_loss(y, pred)
    p = fit_lbfgs(loss, [0.3, 0.5, 1.0],
                  [(-10, 10), (0.01, 5), (-3, 5)])
    def predict(Xv):
        sv, etav = Xv[:, 0], Xv[:, 1]
        ratio = pw(etav / pw(sv, p[2]), p[1])
        return sv * np.exp(p[0] * ratio)
    return predict

# ── H: a · (s · η)^b / km^c  ──────────────────────────────────────────────
def fit_H(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    def loss(p):
        a, b, c = p
        pred = a * pw(s * eta, b) / pw(km, c)
        return log_sq_loss(y, pred)
    p = fit_lbfgs(loss, [1.0, 1.0, 0.0],
                  [(1e-4, 100), (-3, 5), (-3, 3)])
    def predict(Xv):
        sv, etav, kmv = Xv[:, 0], Xv[:, 1], Xv[:, 2]
        return p[0] * pw(sv * etav, p[1]) / pw(kmv, p[2])
    return predict

# ── I: M7 baseline  s/(1+c1·η^c2·km^c3) ──────────────────────────────────
def fit_I(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    def loss(p):
        c1, c2, c3 = p
        pred = s / (1 + c1 * pw(eta, c2) * pw(km, c3))
        return sq_loss(y, pred)
    p = fit_lbfgs(loss, [0.02, 0.6, 0.5],
                  [(1e-6, 100), (0.01, 5), (-2, 2)])
    def predict(Xv):
        sv, etav, kmv = Xv[:, 0], Xv[:, 1], Xv[:, 2]
        return sv / (1 + p[0] * pw(etav, p[1]) * pw(kmv, p[2]))
    return predict

# ── J: log-linear 5 features: ln s, ln η, ln km, (ln η)², ln s · ln km ────
def fit_J(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    ls  = np.log(np.clip(s, 1e-12, None))
    le  = np.log(np.clip(eta, 1e-12, None))
    lk  = np.log(np.clip(km, 1e-12, None))
    log_y = np.log(y)
    A_mat = np.column_stack([np.ones(len(y)), ls, le, lk, le**2, ls*lk])
    try:
        coef, *_ = np.linalg.lstsq(A_mat, log_y, rcond=None)
    except Exception:
        coef = np.zeros(6)
    def loss(p):
        pred = np.exp(p[0] + p[1]*ls + p[2]*le + p[3]*lk + p[4]*le**2 + p[5]*ls*lk)
        return log_sq_loss(y, pred)
    p = fit_lbfgs(loss, coef, [(-10,10)]*6)
    def predict(Xv):
        sv, etav, kmv = Xv[:, 0], Xv[:, 1], Xv[:, 2]
        lsv = np.log(np.clip(sv, 1e-12, None))
        lev = np.log(np.clip(etav, 1e-12, None))
        lkv = np.log(np.clip(kmv, 1e-12, None))
        return np.exp(p[0] + p[1]*lsv + p[2]*lev + p[3]*lkv + p[4]*lev**2 + p[5]*lsv*lkv)
    return predict

# ── K: a · s^b · η^c + d · s  (power law + linear in s term) ─────────────
def fit_K(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    def loss(p):
        a, b, c, d = p
        pred = a * pw(s, b) * pw(eta, c) + d * s
        return sq_loss(y, pred)
    p = fit_lbfgs(loss, [0.5, 0.0, 1.0, 0.5],
                  [(1e-6, 100), (-3, 3), (-3, 3), (-5, 5)],
                  n_restarts=5)
    def predict(Xv):
        sv, etav = Xv[:, 0], Xv[:, 1]
        return p[0] * pw(sv, p[1]) * pw(etav, p[2]) + p[3] * sv
    return predict

# ── L: Full log-linear with interaction ln(s)·ln(η) AND ln(η)·ln(km) ──────
def fit_L(X, y):
    s, eta, km = X[:, 0], X[:, 1], X[:, 2]
    ls  = np.log(np.clip(s, 1e-12, None))
    le  = np.log(np.clip(eta, 1e-12, None))
    lk  = np.log(np.clip(km, 1e-12, None))
    log_y = np.log(y)
    feats = np.column_stack([np.ones(len(y)), ls, le, lk, ls*le, le*lk])
    try:
        coef, *_ = np.linalg.lstsq(feats, log_y, rcond=None)
    except Exception:
        coef = np.zeros(6)
    def loss(p):
        pred = np.exp(p[0] + p[1]*ls + p[2]*le + p[3]*lk + p[4]*ls*le + p[5]*le*lk)
        return log_sq_loss(y, pred)
    p = fit_lbfgs(loss, coef, [(-10,10)]*6)
    def predict(Xv):
        sv, etav, kmv = Xv[:, 0], Xv[:, 1], Xv[:, 2]
        lsv = np.log(np.clip(sv, 1e-12, None))
        lev = np.log(np.clip(etav, 1e-12, None))
        lkv = np.log(np.clip(kmv, 1e-12, None))
        return np.exp(p[0] + p[1]*lsv + p[2]*lev + p[3]*lkv
                      + p[4]*lsv*lev + p[5]*lev*lkv)
    return predict


MODELS = [
    ("A: a·s^b·η^c",             fit_A),
    ("B: a·s^b·η^c·km^d",        fit_B),
    ("C: s·exp(a·η^b·s^c)",       fit_C),
    ("D: s+a·η^b·km^c/s^d",       fit_D),
    ("E: log-lin(s,η,km)",         fit_E),
    ("F: log-lin(s,η,s·η)",        fit_F),
    ("G: s·exp(a·(η/s^k)^b)",      fit_G),
    ("H: a·(s·η)^b/km^c",          fit_H),
    ("I: M7 baseline",             fit_I),
    ("J: log-lin 5-feat",          fit_J),
    ("K: a·s^b·η^c + d·s",         fit_K),
    ("L: log-lin(s,η,km,s·η,η·km)",fit_L),
]


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    data = load_data()
    print(f"Loaded {len(data)} valid DR>3 points")

    s_arr   = np.array([d["s"]   for d in data])
    eta_arr = np.array([d["eta"] for d in data])
    km_arr  = np.array([d["km"]  for d in data])
    s_zm    = np.array([d["s_zm"] for d in data])

    X = np.column_stack([s_arr, eta_arr, km_arr])

    # ── 1. Fit all models and collect in-sample metrics ───────────────────
    print("\n" + "=" * 108)
    print("  IN-SAMPLE FIT  (all 217 DR>3 points)")
    print("=" * 108)
    print(f"  {'Model':<38} {'R²':>10} {'RMSE':>10} {'MAPE':>8} "
          f"{'s=0.3 MAPE':>12} {'s=0.4 MAPE':>12} {'s=0.5 MAPE':>12}")

    idx_03 = np.where(s_arr == 0.3)[0]
    idx_04 = np.where(s_arr == 0.4)[0]
    idx_05 = np.where(s_arr == 0.5)[0]

    results = []
    predictors = {}
    for name, fit_fn in MODELS:
        pred_fn = fit_fn(X, s_zm)
        yp = pred_fn(X)
        yp = np.clip(yp, 1e-6, 20.0)
        r2v   = r2(s_zm, yp)
        rmse_ = rmse(s_zm, yp)
        mape_ = mape(s_zm, yp)
        m03   = mape(s_zm[idx_03], yp[idx_03]) if len(idx_03) else float("nan")
        m04   = mape(s_zm[idx_04], yp[idx_04]) if len(idx_04) else float("nan")
        m05   = mape(s_zm[idx_05], yp[idx_05]) if len(idx_05) else float("nan")
        print(f"  {name:<38} {r2v:>10.6f} {rmse_:>10.6f} {mape_:>7.1f}% "
              f"{m03:>11.1f}% {m04:>11.1f}% {m05:>11.1f}%")
        results.append((name, r2v, rmse_, mape_, yp, m03, m04, m05))
        predictors[name] = pred_fn

    # ── 2. Per-s breakdown for top-3 models ──────────────────────────────
    results.sort(key=lambda x: -x[1])  # sort by R²
    top3 = results[:3]

    print("\n" + "=" * 108)
    print("  PER-s BREAKDOWN  —  top 3 models by R²")
    print("=" * 108)
    s_unique = sorted(set(d["s"] for d in data))
    header = f"  {'s':>5} {'n':>4}"
    for name, *_ in top3:
        short = name[:12]
        header += f"  {short:>12} MAPE"
    print(header)
    print("  " + "─" * 104)
    for sv in s_unique:
        idx = np.where(np.isclose(s_arr, sv))[0]
        if not len(idx):
            continue
        row = f"  {sv:>5.1f} {len(idx):>4}"
        for name, _, _, _, yp_all, *_ in top3:
            m = mape(s_zm[idx], yp_all[idx])
            row += f"  {m:>12.1f}%"
        print(row)

    # ── 3. 5-fold cross-validation for top-3 ─────────────────────────────
    print("\n" + "=" * 108)
    print("  5-FOLD CROSS-VALIDATION  (out-of-sample RMSE)")
    print("=" * 108)
    for name, _, _, _, _, *_ in top3:
        fit_fn = dict(MODELS)[name]
        cv_mean, cv_std = kfold_cv(fit_fn, X, s_zm)
        print(f"  {name:<38}  CV-RMSE = {cv_mean:.6f} ± {cv_std:.6f}")

    # ── 4. Detailed predictions for the BEST model ────────────────────────
    best_name = top3[0][0]
    best_yp   = top3[0][4]
    print("\n" + "=" * 108)
    print(f"  BEST MODEL: {best_name}")
    print("=" * 108)
    print(f"  {'s':>5} {'K':>8} {'M':>6} {'K/M':>6} {'η':>10} "
          f"{'s_zm_true':>12} {'s_zm_pred':>12} {'abs_err':>10} {'pct_err':>10}")
    for i, d in enumerate(data):
        err  = s_zm[i] - best_yp[i]
        pct  = abs(err / s_zm[i]) * 100 if s_zm[i] > 0.01 else 0
        print(f"  {d['s']:>5.1f} {d['K']:>8,} {d['M']:>6,} {d['km']:>6.0f} {d['eta']:>10.3f} "
              f"{s_zm[i]:>12.4f} {best_yp[i]:>12.4f} {err:>+10.4f} {pct:>9.1f}%")

    # ── 5. Summary ranking ────────────────────────────────────────────────
    print("\n" + "=" * 108)
    print("  FULL RANKING  (sorted by R²)")
    print("=" * 108)
    print(f"  {'Rank':<5} {'Model':<38} {'R²':>10} {'RMSE':>10} {'MAPE':>8} "
          f"{'s=0.3':>10} {'s=0.4':>10}")
    for rank, (name, r2v, rmse_, mape_, _, m03, m04, *_) in enumerate(results, 1):
        print(f"  {rank:<5} {name:<38} {r2v:>10.6f} {rmse_:>10.6f} {mape_:>7.1f}%"
              f" {m03:>9.1f}% {m04:>9.1f}%")
