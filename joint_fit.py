"""Joint fitting of (s_zm, q_zm) vs. independent fitting — comparison on grid_data.csv.

Strategy:
  - Data subset: genuine ZM points (q_zm > 0.5, DR > 3) where both targets are valid.
  - s_zm model  : s / (1 + c1·η)^c2              (Model-1 form, 2 params)
  - q_zm model  : a · η^b / s^c                   (Model-Q4 form, 3 params)

  Independent baseline : minimise L_s and L_q separately (5 params total).
  Joint fit            : minimise w_s·L_s_norm + w_q·L_q_norm in one call.

  Loss normalisation: divide each squared-residual by the variance of the
  corresponding target so that neither dominates the gradient.
"""
from __future__ import annotations

import os, csv, warnings
from pathlib import Path

_project_cache_dir = Path(__file__).resolve().parent / ".cache"
_mpl_cache_dir = _project_cache_dir / "matplotlib"
os.environ.setdefault("XDG_CACHE_HOME", str(_project_cache_dir))
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache_dir))

import numpy as np
from scipy.optimize import minimize

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_zm_points(path: str = "grid_data.csv"):
    """Return genuine ZM data points (q_zm > 0.5, DR > 3, s_zm < 9.99)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))

    data = []
    for r in rows:
        if r["fitted_s_zm"] == "" or r["fitted_q_zm"] == "":
            continue
        s_zm = float(r["fitted_s_zm"])
        q_zm = float(r["fitted_q_zm"])
        if s_zm >= 9.99:
            continue
        dr = float(r["DR"]) if r["DR"] else 0
        if dr <= 3 or q_zm <= 0.5:
            continue
        data.append({
            "s":    float(r["s_initial"]),
            "K":    int(r["K"]),
            "M":    int(r["M"]),
            "km":   float(r["K_over_M"]),
            "eta":  float(r["eta"]),
            "s_zm": s_zm,
            "q_zm": q_zm,
            "DR":   dr,
        })
    return data


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def pred_s(params_s, s, eta):
    """s_zm = s / (1 + c1·η)^c2"""
    c1, c2 = params_s
    return s / (1.0 + c1 * eta) ** c2


def pred_q(params_q, eta, s):
    """q_zm = a · η^b / s^c"""
    a, b, c = params_q
    return a * eta ** b / s ** c


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def rmse(y, yp): return np.sqrt(np.mean((y - yp) ** 2))
def mae(y, yp):  return np.mean(np.abs(y - yp))
def r2(y, yp):
    ss_res = np.sum((y - yp) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot
def mape(y, yp):
    mask = np.abs(y) > 0.01
    return np.mean(np.abs((y[mask] - yp[mask]) / y[mask])) * 100


def report(tag, s_true, s_pred, q_true, q_pred):
    print(f"\n  {'─'*100}")
    print(f"  {tag}")
    print(f"  {'─'*100}")
    print(f"  {'Target':<12} {'R²':>10} {'RMSE':>12} {'MAE':>12} {'MAPE':>10} {'MaxErr':>12}")
    for name, y, yp in [("s_zm", s_true, s_pred), ("q_zm", q_true, q_pred)]:
        print(f"  {name:<12} {r2(y,yp):>10.6f} {rmse(y,yp):>12.6f} {mae(y,yp):>12.6f} "
              f"{mape(y,yp):>9.1f}% {np.max(np.abs(y-yp)):>12.4f}")


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------

BOUNDS_S = [(1e-6, 100.0), (0.01, 5.0)]          # c1, c2
BOUNDS_Q = [(1e-6, 1e6),  (-5.0, 5.0), (-10.0, 10.0)]  # a, b, c
BOUNDS_JOINT = BOUNDS_S + BOUNDS_Q                 # 5 params


# ---------------------------------------------------------------------------
# Independent fit (baseline)
# ---------------------------------------------------------------------------

def fit_independent(s_arr, eta_arr, s_zm, q_zm):
    # --- s_zm ---
    def loss_s(p):
        return np.sum((s_zm - pred_s(p, s_arr, eta_arr)) ** 2)
    res_s = minimize(loss_s, [0.1, 0.5], method="L-BFGS-B", bounds=BOUNDS_S)

    # --- q_zm ---
    def loss_q(p):
        return np.sum((q_zm - pred_q(p, eta_arr, s_arr)) ** 2)
    res_q = minimize(loss_q, [1.0, 0.5, 2.0], method="L-BFGS-B", bounds=BOUNDS_Q)

    return res_s.x, res_q.x


# ---------------------------------------------------------------------------
# Joint fit
# ---------------------------------------------------------------------------

def fit_joint(s_arr, eta_arr, s_zm, q_zm, w_s: float = 1.0, w_q: float = 1.0):
    """
    Optimise 5 parameters simultaneously.
    Loss is normalised by target variance so both terms have comparable scale.
    """
    var_s = np.var(s_zm) + 1e-12
    var_q = np.var(q_zm) + 1e-12

    def loss(p):
        ps, pq = p[:2], p[2:]
        l_s = np.sum(((s_zm - pred_s(ps, s_arr, eta_arr)) / np.sqrt(var_s)) ** 2)
        l_q = np.sum(((q_zm - pred_q(pq, eta_arr, s_arr)) / np.sqrt(var_q)) ** 2)
        return w_s * l_s + w_q * l_q

    # Try multiple random restarts to avoid local minima
    best_result = None
    rng = np.random.default_rng(42)
    p0_candidates = [
        [0.1, 0.5, 1.0, 0.5, 2.0],     # near independent optimum
        [0.5, 1.0, 10.0, 1.0, 3.0],
        [1.0, 0.3, 100.0, 0.8, 4.0],
    ]
    for p0 in p0_candidates:
        res = minimize(loss, p0, method="L-BFGS-B", bounds=BOUNDS_JOINT,
                       options={"maxiter": 5000, "ftol": 1e-14, "gtol": 1e-10})
        if best_result is None or res.fun < best_result.fun:
            best_result = res

    return best_result.x[:2], best_result.x[2:]


# ---------------------------------------------------------------------------
# Cross-validation helpers
# ---------------------------------------------------------------------------

def kfold_indices(n, k=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train.astype(int), val.astype(int)


def cross_validate(s_arr, eta_arr, s_zm, q_zm, fit_fn, label, k=5):
    s_errs, q_errs = [], []
    for train_idx, val_idx in kfold_indices(len(s_arr), k):
        ps, pq = fit_fn(s_arr[train_idx], eta_arr[train_idx],
                        s_zm[train_idx], q_zm[train_idx])
        s_errs.append(rmse(s_zm[val_idx], pred_s(ps, s_arr[val_idx], eta_arr[val_idx])))
        q_errs.append(rmse(q_zm[val_idx], pred_q(pq, eta_arr[val_idx], s_arr[val_idx])))
    print(f"  {label:<30} CV-RMSE s_zm = {np.mean(s_errs):.6f} ± {np.std(s_errs):.6f}"
          f"  |  CV-RMSE q_zm = {np.mean(q_errs):.6f} ± {np.std(q_errs):.6f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    data = load_zm_points()
    print(f"Loaded {len(data)} genuine ZM points (q_zm > 0.5, DR > 3, s_zm < 9.99)")

    s_arr  = np.array([d["s"]   for d in data])
    eta_arr = np.array([d["eta"] for d in data])
    s_zm   = np.array([d["s_zm"] for d in data])
    q_zm   = np.array([d["q_zm"] for d in data])

    print(f"\n  s_zm  : min={s_zm.min():.3f}  max={s_zm.max():.3f}  mean={s_zm.mean():.3f}  std={s_zm.std():.3f}")
    print(f"  q_zm  : min={q_zm.min():.1f}  max={q_zm.max():.1f}  mean={q_zm.mean():.1f}  std={q_zm.std():.1f}")

    # ------------------------------------------------------------------
    # 1. Independent fit (baseline)
    # ------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("  1 / INDEPENDENT FIT  (baseline)")
    print("=" * 104)

    ps_ind, pq_ind = fit_independent(s_arr, eta_arr, s_zm, q_zm)
    s_pred_ind = pred_s(ps_ind, s_arr, eta_arr)
    q_pred_ind = pred_q(pq_ind, eta_arr, s_arr)

    print(f"  s_zm params  c1={ps_ind[0]:.6f}  c2={ps_ind[1]:.6f}")
    print(f"  q_zm params  a={pq_ind[0]:.4f}  b={pq_ind[1]:.4f}  c={pq_ind[2]:.4f}")
    report("Independent fit", s_zm, s_pred_ind, q_zm, q_pred_ind)

    # ------------------------------------------------------------------
    # 2. Joint fit (equal weights)
    # ------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("  2 / JOINT FIT  (w_s = w_q = 1.0)")
    print("=" * 104)

    ps_j1, pq_j1 = fit_joint(s_arr, eta_arr, s_zm, q_zm, w_s=1.0, w_q=1.0)
    s_pred_j1 = pred_s(ps_j1, s_arr, eta_arr)
    q_pred_j1 = pred_q(pq_j1, eta_arr, s_arr)

    print(f"  s_zm params  c1={ps_j1[0]:.6f}  c2={ps_j1[1]:.6f}")
    print(f"  q_zm params  a={pq_j1[0]:.4f}  b={pq_j1[1]:.4f}  c={pq_j1[2]:.4f}")
    report("Joint fit (equal weights)", s_zm, s_pred_j1, q_zm, q_pred_j1)

    # ------------------------------------------------------------------
    # 3. Joint fit (upweight s_zm, which has tighter absolute scale)
    # ------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("  3 / JOINT FIT  (w_s = 2.0, w_q = 1.0)  — upweight s_zm")
    print("=" * 104)

    ps_j2, pq_j2 = fit_joint(s_arr, eta_arr, s_zm, q_zm, w_s=2.0, w_q=1.0)
    s_pred_j2 = pred_s(ps_j2, s_arr, eta_arr)
    q_pred_j2 = pred_q(pq_j2, eta_arr, s_arr)

    print(f"  s_zm params  c1={ps_j2[0]:.6f}  c2={ps_j2[1]:.6f}")
    print(f"  q_zm params  a={pq_j2[0]:.4f}  b={pq_j2[1]:.4f}  c={pq_j2[2]:.4f}")
    report("Joint fit (w_s=2, w_q=1)", s_zm, s_pred_j2, q_zm, q_pred_j2)

    # ------------------------------------------------------------------
    # 4. Summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("  SUMMARY — R² and RMSE for all three approaches")
    print("=" * 104)
    print(f"  {'Method':<35} {'s_zm R²':>10} {'s_zm RMSE':>12} {'q_zm R²':>10} {'q_zm RMSE':>12}")
    for label, sp, qp in [
        ("Independent", s_pred_ind, q_pred_ind),
        ("Joint (w=1,1)",  s_pred_j1, q_pred_j1),
        ("Joint (w=2,1)",  s_pred_j2, q_pred_j2),
    ]:
        print(f"  {label:<35} {r2(s_zm,sp):>10.6f} {rmse(s_zm,sp):>12.6f} "
              f"{r2(q_zm,qp):>10.6f} {rmse(q_zm,qp):>12.6f}")

    # ------------------------------------------------------------------
    # 5. 5-fold cross-validation
    # ------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("  5-FOLD CROSS-VALIDATION  (out-of-sample RMSE)")
    print("=" * 104)

    cross_validate(s_arr, eta_arr, s_zm, q_zm, fit_independent,  "Independent")
    cross_validate(s_arr, eta_arr, s_zm, q_zm,
                   lambda sa, ea, sz, qz: fit_joint(sa, ea, sz, qz, 1.0, 1.0),
                   "Joint (w=1,1)")
    cross_validate(s_arr, eta_arr, s_zm, q_zm,
                   lambda sa, ea, sz, qz: fit_joint(sa, ea, sz, qz, 2.0, 1.0),
                   "Joint (w=2,1)")

    # ------------------------------------------------------------------
    # 6. Per-s breakdown (best joint vs independent)
    # ------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("  PER-s BREAKDOWN  (Independent vs best Joint, for s_zm)")
    print("=" * 104)
    print(f"  {'s':>5} {'n':>4} {'Ind RMSE':>12} {'Jnt RMSE':>12} {'Δ RMSE':>12}  {'Ind MAPE':>10} {'Jnt MAPE':>10}")
    for sv in sorted(set(d["s"] for d in data)):
        idx = [i for i, d in enumerate(data) if d["s"] == sv]
        if not idx:
            continue
        idx = np.array(idx)
        yt = s_zm[idx]
        ind_rmse = rmse(yt, s_pred_ind[idx])
        jnt_rmse = rmse(yt, s_pred_j1[idx])
        delta = jnt_rmse - ind_rmse
        sign = "+" if delta > 0 else ""
        ind_mape = mape(yt, s_pred_ind[idx])
        jnt_mape = mape(yt, s_pred_j1[idx])
        print(f"  {sv:>5.1f} {len(idx):>4} {ind_rmse:>12.6f} {jnt_rmse:>12.6f} "
              f"{sign}{delta:>11.6f}  {ind_mape:>9.1f}% {jnt_mape:>9.1f}%")

    # ------------------------------------------------------------------
    # 7. Sample predictions — show actual rows
    # ------------------------------------------------------------------
    print("\n" + "=" * 104)
    print("  SAMPLE PREDICTIONS  (first 20 rows, sorted by eta)")
    print("=" * 104)
    order = np.argsort(eta_arr)[:20]
    print(f"  {'s':>5} {'K/M':>6} {'η':>10} "
          f"{'s_zm':>8} {'s_ind':>8} {'s_jnt':>8} "
          f"{'q_zm':>10} {'q_ind':>10} {'q_jnt':>10}")
    for i in order:
        d = data[i]
        print(f"  {d['s']:>5.1f} {d['km']:>6.0f} {d['eta']:>10.3f} "
              f"{s_zm[i]:>8.4f} {s_pred_ind[i]:>8.4f} {s_pred_j1[i]:>8.4f} "
              f"{q_zm[i]:>10.2f} {q_pred_ind[i]:>10.2f} {q_pred_j1[i]:>10.2f}")
