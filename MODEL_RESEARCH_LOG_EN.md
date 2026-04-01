# Zipf-Mandelbrot Parameter Prediction Model Research Log

> **Objective**: Given input parameters `(s, K, M)`, predict the Zipf-Mandelbrot fitting parameters `s_zm` and `q_zm`.
>
> **Core Variables**:
> - `s` — Input Zipfian skewness
> - `K` — Number of unique keys (cardinality)
> - `M` — Number of hash buckets
> - `η = H_{K,s}² / (M · H_{K,2s})` — Key dimensionless ratio (concentration parameter)
> - `K/M` — Average keys per bucket
> - `s_zm` — Zipf-Mandelbrot fitted slope for bucket distribution
> - `q_zm` — Zipf-Mandelbrot fitted offset

---

## Phase 0: Exploratory Experiments (`experiments.py`)

**Purpose**: Understand the effect of parameters `s`, `K`, `M`, `N` on the bucket distribution.

### Experimental Setup
- Default parameters: `K=100,000`, `M=1000`, `s=0.5`, `N=10,000,000`
- Only one parameter is varied at a time; others remain at default

### Key Findings

| Experiment | Variable Range | Key Observation |
|------------|----------------|-----------------|
| Vary s | 0.0 ~ 2.0 | s↑ → Gini↑, bucket distribution becomes more uneven; fitted s_zm is always lower than input s (hash flattening effect) |
| Vary K | 1,000 ~ 1,000,000 | K↑ → more keys mixed into each bucket, CV↓, inter-bucket unevenness decreases |
| Vary M | 50 ~ 10,000 | M↑ → less aggregation, more underlying skew exposed |
| Vary N | 10⁵ ~ 5×10⁷ | N only affects statistical noise; distribution shape is determined by K/M/s |

**Key Insight**: The hash process does not eliminate skew, only changes its degree; `s_zm` is a function of `(s, K, M)`.

---

## Phase 1: First-Generation Model Search (`validate_functions.py`)

**Data**: `grid_data.csv`, filtered for `DR > 3` (points with valid ZM structure)

### s_zm Candidate Models

| Model | Formula | Parameters | R² | Issues |
|-------|---------|------------|----|--------|
| M1 | `s / (1 + c1·η)^c2` | c1, c2 | ~0.45 | Output always ≤ s; cannot handle s_zm > s |
| M2 | `s / (1 + (η/η₀)^α)` | η₀, α | ~0.45 | Same issue |
| M3 | `s · CV_theory^β` | β | ~0.40 | Single parameter; insufficient information |
| M4 | `s · (1 + a·ln(1+η))^(−b)` | a, b | ~0.45 | Still constrained to ≤ s |
| M5 | `s · exp(−a·η^b)` | a, b | ~0.47 | Can only predict decay |
| M6 | `a · s^b · CV^c` | a, b, c | ~0.50 | Relatively better but unstable |
| M7 | `s / (1 + c1·η^c2·(K/M)^c3)` | c1, c2, c3 | ~0.55 | s=0.3 MAPE≈76% |
| M8 | `s · c1/(c1 + η^c2)` | c1, c2 | ~0.48 | Same constraint as M1 |

### q_zm Candidate Models (genuine ZM points only: q>0.5, DR>3)

| Model | Formula | Parameters | R² |
|-------|---------|------------|----|
| Q1 | `a · η^b` | a, b | ~0.70 |
| Q2 | `a · (K/M)^b · s^c` | a, b, c | ~0.75 |
| Q3 | `a · (K/M)^b / s^c` | a, b, c | ~0.78 |
| **Q4** | **`a · η^b / s^c`** | a, b, c | **~0.82** |

**Phase 1 Conclusion**: All s_zm models have a structural flaw — the form constrains output to ≤ s, and cannot handle cases where s_zm can be much larger than s when s=0.3 or s=0.4.

---

## Phase 2: Discovering the "Direction Reversal" Problem (`improved_szm.py`)

**Key Finding**: The data exhibits two opposite behavioral regimes:
- **s ≤ 0.44 (heavy-tailed)**: s_zm **increases with K/M** (up to 8–10× the value of s)
- **s ≥ 0.5 (light-tailed)**: s_zm **decreases with K/M** (approaches 0)
- **Critical point** s* ≈ 0.44

**Physical Interpretation**:
- Small s (heavy-tailed): A few keys dominate traffic; mixing more keys into a bucket **amplifies** unevenness → s_zm ↑
- Large s (light-tailed): Traffic is relatively uniform; mixing more keys smooths the distribution via CLT → s_zm ↓

### Extended Models (Models A–L)

| Model | Formula | R² | s=0.3 MAPE | s=0.4 MAPE | Notes |
|-------|---------|----|-----------|-----------|----|
| A | `a·s^b·η^c` | 0.76 | ~50% | ~35% | Pure power-law; cannot capture reversal |
| B | `a·s^b·η^c·(K/M)^d` | 0.79 | ~48% | ~33% | Adding K/M offers some improvement |
| C | `s·exp(a·η^b·s^c)` | 0.78 | ~45% | ~32% | Exponential can reverse but unstable |
| **D** | **`s + a·η^b·(K/M)^c/s^d`** | **0.80** | **~42%** | **~28%** | **Additive structure is effective** |
| E | `exp(a + b·ln s + c·ln η + d·ln K/M)` | 0.77 | ~47% | ~31% | Log-linear |
| F | `exp(a + b·ln s + c·ln η + d·ln s·ln η)` | 0.79 | ~44% | ~30% | Cross-term helps |
| **G** | **`s·exp(a·(η/s^k)^b)`** | **0.82** | **~40%** | **~26%** | **Best single-mechanism model** |
| H | `a·(s·η)^b/(K/M)^c` | 0.73 | ~55% | ~38% | Worse |
| I (M7) | `s/(1+c1·η^c2·(K/M)^c3)` | 0.55 | 76% | ~40% | Baseline; worst |
| J | Log-linear 5 features | 0.80 | ~43% | ~29% | Tendency to overfit |
| K | `a·s^b·η^c + d·s` | 0.78 | ~46% | ~32% | Linear term offers limited improvement |
| L | Log-linear with ln(s)·ln(η) and ln(η)·ln(K/M) | 0.81 | ~41% | ~27% | Close to G |

**Best R² ≈ 0.818** (Model G), but s=0.3 error remains as high as 40%.

**Phase 2 Conclusion**: A model that can **simultaneously** capture both the "small-s amplification" and "large-η decay" mechanisms is needed.

---

## Phase 3: Dual-Mechanism Model (`improved_szm_v2.py`)

**Core Idea**: Use an additive term to capture amplification at small s, and an exponential decay term to capture compression at large η.

### New Models (Models M–U)

| Model | Formula | R² | MAPE | s=0.3 MAPE | s=0.4 MAPE | Notes |
|-------|---------|----|----|-----------|-----------|------|
| M | `s·exp(a·η^b·(s_c − s))` | 0.935 | ~8% | ~32% | ~18% | Reversal point s_c ≈ 0.44 |
| **N** | **`(s + a·η^b/s^c)·exp(−d·s^e·η^f)`** | **0.972** | **~5%** | **~39%** | **~18%** | **Best overall** |
| O | `s·(1+a·η^b)/(1+a·s^d·η^b)` | 0.951 | ~7% | ~35% | ~21% | Shared active term |
| P | Soft-blend(D + G) | 0.945 | ~8% | ~33% | ~22% | Ensemble approach |
| R | `s·exp((p−q·s)·η^r)` | 0.928 | ~9% | ~38% | ~25% | 4-param linear exponent |
| S | `s·exp(a·η^b)/(1+c·η^d·s^e)` | 0.960 | ~6% | ~37% | ~20% | Exponential numerator + polynomial denominator |
| T | `exp(a + b·ln s + c·ln η + d·(ln η)²)` | 0.940 | ~8% | ~36% | ~22% | Log-linear + quadratic term |
| U | 6-feature log-linear | 0.955 | ~7% | ~35% | ~21% | Polynomial log-space |

### Phase 3 Best Result: Model N

**Formula**: `s_zm = (s + a·η^b/s^c) · exp(−d·s^e·η^f)`

**Parameters (old data, 246 points)**:

| Parameter | Approximate Value | Meaning |
|-----------|-------------------|---------|
| a | ~0.05–0.10 | Boost magnitude |
| b | ~1.0 | η exponent in boost |
| c | ~4.88 | s exponent in boost (large c → huge /s^c for small s) |
| d | ~0.10 | Decay magnitude |
| e | ~1.0 | s exponent in decay |
| f | ~0.5 | η exponent in decay |

**Global Metrics** (old data): R² = **0.972**, s=0.3 MAPE ≈ **39%**

**Role of the two mechanisms**:
- `a·η^b/s^c`: When s=0.3, `s^4.88 ≈ 0.0005`, causing the numerator to explode — capturing the "s_zm grows sharply with K/M at small s" behavior
- `exp(−d·s^e·η^f)`: Causes overall decay of s_zm at large η, capturing the "s_zm decreases at large K/M" behavior

---

## Phase 4: Joint Fitting of s_zm + q_zm (`joint_fit.py`)

**Model**: Simultaneously fitting s_zm and q_zm (5 parameters)

| Method | s_zm R² | s_zm RMSE | q_zm R² | q_zm RMSE |
|--------|---------|-----------|---------|-----------|
| Independent fit (baseline) | 0.556 | 0.290 | 0.820 | 462 |
| Joint fit (w=1, 1) | 0.547 | 0.293 | 0.821 | 461 |
| Joint fit (w=2, 1) | 0.556 | 0.290 | 0.820 | 462 |

**Final q_zm model (Q4)**: `q_zm = a · η^b / s^c`

**q_zm Parameters**: `a ≈ 350–500`, `b ≈ 1.2–1.5`, `c ≈ 3.5–4.5`

**Conclusion**: Joint fitting offers limited improvement for both s_zm and q_zm; the two are relatively independent.

---

## Phase 5: Data Augmentation (`collect_data.py --append`)

### Background
The root cause of the high s=0.3 MAPE (39%): **sparse data**.
Originally, s=0.3 had only 3 valid ZM points (K/M = 1, 2, 3), yet the s_zm values varied dramatically (0.74 → 1.51 → 2.57).

### New Data Points

Added K/M = **0.5, 4, 6, 8** for both `s=0.3` and `s=0.4`:

**s=0.3 New Data (M=1000)**:

| K/M | K | s_zm | q_zm | DR |
|-----|---|------|------|----|
| 0.50 | 500 | 0.6528 | 24.85 | 11.0 |
| 4.00 | 4,000 | 2.3836 | 889.2 | 6.0 |
| 6.00 | 6,000 | 4.5769 | 2496.4 | 4.7 |
| 8.00 | 8,000 | 6.1467 | 4095.0 | 3.8 |

**s=0.4 New Data (M=1000)**:

| K/M | K | s_zm | q_zm | DR |
|-----|---|------|------|----|
| 0.50 | 500 | 0.5668 | 6.77 | 15.8 |
| 4.00 | 4,000 | 0.9372 | 148.6 | 6.8 |
| 6.00 | 6,000 | 1.0203 | 251.1 | 5.1 |
| 8.00 | 8,000 | 0.8951 | 248.3 | 4.2 |

**Dataset changes**: 246 rows → **254 rows**; s=0.3 valid points: 3 → **7**; s=0.4 valid points: 6 → **10**

### Patterns Revealed by New Data

**Complete s=0.3 trajectory**:

| K/M | 0.5 | 1 | 2 | 3 | 4 | 6 | 8 |
|-----|-----|---|---|---|---|---|---|
| s_zm | 0.65 | 0.74 | 1.51 | 2.57 | 2.38 | 4.58 | 6.15 |

→ An inflection point exists between K/M=2 and K/M=3, after which s_zm continues to grow explosively.

**s=0.4 trajectory**: s_zm peaks at approximately 1.0 around K/M≈6 and then stabilizes — much milder behavior compared to s=0.3.

---

## Phase 6: Model N Refit (`fit_model_n.py`)

**Data**: Updated 254 rows, 225 valid points (DR>3, s_zm<9.99)

### New Fitted Parameters

**Formula**: `s_zm = (s + 0.0017·η^1.0513 / s^5.6554) · exp(−0.3057·s^0.0740·η^0.6998)`

| Parameter | New Value | Old Value (approx.) | Change Interpretation |
|-----------|-----------|---------------------|-----------------------|
| **a** | **0.001740** | ~0.05–0.10 | Magnitude greatly reduced (new points constrained over-prediction) |
| **b** | **1.0513** | ~1.0 | η exponent essentially unchanged |
| **c** | **5.6554** | ~4.88 | s exponent increased (boost more extreme at small s) |
| **d** | **0.3057** | ~0.10 | Decay magnitude greatly increased |
| **e** | **0.0740** | ~1.0 | s exponent near 0 (decay barely depends on s) |
| **f** | **0.6998** | ~0.5 | η exponent slightly increased |

### Global Metrics

| Metric | Old Data (246 pts, R²=0.972) | New Data (254 pts) |
|--------|------------------------------|--------------------|
| R² | 0.972 | **0.931** |
| RMSE | — | 0.1723 |
| MAPE | — | **6.13%** |

> ⚠️ R² decline is due to the new s=0.3 high-K/M points (s_zm reaching up to 6.15) making the overall task harder — not a regression in model quality.

### Per-s Error Breakdown (New Data)

| s | Points | MAPE | RMSE | R² | Notes |
|---|--------|------|------|----|-------|
| 0.3 | 7 | **30.3%** | 0.910 | 0.768 | Improved from 39% to 30% |
| 0.4 | 10 | **22.7%** | 0.251 | −0.127 | Still high after adding new points |
| 0.5 | 21 | **21.4%** | 0.078 | 0.638 | Insufficient decay at large K/M; worsened |
| 0.6 | 13 | 7.1% | 0.030 | 0.941 | Good |
| 0.7 | 15 | 6.2% | 0.027 | 0.959 | Good |
| 0.8 | 15 | 6.9% | 0.044 | 0.819 | Good |
| 0.9 | 15 | 5.4% | 0.049 | 0.373 | Good |
| 1.0 | 27 | 2.2% | 0.026 | 0.425 | Very good |
| ≥1.1 | — | < 2% | — | — | Excellent; nearly exact |

### Remaining Issues Analysis

**Source of s=0.3 / s=0.4 errors**: The boost term `a·η^b/s^c` in Model N over-predicts at small η (at K/M=1, predicted 1.27 vs. actual 0.74, error 71%) but under-predicts at very large η (at K/M=8, predicted 4.14 vs. actual 6.15, error 33%). The fundamental cause is a **structural tension** in the current functional form: the boost term is monotonically increasing, but it needs to be simultaneously low at small η and high at large η.

**s=0.5 worsening at large K/M**: A side effect of parameter adjustment. The decay term, adapted to handle the extreme values at s=0.3, decays too slowly at s=0.5 for large K/M (K/M=30, MAPE≈49%).

---

## Summary: Model Comparison

### Evolution of s_zm Prediction Performance

| Version | Best Model | R² | Total MAPE | s=0.3 MAPE | Dataset |
|---------|-----------|----|---------|-----------|----|
| Phase 1 | M7: s/(1+c1·η^c2·km^c3) | ~0.55 | ~25% | ~76% | 220 pts |
| Phase 2 | G: s·exp(a·(η/s^k)^b) | 0.818 | ~15% | ~40% | 217 pts |
| Phase 3 | **N (old data)** | **0.972** | **~5%** | **~39%** | 217 pts |
| Phase 6 | **N (new data)** | **0.931** | **6.1%** | **30%** | 225 pts |

### Current Best Formula

```
s_zm = (s + 0.0017·η^1.0513 / s^5.6554) · exp(−0.3057·s^0.0740·η^0.6998)

where η = H_{K,s}² / (M · H_{K,2s})   (dimensionless ratio of generalized harmonic numbers)
```

---

---

## Phase 7: Piecewise Model (`piecewise_model.py`)

**Core Idea**: Use `s_cutoff = 0.45` as the boundary to model the two distinct mechanisms separately, eliminating the "structural tension".

### Piecewise Design

| Segment | Data Size | Physical Mechanism | Model Used |
|---------|-----------|-------------------|------------|
| LOW: s < 0.45 | 17 pts (s=0.3×7, s=0.4×10) | Amplification (s_zm can far exceed s) | L1–L5 candidates |
| HIGH: s ≥ 0.45 | 208 pts (s=0.5 ~ 2.0) | Compression (s_zm approaches or falls below s) | Model N refit |

### LOW Segment Candidate Model Comparison (s < 0.45)

| Model | Formula | Params | R² | MAPE | s=0.3 MAPE | s=0.4 MAPE |
|-------|---------|--------|----|------|-----------|-----------|
| L1 | `a · η^b · s^c` | 3 | 0.760 | 22.9% | 30.2% | 17.8% |
| **L2** | **`s + a·η^b / s^c`** | **3** | **0.956** | **14.0%** | **13.7%** | **14.1%** |
| **★ L3** | **`a·η^b / s^c + k·s`** | **4** | **0.983** | **10.3%** | **9.6%** | **10.8%** |
| L4 | `s · exp(a·η^b / s^c)` | 3 | — | ∞ | ∞ | ∞ |
| L5 | `a·η^b / s^c + d·η^0.5` | 4 | 0.967 | 16.1% | 13.2% | 18.0% |

> L4 experiences numerical overflow (when parameter c is large, η^b/s^c becomes enormous, exp() → ∞).

**Best LOW model: L3**

**Formula**: `s_zm = a·η^b / s^c + k·s`

**Parameters**:
| Parameter | Value | Meaning |
|-----------|-------|---------|
| a | 0.000165 | Boost magnitude |
| b | 1.237351 | η exponent (>1, accelerating growth) |
| c | 6.712427 | s exponent (very large → enormous /s^c at small s) |
| k | 1.489736 | Linear coefficient on s (provides floor value at s=0.4) |

**Intuition**:
- `a·η^b / s^c`: When s=0.3, 1/0.3^6.7 ≈ 20,000, capturing explosive growth
- `k·s`: When η is small, retains a baseline of 1.49·s (≈0.60 at s=0.4, consistent with observed data)

### HIGH Segment Model N Refit (s ≥ 0.45)

**Formula**: `s_zm = (s + 0.2103·η^0.0100 / s^0.1619) · exp(−0.7039·s^0.6672·η^0.3850)`

> b≈0.01 means the boost numerator `η^b ≈ 1` (approximately constant), so the overall boost ≈ `s + 0.21/s^0.16`, and decay is entirely controlled by `exp(-0.70·s^0.67·η^0.39)`.

| Metric | Value |
|--------|-------|
| R² | 0.9939 |
| RMSE | 0.0397 |
| MAPE | 2.9% |

### Piecewise Model Global Metrics

| Model | R² | RMSE | MAPE |
|-------|-----|------|------|
| Unified Model N (Phase 6) | 0.931 | 0.172 | 6.1% |
| **Piecewise Model (L3 + Model N)** | **0.990** | **0.065** | **3.5%** |

### Per-s Error Comparison

| s | Unified MAPE | Piecewise MAPE | Change |
|---|------------|--------------|------|
| **0.3** | **30.3%** | **9.6%** | **−20.7%** ↓↓ |
| **0.4** | **22.7%** | **10.8%** | **−11.8%** ↓↓ |
| **0.5** | **21.4%** | **9.2%** | **−12.2%** ↓↓ |
| 0.6 | 7.1% | 4.2% | −2.9% ↓ |
| 0.7 | 6.2% | 3.5% | −2.7% ↓ |
| 0.8 | 6.9% | 3.1% | −3.7% ↓ |
| 0.9 | 5.4% | 1.6% | −3.8% ↓ |
| 1.0 | 2.2% | 2.9% | +0.7% ↑ (slight regression) |
| 1.5 | 1.0% | 2.9% | +1.9% ↑ |
| 1.7 | 0.5% | 1.3% | +0.8% ↑ |
| 2.0 | 0.5% | 2.6% | +2.1% ↑ |

**Conclusions**:
- All s < 0.9 cases show large improvements, especially s=0.3 (30% → 10%), s=0.4 (23% → 11%), s=0.5 (21% → 9%)
- s ≥ 1.0 shows slight regression (~1-2%), but absolute errors are negligible (s_zm itself is nearly constant in this range)

---

## Summary: Model Comparison (Updated)

### Evolution of s_zm Prediction Performance

| Version | Best Model | R² | Total MAPE | s=0.3 MAPE | Dataset |
|---------|-----------|----|---------|-----------|----|
| Phase 1 | M7: s/(1+c1·η^c2·km^c3) | ~0.55 | ~25% | ~76% | 220 pts |
| Phase 2 | G: s·exp(a·(η/s^k)^b) | 0.818 | ~15% | ~40% | 217 pts |
| Phase 3 | **N (old data)** | **0.972** | **~5%** | **~39%** | 217 pts |
| Phase 6 | **N (new data)** | **0.931** | **6.1%** | **30%** | 225 pts |
| **Phase 7** | **Piecewise (L3 + N)** | **0.990** | **3.5%** | **9.6%** | **225 pts** |

### Current Best Formula (Piecewise)

```
if s < 0.45:   # LOW — Amplification regime
    s_zm = 0.000165·η^1.2374 / s^6.7124 + 1.4897·s

if s ≥ 0.45:   # HIGH — Compression regime (Model N)
    s_zm = (s + 0.2103·η^0.0100 / s^0.1619) · exp(−0.7039·s^0.6672·η^0.3850)

where η = H_{K,s}² / (M · H_{K,2s})
```

---

## Next Steps

1. ~~**Piecewise model**~~ (Completed: Phase 7)
2. **Further improve s=0.4**: R²=0.72 still has room for improvement; s=0.4 s_zm behavior is non-monotonic (noisy), may require more data
3. **Minor recovery for s=1.0–2.0**: Piecewise approach causes slight regression at s≥1.0; can increase fitting weights for this range in HIGH Model N
4. **Refine q_zm**: Current q_zm model R² ≈ 0.82; room for improvement
5. **Physical mechanism modeling**: Derive analytical forms from CLT + law of large numbers perspective

---

## File Index

| File | Purpose |
|------|---------|
| `zipfian.py` | Core simulation functions |
| `experiments.py` | Phase 0 exploratory experiments |
| `collect_data.py` | Generate grid_data.csv (supports `--append` incremental mode) |
| `grid_data.csv` | 254-row parameter grid data |
| `validate_functions.py` | Phase 1: M1–M8, Q1–Q4 |
| `improved_szm.py` | Phase 2: Models A–L, discovering direction reversal |
| `improved_szm_v2.py` | Phase 3: Models M–U, Model N emerges as winner |
| `joint_fit.py` | Phase 4: Joint fitting of s_zm + q_zm |
| `fit_model_n.py` | Phase 6: Latest Model N fit (new data) |
| `piecewise_model.py` | Phase 7: Piecewise model (L3 + Model N) |
