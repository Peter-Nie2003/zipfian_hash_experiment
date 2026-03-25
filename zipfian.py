from __future__ import annotations

import os
from pathlib import Path

# Ensure matplotlib/fontconfig caches go to a writable location.
# Some environments don't allow writing to user-level cache dirs by default.
_project_cache_dir = Path(__file__).resolve().parent / ".cache"
_mpl_cache_dir = _project_cache_dir / "matplotlib"
_project_cache_dir.mkdir(parents=True, exist_ok=True)
_mpl_cache_dir.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("XDG_CACHE_HOME", str(_project_cache_dir))
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache_dir))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ==========================================
# 1. Experiment Parameters
# ==========================================
K = 100000           # Cardinality: Total number of unique Keys
M = 1000             # Hash space: Number of hash buckets (e.g., Shards/Nodes)
s_initial = 0.5      # Initial Zipfian skew parameter (s)
N_requests = 10**7   # Total access requests to simulate

print(f"Starting experiment: Hashing {K} keys into {M} buckets...")

# ==========================================
# 2. Generate Initial Zipfian Distribution
# ==========================================
# Create ranks 1 to K
key_ranks = np.arange(1, K + 1)

# Calculate standard Zipfian probabilities: P(r) = 1 / r^s
unnormalized_probs = 1.0 / (key_ranks ** s_initial)
probabilities = unnormalized_probs / unnormalized_probs.sum()

# Allocate total requests to each key based on their probability
key_frequencies = probabilities * N_requests

# ==========================================
# 3. Hash and Map to Buckets (Sharding)
# ==========================================
bucket_frequencies = np.zeros(M)

for i in range(K):
    # Simulate a realistic key string, e.g., "item_1", "item_2"
    key_str = f"item_{i+1}"
    
    # Simple mod hash: use Python's built-in hash, then modulo by M
    bucket_idx = hash(key_str) % M
    
    # Add the key's frequency to the bucket's total load
    bucket_frequencies[bucket_idx] += key_frequencies[i]

# ==========================================
# 4. Sort Buckets by Frequency to get Rank
# ==========================================
bucket_frequencies.sort()
bucket_frequencies = bucket_frequencies[::-1]  # Sort in descending order
bucket_frequencies = bucket_frequencies[bucket_frequencies > 0] # Remove empty buckets

bucket_ranks = np.arange(1, len(bucket_frequencies) + 1)

# Normalize to probability / relative frequency
bucket_relative_frequencies = bucket_frequencies / N_requests

# ==========================================
# 5. Statistical Fitting & Analysis
# ==========================================
# Fit 1: Standard Zipfian in log-log space (Linear Regression)
# log(f) = -s * log(r) + log(c)
log_ranks = np.log(bucket_ranks)
log_freqs = np.log(bucket_relative_frequencies)
poly_coeffs = np.polyfit(log_ranks, log_freqs, 1)

s_zipf = -poly_coeffs[0]
c_zipf = np.exp(poly_coeffs[1])

# Fit 2: Zipf-Mandelbrot fit using Maximum Likelihood / Curve Fit
# f(r) = c / (r + q)^s
def zipf_mandelbrot(r, c, q, s):
    return c / ((r + q) ** s)

# Provide initial guesses for the optimizer [c, q, s]
initial_guess = [bucket_relative_frequencies[0], 10.0, s_zipf]
# Keep bounds realistic: q > 0, s > 0
bounds = ([0, 0, 0], [np.inf, np.inf, 5.0]) 

try:
    popt, _ = curve_fit(zipf_mandelbrot, bucket_ranks, bucket_relative_frequencies, 
                        p0=initial_guess, bounds=bounds, maxfev=10000)
    c_zm, q_zm, s_zm = popt
    print(f"\n--- Fit Results ---")
    print(f"Standard Zipfian fit -> s = {s_zipf:.4f}")
    print(f"Zipf-Mandelbrot fit  -> s = {s_zm:.4f}, q (Plateau) = {q_zm:.4f}")
except Exception as e:
    print("\nZipf-Mandelbrot fit failed:", e)
    c_zm, q_zm, s_zm = None, None, None

# ==========================================
# 6. Plotting the Results
# ==========================================
plt.figure(figsize=(12, 7))

# Plot empirical data
plt.loglog(
    bucket_ranks,
    bucket_relative_frequencies,
    'o',
    color='blue',
    alpha=0.6,
    label='Hashed Empirical Data (frequency / N)',
)

# Plot Standard Zipfian Fit
zipf_fit_curve = c_zipf / (bucket_ranks ** s_zipf)
plt.loglog(bucket_ranks, zipf_fit_curve, '--', color='red', linewidth=2,
           label=f'Standard Zipf Fit (s={s_zipf:.2f})')

# Plot Zipf-Mandelbrot Fit
if c_zm is not None:
    zm_fit_curve = zipf_mandelbrot(bucket_ranks, c_zm, q_zm, s_zm)
    plt.loglog(bucket_ranks, zm_fit_curve, '-', color='green', linewidth=2,
               label=f'Zipf-Mandelbrot Fit (s={s_zm:.2f}, q={q_zm:.2f})')

plt.title(f'Hash Trace Distribution\n(Original Keys K={K}, Buckets M={M}, Initial s={s_initial})')
plt.xlabel('Bucket Rank (r)')
plt.ylabel('Bucket Relative Frequency (f / N)')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()

# --- NEW CODE TO SAVE THE PLOT ---

# 1. Save as a high-resolution PNG (good for presentations/web)
plt.savefig('hash_distribution_plot.png', dpi=300, bbox_inches='tight')

print("Plots saved successfully as 'hash_distribution_plot.png'.")