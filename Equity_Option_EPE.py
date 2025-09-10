import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd
import os

base_path = r"G:\My Drive\1_Career\Working Note\Related_Codes\6_Equity_impact_analysis"
output_dir = os.path.join(base_path, 'Output', 'PFE_EPE')
os.makedirs(output_dir, exist_ok=True)  # Create directories if they don't exist

# Parameters
K = 100.0   # Strike price
T = 1.0     # Time to maturity (1 year)
r = 0.05    # Risk-free rate
sigma = 0.2 # Volatility
n_steps = 12  # Number of time steps (e.g., monthly)
n_paths = 10000  # Number of Monte Carlo paths
confidence_level = 0.95  # PFE confidence level (95th percentile)

# Scenarios for different moneyness (S0 values)
scenarios = {
    'ITM': 110.0,  # In-The-Money (S0 > K)
    'ATM': 100.0,  # At-The-Money (S0 == K)
    'OTM': 90.0    # Out-of-The-Money (S0 < K)
}

# Time grid
dt = T / n_steps
t = np.linspace(0, T, n_steps + 1)

# Simulate stock price paths using Geometric Brownian Motion
def simulate_gbm(S0, r, sigma, T, n_steps, n_paths):
    dt = T / n_steps
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = S0
    for i in range(1, n_steps + 1):
        z = np.random.normal(0, 1, n_paths)
        paths[:, i] = paths[:, i-1] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
    return paths

# Calculate option MTM (European call, Black-Scholes)
def call_mtm(S, K, r, sigma, t):
    # At maturity (t = 0), return intrinsic value
    if t <= 0:
        return np.maximum(S - K, 0)
    # Black-Scholes formula for t > 0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    mtm = S * norm.cdf(d1) - K * np.exp(-r * t) * norm.cdf(d2)
    return np.maximum(mtm, 0)  # Ensure non-negative MTM for exposure

# Calculate EPE and PFE
def calculate_exposures(paths, K, r, sigma, t):
    epe = np.zeros(len(t))
    pfe = np.zeros(len(t))
    for i, time in enumerate(t):
        # Calculate MTM for each path at time t
        mtm = call_mtm(paths[:, i], K, r, sigma, T - time)
        # EPE: Average of positive exposures
        epe[i] = np.mean(np.maximum(mtm, 0))
        # PFE: Quantile at confidence level
        pfe[i] = np.percentile(np.maximum(mtm, 0), confidence_level * 100)
    return epe, pfe

# Loop over scenarios
for label, S0 in scenarios.items():
    print(f"\nProcessing {label} scenario (S0={S0}, K={K})")
    
    # Simulate paths for this S0
    np.random.seed(42)  # For reproducibility across scenarios
    paths = simulate_gbm(S0, r, sigma, T, n_steps, n_paths)
    
    # Calculate EPE and PFE
    epe, pfe = calculate_exposures(paths, K, r, sigma, t)
    csv_path = os.path.join(output_dir, f'option_exposure_{label}.csv')
    data = pd.DataFrame({
        'Time': t,
        'EPE': epe,
        'PFE': pfe
    })
    data.to_csv(csv_path, index=False)

    # Create and save separate figure for this scenario
    plt.figure(figsize=(10, 6))
    plt.plot(t, epe, label='EPE', color='blue', linestyle='-')
    plt.plot(t, pfe, label=f'PFE ({int(confidence_level*100)}th percentile)', color='red', linestyle='--')
    plt.xlabel('Time (years)')
    plt.ylabel('Exposure')
    plt.title(f'EPE and PFE for {label} Call Option (S0={S0}, K={K}, Black-Scholes)')
    plt.legend()
    plt.grid(True)

    plot_path = os.path.join(output_dir, f'epe_pfe_plot_{label}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {plot_path}")
    plt.show()