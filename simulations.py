import numpy as np
import pandas as pd
from pricing_engine import black_scholes

def run_monte_carlo_simulation(spot, risk_free_rate, expected_vol, days_to_expiry, mc_paths, mc_strike, mc_type):
    """
    Runs GBM simulation for the underlying asset and calculates 
    option value paths using Black-Scholes at each step.
    """
    T = days_to_expiry / 365.0
    dt_step = T / days_to_expiry if days_to_expiry > 0 else 0
    
    # 1. Simulate Spot Price Paths (GBM)
    prices = np.zeros((days_to_expiry + 1, mc_paths))
    prices[0] = spot
    
    for t in range(1, days_to_expiry + 1):
        z = np.random.standard_normal(mc_paths)
        prices[t] = prices[t-1] * np.exp((risk_free_rate - 0.5 * expected_vol**2) * dt_step + 
                                         expected_vol * np.sqrt(dt_step) * z)
    
    # 2. Simulate Option Price Paths (Black-Scholes at each step)
    option_values = np.zeros((days_to_expiry + 1, mc_paths))
    for t in range(days_to_expiry + 1):
        remaining_T = T - (t * dt_step)
        for p in range(mc_paths):
            option_values[t, p] = black_scholes(
                prices[t, p], 
                mc_strike, 
                max(remaining_T, 1e-6), 
                risk_free_rate, 
                expected_vol, 
                mc_type.lower()
            )['price']
            
    return prices, option_values
