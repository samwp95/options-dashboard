"""
Risk-Neutral Density (RND) Model
Extracts crash probabilities from option chain implied volatilities
using the Breeden-Litzenberger formula.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.stats import norm
from typing import Optional
from .base import BaseRiskModel, RiskEstimate

# NumPy 2.0 compatibility helper
def _trapezoid(y, x):
    if hasattr(np, 'trapezoid'):
        return np.trapezoid(y, x)
    return np.trapz(y, x)

class RiskNeutralDensityModel(BaseRiskModel):
    """
    Extracts market-implied crash probabilities from option IV smile.
    
    Uses the Breeden-Litzenberger formula:
    f(K) = e^(rT) * d²C/dK² 
    
    where f(K) is the risk-neutral PDF at strike K.
    """
    
    def __init__(self, risk_free_rate: float = 0.045):
        self.r = risk_free_rate
        self.pdf = None
        self.strikes = None
        self.spot = None
        
    @property
    def name(self) -> str:
        return "Risk-Neutral Density (Option-Implied)"
    
    def fit(self, historical_data: pd.DataFrame, 
            option_chain: Optional[pd.DataFrame] = None,
            spot: Optional[float] = None,
            T: float = 30/365,
            **kwargs) -> 'RiskNeutralDensityModel':
        """
        Calibrate RND from option chain data.
        
        Args:
            historical_data: Not used directly, kept for interface compatibility
            option_chain: DataFrame with 'strike' and 'impliedVolatility' columns
            spot: Current spot price
            T: Time to expiry in years
        """
        if option_chain is None or spot is None:
            # Cannot fit without option data, use placeholder
            self.pdf = None
            self.spot = spot
            return self
        
        self.spot = spot
        self.T = T
        
        # Filter and clean data
        df = option_chain[['strike', 'impliedVolatility']].dropna()
        df = df[df['impliedVolatility'] > 0.01]  # Remove zero/tiny IVs
        df = df.sort_values('strike')
        
        if len(df) < 5:
            self.pdf = None
            return self
        
        strikes = df['strike'].values
        ivs = df['impliedVolatility'].values
        
        # 1. Fit cubic spline to IV smile
        try:
            iv_spline = CubicSpline(strikes, ivs, extrapolate=True)
        except:
            self.pdf = None
            return self
        
        # 2. Generate fine strike grid
        k_min, k_max = strikes.min(), strikes.max()
        self.strikes = np.linspace(k_min, k_max, 200)
        
        # 3. Calculate call prices using Black-Scholes
        def bs_call(S, K, T, r, sigma):
            if sigma <= 0 or T <= 0:
                return max(0, S - K)
            d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)
            return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        
        call_prices = np.array([bs_call(spot, k, T, self.r, iv_spline(k)) for k in self.strikes])
        
        # 4. Numerical second derivative (Breeden-Litzenberger)
        dk = self.strikes[1] - self.strikes[0]
        d2C_dK2 = np.gradient(np.gradient(call_prices, dk), dk)
        
        # 5. Risk-neutral PDF
        self.pdf = np.exp(self.r * T) * d2C_dK2
        self.pdf = np.maximum(self.pdf, 0)  # PDF must be non-negative
        
        # Normalize
        integral = _trapezoid(self.pdf, self.strikes)
        if integral > 0:
            self.pdf /= integral
        
        return self
    
    def predict(self, current_data: pd.DataFrame, horizon_days: int = 30) -> RiskEstimate:
        """Generate crash probabilities by integrating PDF tails."""
        if self.pdf is None or self.spot is None:
            return RiskEstimate(
                prob_5pct_drop=0.0,
                prob_10pct_drop=0.0,
                prob_20pct_drop=0.0,
                confidence=0.0,
                metadata={'error': 'Model not fitted with option data'}
            )
        
        # Calculate price thresholds
        threshold_5 = self.spot * 0.95
        threshold_10 = self.spot * 0.90
        threshold_20 = self.spot * 0.80
        
        # Integrate PDF below thresholds
        def integrate_below(threshold):
            mask = self.strikes <= threshold
            if not np.any(mask):
                return 0.0
            return _trapezoid(self.pdf[mask], self.strikes[mask])
        
        prob_5 = integrate_below(threshold_5)
        prob_10 = integrate_below(threshold_10)
        prob_20 = integrate_below(threshold_20)
        
        # Confidence based on PDF quality and data coverage
        total_prob = _trapezoid(self.pdf, self.strikes)
        
        # Heuristic for coverage: how far do strikes go?
        strike_min, strike_max = self.strikes.min(), self.strikes.max()
        coverage_lower = (self.spot - strike_min) / self.spot
        coverage_upper = (strike_max - self.spot) / self.spot
        
        # Penalize if coverage is thin (e.g. less than 15% range)
        coverage_score = min(1.0, (coverage_lower + coverage_upper) / 0.3)
        
        confidence = total_prob * coverage_score * 0.9 # Cap at 90% for option-implied
        
        return RiskEstimate(
            prob_5pct_drop=float(prob_5),
            prob_10pct_drop=float(prob_10),
            prob_20pct_drop=float(prob_20),
            confidence=float(confidence),
            metadata={
                'spot': self.spot,
                'strike_range': (float(self.strikes.min()), float(self.strikes.max())),
                'pdf_integral': float(total_prob)
            }
        )
