"""
Volatility Risk Premium (VRP) Model
Compares implied volatility (VIX) with realized volatility
to detect market complacency or fear.
"""
import numpy as np
import pandas as pd
from typing import Optional
from .base import BaseRiskModel, RiskEstimate

class VolatilityRiskPremiumModel(BaseRiskModel):
    """
    Estimates crash probability based on Volatility Risk Premium.
    
    VRP = Implied Vol (VIX) - Realized Vol
    
    - High VRP (VIX >> RV): Market pricing in fear, crash may already be expected
    - Low/Negative VRP (VIX < RV): Complacency, market may be underpricing risk
    """
    
    def __init__(self, rv_window: int = 30):
        """
        Args:
            rv_window: Rolling window for realized volatility calculation
        """
        self.rv_window = rv_window
        self.historical_vrp = None
        self.current_rv = None
        self.vrp_percentile = None
        
    @property
    def name(self) -> str:
        return "Volatility Risk Premium"
    
    def fit(self, historical_data: pd.DataFrame, 
            vix_data: Optional[pd.DataFrame] = None,
            **kwargs) -> 'VolatilityRiskPremiumModel':
        """
        Calculate historical VRP distribution.
        
        Args:
            historical_data: DataFrame with 'Close' column
            vix_data: DataFrame with VIX 'Close' values (aligned by date)
        """
        prices = historical_data['Close']
        
        # Calculate realized volatility (annualized)
        log_returns = np.log(prices / prices.shift(1))
        rv = log_returns.rolling(window=self.rv_window).std() * np.sqrt(252)
        
        self.current_rv = rv.iloc[-1] if not rv.empty else 0.15
        
        if vix_data is not None and not vix_data.empty:
            # Align VIX data with price data
            vix = vix_data['Close'] / 100  # VIX is quoted as percentage
            
            # Calculate VRP where we have both
            common_idx = rv.index.intersection(vix.index)
            if len(common_idx) > 20:
                vrp = vix.loc[common_idx] - rv.loc[common_idx]
                self.historical_vrp = vrp.dropna()
                self.current_vix = vix.iloc[-1]
            else:
                self.historical_vrp = None
                self.current_vix = 0.20  # Default assumption
        else:
            self.historical_vrp = None
            self.current_vix = 0.20
        
        return self
    
    def predict(self, current_data: pd.DataFrame, horizon_days: int = 30) -> RiskEstimate:
        """
        Estimate crash probability based on VRP regime.
        """
        if self.historical_vrp is None or len(self.historical_vrp) < 50:
            # Not enough data, use heuristic
            return self._heuristic_predict()
        
        current_vrp = self.current_vix - self.current_rv
        
        # Where does current VRP fall in historical distribution?
        self.vrp_percentile = (self.historical_vrp < current_vrp).mean()
        
        # Low VRP percentile = complacency = higher crash risk
        # High VRP percentile = fear already priced in = lower crash risk
        
        # Map percentile to crash probability
        # When VRP is very low (complacency), increase crash prob
        complacency_factor = 1.0 - self.vrp_percentile  # 0 = extreme fear, 1 = extreme complacency
        
        # Base probabilities from historical frequency
        base_5 = 0.15   # ~15% chance of 5% drop in 30 days historically
        base_10 = 0.05  # ~5% chance of 10% drop
        base_20 = 0.01  # ~1% chance of 20% drop
        
        # Adjust based on complacency (up to 2x multiplier)
        multiplier = 1.0 + complacency_factor
        
        prob_5 = min(1.0, base_5 * multiplier)
        prob_10 = min(1.0, base_10 * multiplier)
        prob_20 = min(1.0, base_20 * multiplier * 1.5)  # Tail events get extra boost
        
        return RiskEstimate(
            prob_5pct_drop=float(prob_5),
            prob_10pct_drop=float(prob_10),
            prob_20pct_drop=float(prob_20),
            confidence=0.6,
            metadata={
                'current_vrp': float(current_vrp),
                'vrp_percentile': float(self.vrp_percentile),
                'current_rv': float(self.current_rv),
                'current_vix': float(self.current_vix),
                'complacency_factor': float(complacency_factor)
            }
        )
    
    def _heuristic_predict(self) -> RiskEstimate:
        """Fallback when insufficient data."""
        return RiskEstimate(
            prob_5pct_drop=0.15,
            prob_10pct_drop=0.05,
            prob_20pct_drop=0.01,
            confidence=0.3,
            metadata={'error': 'Insufficient VIX data, using heuristics'}
        )
