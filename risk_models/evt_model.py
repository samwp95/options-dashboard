"""
Extreme Value Theory (EVT) Model
Fits a Generalized Pareto Distribution (GPD) to historical tail losses
to estimate crash probabilities.
"""
import numpy as np
import pandas as pd
from scipy.stats import genpareto
from scipy.optimize import minimize
from typing import Tuple
from .base import BaseRiskModel, RiskEstimate

class ExtremeValueModel(BaseRiskModel):
    """
    Uses Extreme Value Theory to model tail risk.
    
    Fits a Generalized Pareto Distribution (GPD) to losses 
    exceeding a high threshold (e.g., 95th percentile of losses).
    """
    
    def __init__(self, threshold_quantile: float = 0.95):
        """
        Args:
            threshold_quantile: Quantile above which to fit GPD (0.90-0.99)
        """
        self.threshold_quantile = threshold_quantile
        self.threshold = None
        self.gpd_params = None  # (shape, loc, scale)
        self.exceedance_rate = None
        
    @property
    def name(self) -> str:
        return "Extreme Value Theory (GPD)"
    
    def fit(self, historical_data: pd.DataFrame, **kwargs) -> 'ExtremeValueModel':
        """
        Fit GPD to historical losses exceeding the threshold.
        
        Args:
            historical_data: DataFrame with 'Close' column and DatetimeIndex
        """
        # Calculate daily returns
        prices = historical_data['Close']
        returns = prices.pct_change().dropna()
        
        # We model losses (negative of returns)
        losses = -returns
        
        # Define threshold as the quantile of losses
        self.threshold = losses.quantile(self.threshold_quantile)
        
        # Extract exceedances
        exceedances = losses[losses > self.threshold] - self.threshold
        
        if len(exceedances) < 10:
            # Not enough tail data
            self.gpd_params = None
            self.exceedance_rate = 0
            return self
        
        # Fit GPD using Maximum Likelihood
        try:
            # genpareto.fit returns (shape, loc, scale)
            # We fix loc=0 since exceedances are already shifted
            shape, loc, scale = genpareto.fit(exceedances, floc=0)
            self.gpd_params = (shape, 0, scale)
        except:
            self.gpd_params = None
            return self
        
        # Rate of exceedance (probability of exceeding threshold on any day)
        self.exceedance_rate = len(exceedances) / len(losses)
        
        return self
    
    def predict(self, current_data: pd.DataFrame, horizon_days: int = 30) -> RiskEstimate:
        """
        Estimate crash probabilities using the fitted GPD.
        
        Uses the tail probability formula:
        P(X > x) = P(X > u) * P(X > x | X > u)
                 = exceedance_rate * (1 - GPD_CDF(x - u))
        """
        if self.gpd_params is None:
            return RiskEstimate(
                prob_5pct_drop=0.0,
                prob_10pct_drop=0.0,
                prob_20pct_drop=0.0,
                confidence=0.0,
                metadata={'error': 'GPD not fitted'}
            )
        
        shape, loc, scale = self.gpd_params
        
        def tail_prob(loss_level):
            """P(daily loss > loss_level)"""
            if loss_level <= self.threshold:
                # Below threshold, use empirical rate
                return self.exceedance_rate
            excess = loss_level - self.threshold
            gpd_survival = 1 - genpareto.cdf(excess, shape, loc=loc, scale=scale)
            return self.exceedance_rate * gpd_survival
        
        # Convert horizon-period drops to daily loss equivalent
        # Approximate: for small returns, period return ≈ sum of daily returns
        # For crash probability, we care about max drawdown
        # Simplified: assume crash can happen on any single day
        
        # Daily tail probs
        p_daily_5 = tail_prob(0.05)
        p_daily_10 = tail_prob(0.10)
        p_daily_20 = tail_prob(0.20)
        
        # Probability of at least one such day in horizon
        # P(at least one) = 1 - P(none) = 1 - (1 - p)^n
        def period_prob(daily_p, n_days):
            return 1 - (1 - daily_p) ** n_days
        
        prob_5 = period_prob(p_daily_5, horizon_days)
        prob_10 = period_prob(p_daily_10, horizon_days)
        prob_20 = period_prob(p_daily_20, horizon_days)
        
        return RiskEstimate(
            prob_5pct_drop=float(prob_5),
            prob_10pct_drop=float(prob_10),
            prob_20pct_drop=float(prob_20),
            confidence=0.7,  # EVT is robust but historical-only
            metadata={
                'gpd_shape': float(shape),
                'gpd_scale': float(scale),
                'threshold': float(self.threshold),
                'exceedance_rate': float(self.exceedance_rate)
            }
        )
