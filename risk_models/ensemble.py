"""
Ensemble Risk Engine
Combines multiple risk models with configurable weights
to produce a unified crash probability estimate.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from .base import BaseRiskModel, RiskEstimate
from .rnd_model import RiskNeutralDensityModel
from .evt_model import ExtremeValueModel
from .vrp_model import VolatilityRiskPremiumModel
from .sentiment_model import SentimentModel

class EnsembleRiskEngine:
    """
    Orchestrates multiple risk models and produces weighted ensemble estimates.
    
    Features:
    - Configurable model weights
    - Confidence-weighted averaging
    - Scenario analysis for option payouts
    """
    
    DEFAULT_WEIGHTS = {
        'RND': 0.30,     # Forward-looking, market-implied
        'EVT': 0.25,     # Historical tail behavior
        'VRP': 0.25,     # Volatility regime
        'Sentiment': 0.20  # Technical indicators
    }
    
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """
        Args:
            weights: Dict mapping model names to weights (should sum to 1.0)
        """
        self.weights = weights or self.DEFAULT_WEIGHTS.copy()
        
        # Initialize models
        self.models: Dict[str, BaseRiskModel] = {
            'RND': RiskNeutralDensityModel(),
            'EVT': ExtremeValueModel(),
            'VRP': VolatilityRiskPremiumModel(),
            'Sentiment': SentimentModel()
        }
        
        self.last_estimates: Dict[str, RiskEstimate] = {}
        self.ensemble_estimate: Optional[RiskEstimate] = None
        
    def set_weights(self, weights: Dict[str, float]):
        """Update model weights."""
        total = sum(weights.values())
        self.weights = {k: v/total for k, v in weights.items()}  # Normalize
        
    def fit(self, historical_data: pd.DataFrame,
            option_chain: Optional[pd.DataFrame] = None,
            spot: Optional[float] = None,
            T: float = 30/365,
            vix_data: Optional[pd.DataFrame] = None):
        """
        Fit all models on the data.
        
        Args:
            historical_data: Price history (must have 'Close' column)
            option_chain: Current option chain for RND model
            spot: Current spot price
            T: Time to expiry for options
            vix_data: VIX history for VRP model
        """
        # RND Model (needs option chain)
        self.models['RND'].fit(
            historical_data, 
            option_chain=option_chain,
            spot=spot,
            T=T
        )
        
        # EVT Model (historical only)
        self.models['EVT'].fit(historical_data)
        
        # VRP Model (needs VIX)
        self.models['VRP'].fit(historical_data, vix_data=vix_data)
        
        # Sentiment Model (historical only)
        self.models['Sentiment'].fit(historical_data)
        
        return self
    
    def predict(self, current_data: pd.DataFrame, 
                horizon_days: int = 30) -> RiskEstimate:
        """
        Generate ensemble crash probability estimate.
        """
        self.last_estimates = {}
        
        # Get predictions from each model
        for name, model in self.models.items():
            try:
                self.last_estimates[name] = model.predict(current_data, horizon_days)
            except Exception as e:
                # Model failed, give it zero weight in ensemble
                self.last_estimates[name] = RiskEstimate(
                    prob_5pct_drop=0,
                    prob_10pct_drop=0,
                    prob_20pct_drop=0,
                    confidence=0,
                    metadata={'error': str(e)}
                )
        
        # Weighted average (using both explicit weights and model confidence)
        total_weight = 0
        weighted_5 = 0
        weighted_10 = 0
        weighted_20 = 0
        
        for name, estimate in self.last_estimates.items():
            w = self.weights.get(name, 0) * estimate.confidence
            total_weight += w
            weighted_5 += w * estimate.prob_5pct_drop
            weighted_10 += w * estimate.prob_10pct_drop
            weighted_20 += w * estimate.prob_20pct_drop
        
        if total_weight > 0:
            ensemble_5 = weighted_5 / total_weight
            ensemble_10 = weighted_10 / total_weight
            ensemble_20 = weighted_20 / total_weight
        else:
            # Fallback to simple average
            ensemble_5 = np.mean([e.prob_5pct_drop for e in self.last_estimates.values()])
            ensemble_10 = np.mean([e.prob_10pct_drop for e in self.last_estimates.values()])
            ensemble_20 = np.mean([e.prob_20pct_drop for e in self.last_estimates.values()])
        
        # Ensemble confidence is weighted average of individual confidences
        ensemble_confidence = sum(
            self.weights.get(name, 0) * est.confidence 
            for name, est in self.last_estimates.items()
        )
        
        self.ensemble_estimate = RiskEstimate(
            prob_5pct_drop=float(ensemble_5),
            prob_10pct_drop=float(ensemble_10),
            prob_20pct_drop=float(ensemble_20),
            confidence=float(ensemble_confidence),
            metadata={
                'individual_estimates': {
                    name: {
                        'prob_5pct': est.prob_5pct_drop,
                        'prob_10pct': est.prob_10pct_drop,
                        'prob_20pct': est.prob_20pct_drop,
                        'confidence': est.confidence
                    }
                    for name, est in self.last_estimates.items()
                },
                'weights': self.weights.copy(),
                'effective_weights': {
                    name: self.weights.get(name, 0) * self.last_estimates[name].confidence / total_weight
                    for name in self.last_estimates
                } if total_weight > 0 else {}
            }
        )
        
        return self.ensemble_estimate
    
    def scenario_analysis(self, spot: float, strike: float, T: float, 
                          r: float, sigma: float, option_type: str = 'put',
                          option_premium: float = 0) -> pd.DataFrame:
        """
        Calculate expected value of an option under different crash scenarios.
        
        Args:
            spot: Current spot price
            strike: Option strike price
            T: Time to expiry
            r: Risk-free rate
            sigma: Volatility
            option_type: 'call' or 'put'
            option_premium: Current option price paid
        
        Returns:
            DataFrame with scenarios, probabilities, payouts, and expected values
        """
        if self.ensemble_estimate is None:
            raise ValueError("Must call predict() before scenario_analysis()")
        
        scenarios = [
            ('Base (0%)', 1.00, 0),
            ('5% Drop', 0.95, self.ensemble_estimate.prob_5pct_drop),
            ('10% Drop', 0.90, self.ensemble_estimate.prob_10pct_drop),
            ('20% Drop', 0.80, self.ensemble_estimate.prob_20pct_drop),
        ]
        
        results = []
        remaining_prob = 1.0
        
        for scenario_name, price_mult, cumulative_prob in scenarios:
            scenario_spot = spot * price_mult
            
            # Calculate option intrinsic value at expiry
            if option_type.lower() == 'put':
                payout = max(0, strike - scenario_spot)
            else:
                payout = max(0, scenario_spot - strike)
            
            profit = payout - option_premium
            
            # Convert cumulative to marginal probability
            # P(exactly this scenario) ≈ P(at least this) - P(worse)
            marginal_prob = cumulative_prob if scenario_name == scenarios[-1][0] else max(0, cumulative_prob - scenarios[scenarios.index((scenario_name, price_mult, cumulative_prob)) + 1][2]) if scenarios.index((scenario_name, price_mult, cumulative_prob)) < len(scenarios) - 1 else cumulative_prob
            
            results.append({
                'Scenario': scenario_name,
                'Spot Price': scenario_spot,
                'Probability': cumulative_prob,
                'Payout': payout,
                'Profit/Loss': profit,
                'Expected Value': profit * cumulative_prob
            })
        
        return pd.DataFrame(results)
    
    def get_model_breakdown(self) -> pd.DataFrame:
        """Get a breakdown of individual model estimates."""
        if not self.last_estimates:
            return pd.DataFrame()
        
        rows = []
        for name, est in self.last_estimates.items():
            rows.append({
                'Model': name,
                'Weight': self.weights.get(name, 0),
                'P(5% Drop)': est.prob_5pct_drop,
                'P(10% Drop)': est.prob_10pct_drop,
                'P(20% Drop)': est.prob_20pct_drop,
                'Confidence': est.confidence
            })
        
        return pd.DataFrame(rows)
