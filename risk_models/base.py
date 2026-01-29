"""
Base class for all risk models.
Provides a common interface for calculating crash probabilities 
and enables consistent backtesting.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional
import pandas as pd
import numpy as np

@dataclass
class RiskEstimate:
    """Standardized output from all risk models."""
    prob_5pct_drop: float   # P(return < -5%)
    prob_10pct_drop: float  # P(return < -10%)
    prob_20pct_drop: float  # P(return < -20%)
    confidence: float       # Model's confidence in its estimate (0-1)
    metadata: Dict          # Model-specific diagnostics

class BaseRiskModel(ABC):
    """
    Abstract base class for all risk estimation models.
    
    All models must implement:
    - fit(): Train/calibrate the model on historical data
    - predict(): Generate crash probabilities for a given horizon
    - name: A human-readable name for the model
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Human readable name of the model."""
        pass
    
    @abstractmethod
    def fit(self, historical_data: pd.DataFrame, **kwargs) -> 'BaseRiskModel':
        """
        Calibrate the model on historical data.
        
        Args:
            historical_data: DataFrame with at least 'Close' column and DatetimeIndex
            **kwargs: Model-specific parameters
        
        Returns:
            self for method chaining
        """
        pass
    
    @abstractmethod
    def predict(self, current_data: pd.DataFrame, horizon_days: int = 30) -> RiskEstimate:
        """
        Generate crash probability estimates.
        
        Args:
            current_data: Recent market data (e.g., last 30 days)
            horizon_days: Forecast horizon in calendar days
        
        Returns:
            RiskEstimate with probabilities for various drop scenarios
        """
        pass
    
    def backtest(self, historical_data: pd.DataFrame, 
                 lookback_days: int = 252, 
                 horizon_days: int = 30,
                 step_days: int = 5) -> pd.DataFrame:
        """
        Walk-forward backtest of the model's predictions.
        
        Args:
            historical_data: Full historical dataset
            lookback_days: Training window size
            horizon_days: Prediction horizon
            step_days: Days to step forward between predictions
        
        Returns:
            DataFrame with predictions and actual outcomes
        """
        results = []
        data = historical_data.copy()
        
        for i in range(lookback_days, len(data) - horizon_days, step_days):
            train_data = data.iloc[i - lookback_days:i]
            future_data = data.iloc[i:i + horizon_days]
            
            self.fit(train_data)
            current_slice = data.iloc[i-30:i] # Last 30 days for prediction context
            estimate = self.predict(current_slice, horizon_days)
            
            # Calculate actual outcome
            start_price = data.iloc[i]['Close']
            end_price = future_data.iloc[-1]['Close']
            actual_return = (end_price - start_price) / start_price
            
            results.append({
                'date': data.index[i],
                'pred_prob_5pct': estimate.prob_5pct_drop,
                'pred_prob_10pct': estimate.prob_10pct_drop,
                'pred_prob_20pct': estimate.prob_20pct_drop,
                'actual_return': actual_return,
                'actual_5pct_drop': actual_return < -0.05,
                'actual_10pct_drop': actual_return < -0.10,
                'actual_20pct_drop': actual_return < -0.20,
                'confidence': estimate.confidence
            })
        
        return pd.DataFrame(results)
