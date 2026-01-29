"""
Backtest Framework for Risk Models
Provides tools for evaluating model accuracy on historical data.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Type
from .base import BaseRiskModel, RiskEstimate

class RiskModelBacktester:
    """
    Walk-forward backtesting framework for risk models.
    
    Evaluates model predictions against actual outcomes
    to assess calibration and accuracy.
    """
    
    def __init__(self, model: BaseRiskModel):
        """
        Args:
            model: Risk model to backtest
        """
        self.model = model
        self.results: Optional[pd.DataFrame] = None
        self.metrics: Dict = {}
        
    def run(self, historical_data: pd.DataFrame,
            lookback_days: int = 252,
            horizon_days: int = 30,
            step_days: int = 5) -> pd.DataFrame:
        """
        Run walk-forward backtest.
        
        Args:
            historical_data: Full historical price data
            lookback_days: Training window size
            horizon_days: Prediction horizon
            step_days: Days between predictions
            
        Returns:
            DataFrame with predictions and outcomes
        """
        self.results = self.model.backtest(
            historical_data, 
            lookback_days, 
            horizon_days, 
            step_days
        )
        self._calculate_metrics()
        return self.results
    
    def _calculate_metrics(self):
        """Calculate performance metrics."""
        if self.results is None or len(self.results) == 0:
            return
        
        df = self.results
        
        # Brier Score (lower is better)
        # Measures calibration: how close probabilities are to actual outcomes
        self.metrics['brier_5pct'] = np.mean((df['pred_prob_5pct'] - df['actual_5pct_drop'].astype(float))**2)
        self.metrics['brier_10pct'] = np.mean((df['pred_prob_10pct'] - df['actual_10pct_drop'].astype(float))**2)
        self.metrics['brier_20pct'] = np.mean((df['pred_prob_20pct'] - df['actual_20pct_drop'].astype(float))**2)
        
        # Hit Rate: When model predicted high prob (>50%), did event occur?
        for threshold in [5, 10, 20]:
            high_prob_mask = df[f'pred_prob_{threshold}pct'] > 0.5
            if high_prob_mask.sum() > 0:
                hits = df.loc[high_prob_mask, f'actual_{threshold}pct_drop'].sum()
                self.metrics[f'hit_rate_{threshold}pct'] = hits / high_prob_mask.sum()
            else:
                self.metrics[f'hit_rate_{threshold}pct'] = np.nan
        
        # Actual event frequencies (for calibration comparison)
        self.metrics['actual_freq_5pct'] = df['actual_5pct_drop'].mean()
        self.metrics['actual_freq_10pct'] = df['actual_10pct_drop'].mean()
        self.metrics['actual_freq_20pct'] = df['actual_20pct_drop'].mean()
        
        # Average predicted probabilities
        self.metrics['avg_pred_5pct'] = df['pred_prob_5pct'].mean()
        self.metrics['avg_pred_10pct'] = df['pred_prob_10pct'].mean()
        self.metrics['avg_pred_20pct'] = df['pred_prob_20pct'].mean()
        
        # Calibration ratio (predicted / actual, 1.0 is perfect)
        for threshold in [5, 10, 20]:
            actual = self.metrics[f'actual_freq_{threshold}pct']
            if actual > 0:
                self.metrics[f'calibration_{threshold}pct'] = self.metrics[f'avg_pred_{threshold}pct'] / actual
            else:
                self.metrics[f'calibration_{threshold}pct'] = np.nan
    
    def get_metrics(self) -> Dict:
        """Return calculated metrics."""
        return self.metrics
    
    def get_calibration_summary(self) -> pd.DataFrame:
        """Get a summary comparing predicted vs actual frequencies."""
        if not self.metrics:
            return pd.DataFrame()
        
        return pd.DataFrame({
            'Threshold': ['5%', '10%', '20%'],
            'Avg Predicted': [
                self.metrics.get('avg_pred_5pct', 0),
                self.metrics.get('avg_pred_10pct', 0),
                self.metrics.get('avg_pred_20pct', 0)
            ],
            'Actual Frequency': [
                self.metrics.get('actual_freq_5pct', 0),
                self.metrics.get('actual_freq_10pct', 0),
                self.metrics.get('actual_freq_20pct', 0)
            ],
            'Calibration Ratio': [
                self.metrics.get('calibration_5pct', np.nan),
                self.metrics.get('calibration_10pct', np.nan),
                self.metrics.get('calibration_20pct', np.nan)
            ],
            'Brier Score': [
                self.metrics.get('brier_5pct', np.nan),
                self.metrics.get('brier_10pct', np.nan),
                self.metrics.get('brier_20pct', np.nan)
            ]
        })


def compare_models(models: List[BaseRiskModel],
                   historical_data: pd.DataFrame,
                   lookback_days: int = 252,
                   horizon_days: int = 30,
                   step_days: int = 5) -> pd.DataFrame:
    """
    Compare multiple models on the same dataset.
    
    Args:
        models: List of risk models to compare
        historical_data: Price history
        lookback_days, horizon_days, step_days: Backtest parameters
    
    Returns:
        DataFrame comparing model metrics
    """
    comparison = []
    
    for model in models:
        bt = RiskModelBacktester(model)
        bt.run(historical_data, lookback_days, horizon_days, step_days)
        metrics = bt.get_metrics()
        metrics['Model'] = model.name
        comparison.append(metrics)
    
    return pd.DataFrame(comparison).set_index('Model')
