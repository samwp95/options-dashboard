"""
Sentiment Model
Combines technical indicators (RSI, Momentum, Mean-Reversion)
to estimate market overbought/oversold conditions.
"""
import numpy as np
import pandas as pd
from typing import Dict
from .base import BaseRiskModel, RiskEstimate

class SentimentModel(BaseRiskModel):
    """
    Technical sentiment-based crash probability estimator.
    
    Combines:
    - RSI (Relative Strength Index): Overbought > 70
    - Momentum (Rate of Change): Recent trend strength
    - Mean Reversion Z-Score: Distance from moving average
    """
    
    def __init__(self, rsi_period: int = 14, momentum_period: int = 20, ma_period: int = 200):
        self.rsi_period = rsi_period
        self.momentum_period = momentum_period
        self.ma_period = ma_period
        self.indicators: Dict = {}
        
    @property
    def name(self) -> str:
        return "Technical Sentiment"
    
    def _calculate_rsi(self, prices: pd.Series) -> pd.Series:
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    def _calculate_momentum(self, prices: pd.Series) -> pd.Series:
        """Calculate Rate of Change (momentum)."""
        return (prices / prices.shift(self.momentum_period) - 1) * 100
    
    def _calculate_zscore(self, prices: pd.Series) -> pd.Series:
        """Calculate Z-score relative to moving average."""
        ma = prices.rolling(window=self.ma_period).mean()
        std = prices.rolling(window=self.ma_period).std()
        return (prices - ma) / std
    
    def fit(self, historical_data: pd.DataFrame, **kwargs) -> 'SentimentModel':
        """
        Calculate technical indicators.
        """
        prices = historical_data['Close']
        
        rsi = self._calculate_rsi(prices)
        momentum = self._calculate_momentum(prices)
        zscore = self._calculate_zscore(prices)
        
        self.indicators = {
            'rsi': rsi.iloc[-1] if not rsi.empty else 50,
            'momentum': momentum.iloc[-1] if not momentum.empty else 0,
            'zscore': zscore.iloc[-1] if not zscore.empty else 0,
            'rsi_history': rsi,
            'momentum_history': momentum,
            'zscore_history': zscore
        }
        
        return self
    
    def predict(self, current_data: pd.DataFrame, horizon_days: int = 30) -> RiskEstimate:
        """
        Estimate crash probability based on sentiment indicators.
        
        Logic:
        - High RSI (overbought) + High momentum + High Z-score = elevated crash risk
        - Market extended far above mean tends to revert
        """
        if not self.indicators:
            return RiskEstimate(
                prob_5pct_drop=0.10,
                prob_10pct_drop=0.03,
                prob_20pct_drop=0.005,
                confidence=0.3,
                metadata={'error': 'Indicators not calculated'}
            )
        
        rsi = self.indicators['rsi']
        momentum = self.indicators['momentum']
        zscore = self.indicators['zscore']
        
        # Score each indicator (0 = low risk, 1 = high risk)
        # RSI: overbought > 70 is risky
        rsi_score = max(0, (rsi - 50) / 50) if rsi > 50 else 0
        
        # Momentum: strong positive momentum means extended, could reverse
        momentum_score = max(0, momentum / 20) if momentum > 0 else 0
        
        # Z-score: > 2 std above mean is risky
        zscore_score = max(0, zscore / 3) if zscore > 0 else 0
        
        # Composite sentiment risk score (0-1)
        composite_score = (rsi_score * 0.4 + momentum_score * 0.3 + zscore_score * 0.3)
        composite_score = min(1.0, composite_score)
        
        # Map to probabilities
        # Base rate + sentiment adjustment
        base_5 = 0.12
        base_10 = 0.04
        base_20 = 0.008
        
        # Sentiment can increase probs by up to 2.5x
        multiplier = 1.0 + (composite_score * 1.5)
        
        prob_5 = min(0.80, base_5 * multiplier)
        prob_10 = min(0.50, base_10 * multiplier)
        prob_20 = min(0.20, base_20 * multiplier)
        
        return RiskEstimate(
            prob_5pct_drop=float(prob_5),
            prob_10pct_drop=float(prob_10),
            prob_20pct_drop=float(prob_20),
            confidence=0.5,  # Technical indicators have moderate predictive power
            metadata={
                'rsi': float(rsi),
                'momentum': float(momentum),
                'zscore': float(zscore),
                'composite_score': float(composite_score),
                'rsi_score': float(rsi_score),
                'momentum_score': float(momentum_score),
                'zscore_score': float(zscore_score)
            }
        )
