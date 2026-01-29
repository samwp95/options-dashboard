# 🚀 Options Alpha Dashboard

A professional-grade, interactive Python dashboard for options pricing, volatility analysis, and quantitative risk modeling. Built with **Streamlit**, **Plotly**, and **Scipy**.

## 🌟 Key Features

The application is divided into 5 specialized data modules:

### 1. 📊 Chain Analysis
*   **Real-time Option Chain**: Visualize Call/Put open interest and volume across all strikes.
*   **Fair Value Comparison**: Compare market prices against **Black-Scholes** (European) and **Binomial** (American) models.
*   **Arbitrage Detection**: Identify strikes trading significantly away from their theoretical theoretical value.

### 2. ⏳ Term Structure
*   **Theta Decay Visualization**: Analyze how an option's value erodes over time holding the spot price constant.
*   **Model**: Uses Black-Scholes-Merton to plot the theoretical price decay curve across all available expirations.

### 3. 🕒 Historical Volatility
*   **Regime Analysis**: Compare **Realized Volatility (RV)** (30-day rolling) against the **VIX** (Implied Volatility).
*   **Context**: Visualize 2-year price history to spot volatility clustering and regime shifts.

### 4. 🎲 Monte Carlo Simulator
*   **Path-Dependent Pricing**: Simulate 100+ future price trajectories using **Geometric Brownian Motion (GBM)**.
*   **Probability Clouds**: Visualize the distribution of possible option values at expiry.
*   **Metrics**: Calculate Expected Value (EV) and Probability of Profit (PoP).

### 5. ⚠️ Quant Ensemble Risk Engine (QERS)
A modular risk engine (`risk_models/`) that combines 4 distinct quantitative signals to estimate the probability of a market crash (-5%, -10%, -20% drops).

| Model | Type | Methodology |
|-------|------|-------------|
| **RND** | Forward-Looking | Extracts **Risk-Neutral Density** from the option chain's volatility smile (Breeden-Litzenberger). |
| **EVT** | Historical Tail | Fits a **Generalized Pareto Distribution (GPD)** to the "fat tails" of historical daily losses. |
| **VRP** | Volatility Regime | Compares Implied vs Realized Volatility to detect market complacency (Negative VRP) or fear. |
| **Sentiment** | Technicals | Combines RSI, Rate-of-Change (Momentum), and Z-Scores to detect overextended mean-reversion signals. |

## 🛠️ Installation & Usage

### Prerequisites
*   Python 3.8+
*   Pip

### Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/options-alpha-dashboard.git
cd options-alpha-dashboard

# Install dependencies
pip install streamlit pandas numpy scipy yfinance plotly
```

### Run the Dashboard
```bash
streamlit run dashboard.py
```

## 📂 Project Structure

The codebase is refactored for modularity and extensibility:

```
├── dashboard.py           # Application entry point & routing
├── data_manager.py        # Centralized yfinance data fetching & caching
├── simulations.py         # Monte Carlo / GBM logic
├── pricing_engine.py      # Core quant formulas (BSM, Binomial, Greeks)
├── tabs/                  # UI Modules for each dashboard tab
│   ├── chain_tab.py
│   ├── term_structure_tab.py
│   ├── historical_tab.py
│   ├── monte_carlo_tab.py
│   └── risk_tab.py
└── risk_models/           # QERS Risk Engine Package
    ├── base.py            # Abstract Base Class
    ├── rnd_model.py       # Breeden-Litzenberger RND
    ├── evt_model.py       # Extreme Value Theory
    ├── vrp_model.py       # Volatility Risk Premium
    ├── sentiment_model.py # Technical Indicators
    └── ensemble.py        # Weighted Ensemble Orchestrator
```
