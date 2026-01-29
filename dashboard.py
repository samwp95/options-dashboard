import streamlit as st
import pandas as pd
from data_manager import get_market_context
from tabs.chain_tab import render_chain_tab
from tabs.term_structure_tab import render_term_structure_tab
from tabs.historical_tab import render_historical_tab
from tabs.monte_carlo_tab import render_monte_carlo_tab
from tabs.risk_tab import render_risk_tab

# --- Page Config ---
st.set_page_config(page_title="Options Alpha Dashboard", layout="wide", page_icon="📈")

# --- Custom Styling ---
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #3e4452;
    }
    h1, h2, h3 {
        color: #ccd6f6;
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar Inputs ---
st.sidebar.title("🛠 Controls")
ticker_symbol = st.sidebar.text_input("Ticker", value="SPY").upper()
risk_free_rate = st.sidebar.number_input("Risk Free Rate (%)", value=4.5, step=0.1) / 100
expected_vol = st.sidebar.slider("Expected Volatility (σ)", 0.01, 1.0, 0.20, 0.01)

# --- Data Loading ---
spot, expirations = get_market_context(ticker_symbol)

if spot is None or not expirations:
    st.error(f"Could not load data for {ticker_symbol}. Please check the ticker.")
    st.stop()

st.title(f"🚀 {ticker_symbol} Options Alpha Dashboard")
st.markdown(f"**Current Price:** `${spot:.2f}`")

# --- Application Tabs ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "� Chain Analysis", 
    "⏳ Term Structure", 
    "🕒 Historical", 
    "🎲 Monte Carlo", 
    "⚠️ Risk Analytics"
])

# --- TAB RENDERING ---
with tab1:
    df_chain, current_expiry, opt_type = render_chain_tab(
        ticker_symbol, expirations, spot, risk_free_rate, expected_vol
    )

with tab2:
    render_term_structure_tab(
        ticker_symbol, expirations, spot, risk_free_rate, expected_vol, df_chain, opt_type
    )

with tab3:
    render_historical_tab(ticker_symbol)

with tab4:
    render_monte_carlo_tab(spot, risk_free_rate, expected_vol, expirations)

with tab5:
    render_risk_tab(ticker_symbol, expirations, spot)
