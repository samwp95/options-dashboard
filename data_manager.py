import streamlit as st
import yfinance as yf
import pandas as pd
from pricing_engine import calculate_volatility

@st.cache_data(ttl=3600)
def get_market_context(symbol):
    """Fetch spot price and available expiration dates."""
    ticker = yf.Ticker(symbol)
    try:
        spot = ticker.fast_info['lastPrice']
        expirations = list(ticker.options)
        return spot, expirations
    except Exception:
        return None, None

@st.cache_data(ttl=600)
def get_option_chain_data(symbol, expiry):
    """Fetch calls and puts for a specific expiry."""
    ticker = yf.Ticker(symbol)
    chain = ticker.option_chain(expiry)
    return chain.calls, chain.puts

@st.cache_data(ttl=86400)
def fetch_historical_series(symbol, period):
    """Fetch historical price and VIX data."""
    t = yf.Ticker(symbol)
    v = yf.Ticker("^VIX")
    h = t.history(period=period).copy()
    vh = v.history(period=period)['Close'].copy()
    h['RV'] = calculate_volatility(h['Close'])
    return h, vh
