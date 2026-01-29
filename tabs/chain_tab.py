import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pricing_engine import black_scholes, binomial_price
from data_manager import get_option_chain_data

def render_chain_tab(ticker_symbol, expirations, spot, risk_free_rate, expected_vol):
    col1, col2 = st.columns([1, 4])
    with col1:
        expiry = st.selectbox("Select Expiration", expirations, key="chain_expiry")
        opt_type = st.radio("Option Type", ["Call", "Put"], key="chain_type")
        
        with st.expander("📖 Methodology"):
            st.markdown("""
            **Black-Scholes**: Standard model for European options, assuming constant volatility and log-normal distributions.
            
            **Binomial**: Cox-Ross-Rubinstein model that accounts for early exercise, making it superior for American-style puts and dividend-paying stocks.
            """)
            
        model_selection = st.multiselect("Models to Show", ["Black-Scholes", "Binomial (American)"], default=["Black-Scholes", "Binomial (American)"])
        strike_range = st.slider("Strike Range (% from Spot)", 1, 50, 15)
    
    calls, puts = get_option_chain_data(ticker_symbol, expiry)
    df = calls if opt_type == "Call" else puts
    
    T = (pd.to_datetime(expiry) - pd.Timestamp.today()).days / 365.0
    T = max(T, 0.001)
    
    lb, ub = spot * (1 - strike_range/100), spot * (1 + strike_range/100)
    df = df[(df['strike'] >= lb) & (df['strike'] <= ub)].copy()
    
    if df.empty:
        st.warning("No data found for the selected strike range.")
        return df, expiry, opt_type # Return df so subsequent tabs can use it if needed
    else:
        if "Black-Scholes" in model_selection:
            df['BS_Price'] = df['strike'].apply(lambda k: black_scholes(spot, k, T, risk_free_rate, expected_vol, opt_type.lower())['price'])
        if "Binomial (American)" in model_selection:
            df['Binomial_Price'] = df['strike'].apply(lambda k: binomial_price(spot, k, T, risk_free_rate, expected_vol, opt_type.lower(), steps=50))

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df['strike'], y=df['lastPrice'], name="Market Last", mode='lines+markers', line=dict(color='#64ffda', width=3)))
        if "Black-Scholes" in model_selection:
            fig.add_trace(go.Scatter(x=df['strike'], y=df['BS_Price'], name="BS Fair Value", line=dict(color='#ff4b4b', dash='dash')))
        if "Binomial (American)" in model_selection:
            fig.add_trace(go.Scatter(x=df['strike'], y=df['Binomial_Price'], name="Binomial Fair Value", line=dict(color='#a29bfe', dash='dot')))
        
        fig.add_vline(x=spot, line_dash="dash", line_color="white", annotation_text=f"Spot: {spot:.2f}")
        fig.update_layout(title=f"{opt_type} Chain Analysis - {expiry}", xaxis_title="Strike", yaxis_title="Price", template="plotly_dark", hovermode="x unified")
        st.plotly_chart(fig, width='stretch')
        
        cols_to_show = ['strike', 'lastPrice', 'impliedVolatility', 'volume', 'openInterest']
        if "BS_Price" in df.columns: cols_to_show.insert(2, 'BS_Price')
        st.dataframe(df[cols_to_show].style.format(precision=2), width='stretch')
        
        return df, expiry, opt_type
