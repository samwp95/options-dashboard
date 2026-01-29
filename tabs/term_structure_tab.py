import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pricing_engine import black_scholes
from data_manager import get_option_chain_data

def render_term_structure_tab(ticker_symbol, expirations, spot, risk_free_rate, expected_vol, df_chain, opt_type):
    st.subheader("Single Strike Across Expiries")
    all_strikes_ts = sorted(df_chain['strike'].unique()) if not df_chain.empty else [spot]
    selected_strike_ts = st.selectbox("Select Strike Price", all_strikes_ts, index=len(all_strikes_ts)//2 if len(all_strikes_ts) > 0 else 0, key="ts_strike")
    
    with st.expander("📖 Methodology"):
        st.markdown("""
        **Term Structure Analysis**: This view examines how an option's value changes as the expiration date moves further into the future, holding the strike price constant. 
        
        It uses the **Black-Scholes-Merton** model to calculate theoretical fair values across different durations, providing a visualization of **Time Decay (Theta)** and the cost of 'buying time'.
        """)
    
    term_data = []
    progress_bar = st.progress(0)
    limit_exp = expirations[:15]
    for i, exp in enumerate(limit_exp):
        progress_bar.progress((i + 1) / len(limit_exp))
        try:
            calls_exp, puts_exp = get_option_chain_data(ticker_symbol, exp)
            d = calls_exp if opt_type == "Call" else puts_exp
            strike_row = d[d['strike'] == selected_strike_ts]
            if not strike_row.empty:
                t_expiry = (pd.to_datetime(exp) - pd.Timestamp.today()).days / 365.0
                bs_val = black_scholes(spot, selected_strike_ts, t_expiry, risk_free_rate, expected_vol, opt_type.lower())['price']
                term_data.append({
                    'Expiry': exp,
                    'Market': strike_row.iloc[0]['lastPrice'],
                    'Model': bs_val
                })
        except: continue
    progress_bar.empty()
            
    term_df = pd.DataFrame(term_data)
    if not term_df.empty:
        fig_term = go.Figure()
        fig_term.add_trace(go.Scatter(x=term_df['Expiry'], y=term_df['Market'], name="Market Price", mode='lines+markers', line=dict(color='#64ffda')))
        fig_term.add_trace(go.Scatter(x=term_df['Expiry'], y=term_df['Model'], name="BS Fair Value", line=dict(color='#ff4b4b', dash='dash')))
        fig_term.update_layout(title=f"Term Structure for Strike {selected_strike_ts}", xaxis_title="Expiration Date", yaxis_title="Option Price", template="plotly_dark")
        st.plotly_chart(fig_term, width='stretch')
    else:
        st.warning("No data found for this strike across expiries.")
