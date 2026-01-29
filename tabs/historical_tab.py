import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from data_manager import fetch_historical_series

def render_historical_tab(ticker_symbol):
    st.subheader("Historical realized volatility vs Valuation")
    hist_period = st.selectbox("Historical Period", ["1y", "2y", "5y"], index=1)
    
    h_data, vh_data = fetch_historical_series(ticker_symbol, hist_period)
    
    fig_hist = make_subplots(specs=[[{"secondary_y": True}]])
    fig_hist.add_trace(go.Scatter(x=h_data.index, y=h_data['Close'], name="Price"), secondary_y=False)
    # Realized Vol is now a rolling series thanks to the pricing_engine fix
    fig_hist.add_trace(go.Scatter(x=h_data.index, y=h_data['RV']*100, name="Realized Vol (30d)", opacity=0.7, line=dict(color='red')), secondary_y=True)
    fig_hist.add_trace(go.Scatter(x=vh_data.index, y=vh_data, name="VIX", line=dict(dash='dot', color='#64ffda'), opacity=0.5), secondary_y=True)
    
    fig_hist.update_layout(title=f"{ticker_symbol} Historical Background", template="plotly_dark", hovermode="x unified")
    fig_hist.update_yaxes(title_text="Price ($)", secondary_y=False)
    fig_hist.update_yaxes(title_text="Volatility (%)", secondary_y=True)
    st.plotly_chart(fig_hist, width='stretch')
