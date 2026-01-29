import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from simulations import run_monte_carlo_simulation

def render_monte_carlo_tab(spot, risk_free_rate, expected_vol, expirations):
    st.subheader("🎲 Option Price Path Simulation")
    
    col_mc1, col_mc2 = st.columns([1, 1])
    with col_mc1:
        mc_expiry = st.selectbox("Expiry for Simulation", expirations, key="mc_expiry")
        mc_strike = st.number_input("Strike Price", value=float(round(spot, 0)), step=1.0)
    with col_mc2:
        mc_paths = st.slider("Number of Paths", 10, 500, 100)
        mc_type = st.radio("Option Type", ["Call", "Put"], key="mc_type")

    with st.expander("📖 Methodology"):
        st.markdown("""
        **Monte Carlo Simulation**: Generates hundreds of random future price trajectories using Geometric Brownian Motion (GBM). 
        This allows for path-dependent analysis of an option's value and time decay over its remaining life, providing a 
        distribution of possible outcomes rather than a single point estimate.
        """)

    if st.button("🚀 Run Monte Carlo"):
        # Time setup
        expiry_dt = pd.to_datetime(mc_expiry)
        days_to_expiry = (expiry_dt - pd.Timestamp.today().normalize()).days
        if days_to_expiry <= 0:
            st.error("Select a future expiration date.")
        else:
            prices, option_values = run_monte_carlo_simulation(
                spot, risk_free_rate, expected_vol, days_to_expiry, mc_paths, mc_strike, mc_type
            )

            # Visualization
            fig_mc = make_subplots(rows=1, cols=2, subplot_titles=("Underlying Price Paths", "Option Value Paths"))
            
            x_days = list(range(days_to_expiry + 1))
            for p in range(min(mc_paths, 50)): # Plot up to 50 paths for clarity
                fig_mc.add_trace(go.Scatter(x=x_days, y=prices[:, p], mode='lines', 
                                            line=dict(width=1), showlegend=False, opacity=0.3), row=1, col=1)
                fig_mc.add_trace(go.Scatter(x=x_days, y=option_values[:, p], mode='lines', 
                                            line=dict(width=1), showlegend=False, opacity=0.3), row=1, col=2)
            
            # Add Strike Line to path plot
            fig_mc.add_hline(y=mc_strike, line_dash="dash", line_color="red", row=1, col=1)
            
            fig_mc.update_layout(template="plotly_dark", height=500)
            st.plotly_chart(fig_mc, width='stretch')
            
            # Stats
            final_prices = prices[-1]
            final_values = option_values[-1]
            avg_final_value = np.mean(final_values)
            prob_profit = np.mean(final_values > option_values[0, 0]) * 100
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Initial Option Price", f"${option_values[0, 0]:.2f}")
            m2.metric("Expected Value (MC Avg)", f"${avg_final_value:.2f}")
            m3.metric("Prob. of Profit", f"{prob_profit:.1f}%")
            
            # Histogram of final outcomes
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(x=final_values, nbinsx=30, marker_color='#a29bfe'))
            fig_dist.update_layout(title="Distribution of Option Value at Expiry", template="plotly_dark", xaxis_title="Final Value")
            st.plotly_chart(fig_dist, width='stretch')
