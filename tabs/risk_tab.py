import streamlit as st
import pandas as pd
import yfinance as yf
from risk_models.ensemble import EnsembleRiskEngine
from data_manager import get_option_chain_data

def render_risk_tab(ticker_symbol, expirations, spot):
    st.subheader("⚠️ Quant Ensemble Risk Engine (QERS)")
    
    with st.expander("📖 Methodology & Model Explanations"):
        st.markdown("""
        **QERS** combines four specialized quantitative models to create a robust crash probability estimate:
        
        *   **Risk-Neutral Density (RND)**: Extracts market probabilities directly from the option chain's 'IV smile'. It uses the Breeden-Litzenberger formula to reverse-engineer the probability distribution investors are currently pricing in.
        *   **Extreme Value Theory (EVT)**: Focuses specifically on the 'fat tails' of historical data. By fitting a Generalized Pareto Distribution to the worst historical daily losses, it estimates the likelihood of rare but catastrophic events.
        *   **Volatility Risk Premium (VRP)**: Compares Implied Volatility (VIX) with Realized Volatility. A low or negative premium often signals market complacency, whereas a high premium suggests fear is already priced in.
        *   **Technical Sentiment**: Combines RSI, Momentum, and Mean-Reversion (Z-score). It identifies when the market is emotionally overextended or overbought, which often precedes a sharp correction.
        """)

    # Weight Configuration
    with st.expander("🎚️ Model Weights (Click to Customize)", expanded=False):
        st.markdown("Adjust how much each model contributes to the final estimate.")
        col_w1, col_w2, col_w3, col_w4 = st.columns(4)
        w_rnd = col_w1.slider("RND (Option-Implied)", 0.0, 1.0, 0.30, 0.05, key="w_rnd")
        w_evt = col_w2.slider("EVT (Historical Tail)", 0.0, 1.0, 0.25, 0.05, key="w_evt")
        w_vrp = col_w3.slider("VRP (Complacency)", 0.0, 1.0, 0.25, 0.05, key="w_vrp")
        w_sent = col_w4.slider("Sentiment (Technicals)", 0.0, 1.0, 0.20, 0.05, key="w_sent")
    
    risk_expiry = st.selectbox("Select Expiry for Analysis", expirations, key="risk_expiry")
    
    # Run analysis
    if st.button("🔬 Run Ensemble Analysis", type="primary"):
        with st.spinner("Running ensemble risk models..."):
            # Fetch data
            ticker = yf.Ticker(ticker_symbol)
            hist = ticker.history(period="2y")
            vix_hist = yf.Ticker("^VIX").history(period="2y")
            
            calls, puts = get_option_chain_data(ticker_symbol, risk_expiry)
            T = (pd.to_datetime(risk_expiry) - pd.Timestamp.today()).days / 365.0
            
            # Configure and run engine
            weights = {'RND': w_rnd, 'EVT': w_evt, 'VRP': w_vrp, 'Sentiment': w_sent}
            engine = EnsembleRiskEngine(weights=weights)
            engine.fit(hist, option_chain=puts, spot=spot, T=T, vix_data=vix_hist)
            estimate = engine.predict(hist.tail(30), horizon_days=int(T * 365))
            
            # Store results in session state to persist across reruns
            st.session_state['qers_estimate'] = estimate
            st.session_state['qers_breakdown'] = engine.get_model_breakdown()
            st.session_state['qers_spot'] = spot

    # Display Results if they exist in session state
    if 'qers_estimate' in st.session_state:
        estimate = st.session_state['qers_estimate']
        breakdown_df = st.session_state['qers_breakdown']
        analysis_spot = st.session_state['qers_spot']
        
        st.success("Ensemble analysis complete!")
        
        # Key Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("P(5% Drop)", f"{estimate.prob_5pct_drop:.1%}")
        m2.metric("P(10% Drop)", f"{estimate.prob_10pct_drop:.1%}")
        m3.metric("P(20% Drop)", f"{estimate.prob_20pct_drop:.1%}")
        m4.metric("Ensemble Confidence", f"{estimate.confidence:.0%}")
        
        # Model Breakdown
        st.markdown("### 📊 Individual Model Contributions")
        st.dataframe(breakdown_df.style.format({
            'Weight': '{:.0%}',
            'P(5% Drop)': '{:.1%}',
            'P(10% Drop)': '{:.1%}',
            'P(20% Drop)': '{:.1%}',
            'Confidence': '{:.0%}'
        }), width='stretch')
        
        # Scenario Analysis (Now outside the button block)
        st.markdown("### 🎯 Scenario Analysis")
        sc_col1, sc_col2 = st.columns([1, 3])
        with sc_col1:
            sc_strike = st.number_input("Strike", value=float(round(analysis_spot * 0.95, 0)), step=5.0, key="sc_strike")
            sc_premium = st.number_input("Option Premium Paid", value=5.0, step=0.5, key="sc_premium")
        
        # Calculate payouts based on the estimate in session state
        scenarios = [
            ("No Drop (0%)", analysis_spot, 1 - estimate.prob_5pct_drop),
            ("5% Drop", analysis_spot * 0.95, estimate.prob_5pct_drop - estimate.prob_10pct_drop),
            ("10% Drop", analysis_spot * 0.90, estimate.prob_10pct_drop - estimate.prob_20pct_drop),
            ("20% Drop", analysis_spot * 0.80, estimate.prob_20pct_drop),
        ]
        
        scenario_results = []
        for name, sc_spot, prob in scenarios:
            payout = max(0, sc_strike - sc_spot)  # Put payout
            profit = payout - sc_premium
            ev_contrib = profit * max(0, prob)
            scenario_results.append({
                'Scenario': name,
                'Spot Price': f"${sc_spot:.2f}",
                'Probability': prob,
                'Payout': f"${payout:.2f}",
                'Profit/Loss': f"${profit:.2f}",
                'EV Contribution': f"${ev_contrib:.2f}"
            })
        
        sc_df = pd.DataFrame(scenario_results)
        with sc_col2:
            st.dataframe(sc_df.style.format({'Probability': '{:.1%}'}), width='stretch')
        
        total_ev = sum([float(r['EV Contribution'].replace('$', '')) for r in scenario_results])
        if total_ev > 0:
            st.success(f"**Expected Value**: ${total_ev:.2f} (Positive EV trade)")
        else:
            st.warning(f"**Expected Value**: ${total_ev:.2f} (Negative EV trade)")
