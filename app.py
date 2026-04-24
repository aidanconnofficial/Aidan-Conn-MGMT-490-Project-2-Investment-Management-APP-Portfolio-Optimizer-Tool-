import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
import optimizer_utils as opt

# Configuration and UI Setup
st.set_page_config(page_title="Portfolio Optimizer", layout="wide")

st.title("📈 AIDAN CONN'S PORTFOLIO OPTIMIZER COMPLETE TOOL")
st.markdown("A Modern Portfolio Theory (MPT) optimization engine based on the DRIVER methodology.")

# --- SIDEBAR inputs ---
st.sidebar.header("1. Core Inputs")
default_tickers = "AAPL, MSFT, GOOG, TSLA, AMZN"
ticker_input = st.sidebar.text_input("Enter 5-15 Tickers (comma separated):", default_tickers)

st.sidebar.header("2. Data Range")
default_start = datetime.today() - timedelta(days=5*365)
start_date = st.sidebar.date_input("Start Date", default_start)
end_date = st.sidebar.date_input("End Date", datetime.today())

st.sidebar.header("3. Optimization Objective")
objective = st.sidebar.selectbox("Select Strategy:", 
                                 ["Maximum Sharpe Ratio", "Minimum Variance", "Target Return", "Maximize Utility (Risk Tolerance)"])

if objective == "Target Return":
    target_return = st.sidebar.number_input("Target Annual Return (e.g. 0.15 for 15%)", value=0.15, step=0.01)
else:
    target_return = None

if objective == "Maximize Utility (Risk Tolerance)":
    risk_aversion = st.sidebar.slider("Risk Aversion Score (1 = Low Risk Penalty, 10 = High Risk Penalty)", 1, 10, 5)
else:
    risk_aversion = None

st.sidebar.header("4. Constraints")
st.sidebar.markdown("Define Individual Min and Max Weights (%)")

parsed_tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
default_bounds_df = pd.DataFrame({
    "Ticker": parsed_tickers,
    "Min Weight (%)": [0.0]*len(parsed_tickers),
    "Max Weight (%)": [100.0]*len(parsed_tickers)
})
edited_bounds_df = st.sidebar.data_editor(default_bounds_df, hide_index=True, use_container_width=True)

st.sidebar.header("5. Extra Credit Modules")
apply_esg_tilt = st.sidebar.checkbox("Apply ESG Tilt (Minimum Constraint)", value=False)
min_esg_score = st.sidebar.slider("Minimum Portfolio ESG Score", min_value=10, max_value=90, value=50, step=5) if apply_esg_tilt else None
benchmark_selection = st.sidebar.selectbox("Benchmark Comparison:", ["SPY", "QQQ", "DIA"])

run_optimization = st.sidebar.button("Run Optimization", type="primary", use_container_width=True)

# State management to prevent UI clearing when interacting with widgets inside Tabs
if run_optimization:
    st.session_state['optimized'] = True

# --- MAIN DASHBOARD ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Portfolio Optimizer", "Monte Carlo", "ESG Integration", "Sector Heatmap", "Benchmark", "Sentiment"
])

if st.session_state.get('optimized', False):
    tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
    if len(tickers) < 2:
        st.error("Please enter at least 2 tickers to optimize a portfolio.")
    else:
        with st.spinner("Fetching historical data from Yahoo Finance..."):
            try:
                prices = opt.fetch_data(tickers, start_date, end_date)
                valid_tickers = prices.columns.tolist()
                
                if len(valid_tickers) < 2:
                    st.error("Not enough valid data downloaded for the chosen tickers and date range.")
                    st.stop()
                    
                with st.spinner("Fetching Sector, ESG, and Benchmark APIs..."):
                    sectors, esg_scores = opt.fetch_auxiliary_data(valid_tickers)
                    bench_prices = opt.fetch_benchmark_data(benchmark_selection, start_date, end_date)
                
                mean_returns, cov_matrix = opt.calculate_metrics(prices)
                
                total_min = edited_bounds_df['Min Weight (%)'].sum()
                total_max = edited_bounds_df['Max Weight (%)'].sum()
                
                if total_min > 100.0:
                    st.error(f"Optimization impossible: Sum of minimum weights ({total_min}%) exceeds 100%. Please adjust constraints.")
                    st.stop()
                if total_max < 100.0:
                    st.error(f"Optimization impossible: Sum of maximum weights ({total_max}%) is less than 100%. Please adjust constraints.")
                    st.stop()
                    
                asset_bounds = []
                for ticker in valid_tickers:
                    row = edited_bounds_df[edited_bounds_df['Ticker'] == ticker]
                    if not row.empty:
                        t_min = row['Min Weight (%)'].values[0] / 100.0
                        t_max = row['Max Weight (%)'].values[0] / 100.0
                        asset_bounds.append((t_min, t_max))
                    else:
                        asset_bounds.append((0.0, 1.0))
                asset_bounds = tuple(asset_bounds)
                
                esg_vals = [esg_scores[t] for t in valid_tickers] if apply_esg_tilt else None
                esg_min = min_esg_score if apply_esg_tilt else None
                
                # BASE OPTIMIZATION
                result = None
                with st.spinner("Running Base SLSQP Math..."):
                    if objective == "Maximum Sharpe Ratio":
                        result = opt.maximize_sharpe(mean_returns, cov_matrix, bounds=asset_bounds, esg_scores=esg_vals, min_esg=esg_min)
                    elif objective == "Minimum Variance":
                        result = opt.minimize_volatility(mean_returns, cov_matrix, bounds=asset_bounds, esg_scores=esg_vals, min_esg=esg_min)
                    elif objective == "Target Return":
                        result = opt.target_return_portfolio(mean_returns, cov_matrix, target_return, bounds=asset_bounds, esg_scores=esg_vals, min_esg=esg_min)
                    elif objective == "Maximize Utility (Risk Tolerance)":
                        result = opt.maximize_utility(mean_returns, cov_matrix, risk_aversion, bounds=asset_bounds, esg_scores=esg_vals, min_esg=esg_min)
                
                if not result or not result.success:
                    st.error(f"Optimization failed. This often happens if constraints (Target Returns or ESG Minimums) are mathematically unreachable. Reason: {result.message if result else 'Unknown'}")
                else:
                    base_weights = result.x
                    base_ret, base_vol = opt.portfolio_performance(base_weights, mean_returns, cov_matrix)
                    base_sharpe = (base_ret - 0.02) / base_vol
                    
                    
                    # --- TAB 1: PORTFOLIO OPTIMIZER ---
                    with tab1:
                        st.success("Optimization Complete!")
                        col1, col2 = st.columns([1, 1])
                        with col1:
                            st.subheader("Key Expected Metrics")
                            st.metric("Expected Annual Return", f"{base_ret*100:.2f}%")
                            st.metric("Expected Annual Risk (Vol)", f"{base_vol*100:.2f}%")
                            st.metric("Sharpe Ratio (Rf=2%)", f"{base_sharpe:.2f}")
                            
                        with col2:
                            st.subheader("Optimal Weights Allocation")
                            weights_df = pd.DataFrame(data={'Asset': valid_tickers, 'Weight': base_weights})
                            weights_df['Weight'] = weights_df['Weight'].apply(lambda x: 0.0 if abs(x) < 1e-4 else x)
                            weights_df = weights_df[weights_df['Weight'] != 0.0]
                            weights_df['Weight (%)'] = (weights_df['Weight'] * 100).round(2)
                            
                            wcol1, wcol2 = st.columns([1, 1])
                            with wcol1:
                                st.dataframe(weights_df[['Asset', 'Weight (%)']].sort_values(by='Weight (%)', ascending=False), hide_index=True)
                            with wcol2:
                                st.plotly_chart(opt.plot_optimal_pie_chart(valid_tickers, base_weights), use_container_width=True)

                        st.divider()
                        st.subheader("Asset Analytics")
                        analytics_col1, analytics_col2 = st.columns(2)
                        with analytics_col1:
                            st.plotly_chart(opt.plot_cumulative_returns(prices), use_container_width=True)
                        with analytics_col2:
                            st.plotly_chart(opt.plot_correlation_matrix(prices), use_container_width=True)

                        st.divider()
                        st.subheader("Efficient Frontier Analysis")
                        with st.spinner("Plotting Efficient Frontier..."):
                            fig = opt.plot_efficient_frontier(mean_returns, cov_matrix, asset_bounds, optimal_ret=base_ret, optimal_vol=base_vol, optimal_label=objective)
                            st.plotly_chart(fig, use_container_width=True)

                        # --- EDUCATIONAL EXPLANATIONS (Rubric) ---
                        st.divider()
                        st.header("📚 Methodology & Insights")
                        exp_col1, exp_col2 = st.columns(2)
                        with exp_col1:
                            st.subheader("1. Setup & Objective")
                            st.info("**What optimization objective did you use?**\n\nThe app uses `scipy.optimize.minimize` to implement Modern Portfolio Theory. You can toggle between Maximizing Sharpe, Minimizing Variance, Targeting Specific Return, or Utility Tolerance.")
                        with exp_col2:
                            st.subheader("2. Constraints & Interpretation")
                            st.info("**How do constraints affect the optimal portfolio?**\n\nConstraints bound the math algorithms. Without them, math targets absurd leverage setups. With them, Sub-optimal returns become the necessary reality of Risk Mitigation.")
                    
                    # --- TAB 2: MONTE CARLO ---
                    with tab2:
                        st.subheader("Monte Carlo Simulation Analysis")
                        st.markdown("We generated 2000 random weight combinations to map the universe of sub-optimal portfolios inside your boundaries.")
                        fig_mc = opt.plot_monte_carlo_scatter(mean_returns, cov_matrix, asset_bounds, optimal_ret=base_ret, optimal_vol=base_vol, optimal_label=objective)
                        st.plotly_chart(fig_mc, use_container_width=True)
                        
                    # --- TAB 3: ESG INTEGRATION ---
                    with tab3:
                        st.subheader("ESG Sustainability Breakdown")
                        port_esg = sum([esg_scores[t]*w for t,w in zip(valid_tickers, base_weights)])
                        st.metric("Total Weighted Portfolio ESG Score", f"{port_esg:.1f}")
                        if apply_esg_tilt: 
                            st.info(f"Tilt Active: Forced Minimum >= {min_esg_score}")
                        st.plotly_chart(opt.plot_esg_breakdown(valid_tickers, base_weights, esg_scores), use_container_width=True)
                        
                    # --- TAB 4: SECTOR HEATMAP ---
                    with tab4:
                        st.subheader("Sector Allocation Treemap")
                        st.plotly_chart(opt.plot_sector_treemap(valid_tickers, base_weights, sectors), use_container_width=True)
                        
                    # --- TAB 5: BENCHMARK COMPARISON ---
                    with tab5:
                        st.subheader(f"Portfolio vs. {benchmark_selection} Benchmark")
                        fig_bench, beta, tracking_error = opt.plot_benchmark_comparison(prices, base_weights, bench_prices)
                        b_col1, b_col2 = st.columns(2)
                        b_col1.metric("Portfolio Beta", f"{beta:.2f}")
                        b_col2.metric("Tracking Error (Annualized)", f"{tracking_error*100:.2f}%")
                        st.plotly_chart(fig_bench, use_container_width=True)
                        
                    # --- TAB 6: SENTIMENT OVERLAY ---
                    with tab6:
                        st.subheader("NLP Sentiment Overlay Analysis")
                        st.info("Paste an analyst note to mathematically shift the Expected Returns array based on TextBlob NLP (Bullish/Bearish polarity). This isolates the alpha generation for a side-by-side comparison.")
                        
                        sentiment_text = st.text_area("Analyst Note / News Snippet:")
                        sentiment_impact = st.slider("Sentiment Impact Strength (%)", 0.0, 5.0, 2.0, 0.5) / 100.0
                        
                        if st.button("Run Text Analysis", type="primary"):
                            with st.spinner("Analyzing NLP Sentiment & Re-optimizing isolated portfolio..."):
                                polarity = opt.analyze_text_sentiment(sentiment_text)
                                adjusted_mean_returns = mean_returns + (polarity * sentiment_impact)
                                
                                adj_result = None
                                if objective == "Maximum Sharpe Ratio":
                                    adj_result = opt.maximize_sharpe(adjusted_mean_returns, cov_matrix, bounds=asset_bounds, esg_scores=esg_vals, min_esg=esg_min)
                                elif objective == "Minimum Variance":
                                    adj_result = opt.minimize_volatility(adjusted_mean_returns, cov_matrix, bounds=asset_bounds, esg_scores=esg_vals, min_esg=esg_min)
                                elif objective == "Target Return":
                                    adj_result = opt.target_return_portfolio(adjusted_mean_returns, cov_matrix, target_return, bounds=asset_bounds, esg_scores=esg_vals, min_esg=esg_min)
                                elif objective == "Maximize Utility (Risk Tolerance)":
                                    adj_result = opt.maximize_utility(adjusted_mean_returns, cov_matrix, risk_aversion, bounds=asset_bounds, esg_scores=esg_vals, min_esg=esg_min)
                                
                                if adj_result and adj_result.success:
                                    adj_weights = adj_result.x
                                    adj_ret, adj_vol = opt.portfolio_performance(adj_weights, adjusted_mean_returns, cov_matrix)
                                    adj_sharpe = (adj_ret - 0.02) / adj_vol
                                    
                                    st.markdown(f"**NLP Sentiment Polarity Score:** `{polarity:+.2f}` (Range: -1.0 Bearish to +1.0 Bullish)")
                                    
                                    s_col1, s_col2 = st.columns(2)
                                    with s_col1:
                                        st.success("Base Math Component")
                                        st.metric("Base Expected Return", f"{base_ret*100:.2f}%")
                                        st.metric("Base Sharpe Ratio", f"{base_sharpe:.2f}")
                                    
                                    with s_col2:
                                        if polarity > 0.05:
                                            st.info("Sentiment Adjusted Analytics (Bullish Tilt Applied)")
                                        elif polarity < -0.05:
                                            st.error("Sentiment Adjusted Analytics (Bearish Penalty Applied)")
                                        else:
                                            st.warning("Sentiment Adjusted Analytics (Neutral/Unmoved)")
                                            
                                        st.metric("Adjusted Expected Return", f"{adj_ret*100:.2f}%", delta=f"{(adj_ret - base_ret)*100:.2f}%")
                                        st.metric("Adjusted Sharpe Ratio", f"{adj_sharpe:.2f}", delta=f"{adj_sharpe - base_sharpe:.2f}")
                                else:
                                    st.warning("Sentiment adjustment failed to balance mathematically. The NLP modifier breached constraints.")

            except Exception as e:
                st.error(f"An error occurred during processing: {e}")
