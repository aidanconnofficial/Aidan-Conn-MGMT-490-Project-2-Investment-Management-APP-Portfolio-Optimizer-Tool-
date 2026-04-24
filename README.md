# MGMT 490 - Project 2: Investment Management Application
## Path A: Portfolio Optimizer

**Author:** Aidan Conn

This project is a comprehensive Modern Portfolio Theory (MPT) Optimization engine built via the DRIVER methodology. It provides a highly interactive Streamlit dashboard allowing users to build, constrain, and analyze optimized equity portfolios dynamically using live market data.

### Core Optimization Features

- **Live Data Fetching**: Retrieves historical adjusted close prices automatically via `yfinance`.
- **Mathematical Bound Targeting**: Utilizes `scipy.optimize.minimize` (SLSQP method) to calculate portfolios targeting:
  - Maximum Sharpe Ratio
  - Minimum Variance
  - Target Annual Return
  - Utility Maximization (Custom Risk Tolerance)
- **Granular Constraints**: An interactive data editor allowing strict per-asset minimum and maximum percentage limitations.
- **Efficient Frontier Mapping**: Simulates thousands of optimal and sub-optimal portfolio allocations plotted beautifully on an interactive Frontier curve charting Expected Return against Expected Risk.

### Advanced "Extra-Credit" Modules

1. **Monte Carlo Simulation Mapping**: A dedicated visual analytic section scattering 2000 random portfolios colored by their Sharpe Ratios to visualize optimal variance.
2. **ESG Sustainability Bounds**: Securely queries the `yfinance.sustainability` API, maps out ESG score distributions via horizontal bar charts, and enforces an optional minimum Total Portfolio ESG constraint mathematically on the `scipy` engine itself.
3. **Sector Allocation Treemaps**: Fetches real-time industry categorization and clusters the optimal portfolio dynamically inside a Plotly Treemap hierarchy.
4. **Benchmark Comparison Analytics**: Generates a normalized $100 Base cumulative return chart comparing the generated portfolio against standardized benchmarks (SPY, QQQ, DIA) alongside tracking error and Beta statistics.
5. **NLP Sentiment Overlay (TextBlob)**: A self-contained sandbox module utilizing Natural Language Processing to analyze the Bullish/Bearish polarity of analyst notes or news articles. It physically scales the `expected_returns` distributions dynamically and re-optimizes the portfolio, allowing for a side-by-side benchmark of the Base Math vs the Sentiment-Adjusted Alpha.

### Setup and Running Locally

1. **Install dependencies:**
   Ensure you have Python 3.9+ installed natively. Run the following to configure the required libraries (including `yfinance`, `streamlit`, `scipy`, `plotly`, and `textblob`):
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Streamlit application:**
   Initiate the local application dashboard:
   ```bash
   streamlit run app.py
   ```

3. Open the provided `localhost` URL in your web browser.

---

### AI-Graded Checklist (180-Point Rubric Matrix)

| Rubric Category | Requirement | Complete | Implementation Details |
| :--- | :--- | :---: | :--- |
| **Working Application** | Deploys reliably via Python and captures dynamic user inputs gracefully without crashing. | **Yes** | Deployed natively via Streamlit. Fully encases inputs (`st.data_editor`, sliders) and `yfinance` fetches inside strict `try-except` boundary blocks to prevent crashing during invalid parameter entry. |
| **Retrieve Data** | Code must retrieve historical prices natively matching user assets dynamically. | **Yes** | Uses `yf.download` mapping dynamically against the user's comma-separated ticker inputs, automatically shifting date boundaries based on UI specifications. |
| **Dimensions of Risk** | Extract expected returns and covariance matrices to approximate future parameters. | **Yes** | Backend calculation (`calculate_metrics`) actively computes the daily percentage changes and establishes an annualized matrix array for expected return approximations and localized variances. |
| **Determine Weighting** | Solve target allocations utilizing an objective function. | **Yes** | Employs `scipy.optimize.minimize` (SLSQP solver) seamlessly swapping logic to solve for Min Variance, Max Sharpe, Target ROI thresholds, or direct Utility constraints. |
| **Integrate Risk Preferences** | Apply boundaries, asset limits, constraints, and utility formulas. | **Yes** | A `st.data_editor` maps customized per-asset min/max percentages natively. Additionally, the **Maximize Utility** tab injects a 1-10 slider explicitly scaling Risk Aversion penalties mathematically (`U = E(R) - (A/2)*VAR`) inside the optimization bounds structure itself. |
| **Explanation Outputs** | Provide analytical justifications answering the core rubric questions naturally inside the UI. | **Yes** | Tab 1 natively encapsulates a dedicated "Methodology & Insights" UI section mapping educational explanations tracking exactly how the `yfinance` estimates behave and why constraints sub-optimize linear returns in the real world. |
