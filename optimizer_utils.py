import yfinance as yf
import pandas as pd
import numpy as np
import scipy.optimize as sco
import plotly.graph_objects as go
import plotly.express as px
from textblob import TextBlob

def fetch_data(tickers, start_date, end_date):
    """
    Fetches historical adjusted close prices from Yahoo Finance.
    Provides robust extraction fallback for different yfinance return formats.
    """
    data = yf.download(tickers, start=start_date, end=end_date)
    
    # Safely extract Adjusted Close, fallback to Close
    try:
        data = data['Adj Close']
    except KeyError:
        data = data['Close']
        
    # If only one ticker, it returns a Series. Convert to DataFrame
    if isinstance(data, pd.Series):
        data = data.to_frame(name=tickers[0])
    
    # Drop rows with NAs
    data = data.dropna(axis=1, how="all") # Drop completely empty columns
    data = data.fillna(method="ffill").dropna() # Forward fill then drop remaining NAs
    return data

def calculate_metrics(prices, periods_per_year=252):
    """
    Calculates annualized expected returns and covariance matrix.
    """
    returns = prices.pct_change().dropna()
    mean_returns = returns.mean() * periods_per_year
    cov_matrix = returns.cov() * periods_per_year
    return mean_returns, cov_matrix

def portfolio_performance(weights, mean_returns, cov_matrix):
    """
    Returns annualized portfolio return and standard deviation (risk) given weights.
    """
    returns = np.sum(mean_returns * weights)
    std_dev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return returns, std_dev

def minimize_volatility(mean_returns, cov_matrix, bounds, esg_scores=None, min_esg=None):
    """
    Finds the optimal weights for minimum variance portfolio.
    """
    num_assets = len(mean_returns)
    args = (mean_returns, cov_matrix)
    
    def portfolio_volatility(weights, mean_returns, cov_matrix):
        return portfolio_performance(weights, mean_returns, cov_matrix)[1]

    constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
    
    if esg_scores is not None and min_esg is not None:
        esg_arr = np.array(esg_scores)
        constraints.append({'type': 'ineq', 'fun': lambda x: np.sum(x * esg_arr) - min_esg})
        
    initial_guess = num_assets * [1. / num_assets,]
    
    result = sco.minimize(portfolio_volatility, initial_guess, args=args,
                          method='SLSQP', bounds=bounds, constraints=constraints)
    return result

def maximize_sharpe(mean_returns, cov_matrix, risk_free_rate=0.02, bounds=None, esg_scores=None, min_esg=None):
    """
    Finds the optimal weights for maximum Sharpe Ratio portfolio.
    Minimize the negative Sharpe ratio.
    """
    num_assets = len(mean_returns)
    args = (mean_returns, cov_matrix, risk_free_rate)
    
    def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
        p_ret, p_std = portfolio_performance(weights, mean_returns, cov_matrix)
        return -(p_ret - risk_free_rate) / p_std

    constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
    
    if esg_scores is not None and min_esg is not None:
        esg_arr = np.array(esg_scores)
        constraints.append({'type': 'ineq', 'fun': lambda x: np.sum(x * esg_arr) - min_esg})
        
    initial_guess = num_assets * [1. / num_assets,]
    
    result = sco.minimize(neg_sharpe_ratio, initial_guess, args=args,
                          method='SLSQP', bounds=bounds, constraints=constraints)
    return result

def target_return_portfolio(mean_returns, cov_matrix, target_return, bounds, esg_scores=None, min_esg=None):
    """
    Finds the minimum variance portfolio given a specific target return.
    """
    num_assets = len(mean_returns)
    args = (mean_returns, cov_matrix)
    
    def portfolio_volatility(weights, mean_returns, cov_matrix):
        return portfolio_performance(weights, mean_returns, cov_matrix)[1]

    constraints = [
        {'type': 'eq', 'fun': lambda x: portfolio_performance(x, mean_returns, cov_matrix)[0] - target_return},
        {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
    ]
    
    if esg_scores is not None and min_esg is not None:
        esg_arr = np.array(esg_scores)
        constraints.append({'type': 'ineq', 'fun': lambda x: np.sum(x * esg_arr) - min_esg})
        
    initial_guess = num_assets * [1. / num_assets,]
    
    result = sco.minimize(portfolio_volatility, initial_guess, args=args,
                          method='SLSQP', bounds=bounds, constraints=constraints)
    return result

def generate_random_portfolios(mean_returns, cov_matrix, num_portfolios, bounds):
    """
    Generates random portfolios for scatter plotting. Includes basic no-shorting logic if bound is 0 to 1.
    """
    num_assets = len(mean_returns)
    results = np.zeros((3, num_portfolios)) # Ret, Vol, Sharpe
    weights_record = []
    
    # We ignore absolute bounds constraint here for simple random scatter,
    # except ensuring no shorting if lower bound is 0
    allow_short = True if bounds[0][0] and bounds[0][0] < 0 else False
    
    for i in range(num_portfolios):
        if allow_short:
            weights = np.random.randn(num_assets)
        else:
            weights = np.random.random(num_assets)
            
        weights /= np.sum(weights)
        weights_record.append(weights)
        
        p_ret, p_std = portfolio_performance(weights, mean_returns, cov_matrix)
        results[0,i] = p_ret
        results[1,i] = p_std
        results[2,i] = (p_ret - 0.02) / p_std # Assumed RF = 0.02
        
    return results, weights_record

def generate_efficient_frontier(mean_returns, cov_matrix, bounds):
    """
    Generates the optimal efficient frontier curve mathematically.
    """
    returns = []
    vols = []
    
    # Define a range of target returns (from min return to max return from assets)
    min_ret = mean_returns.min()
    max_ret = mean_returns.max()
    
    # Only calculate if min != max
    if min_ret < max_ret:
        target_returns = np.linspace(min_ret, max_ret, 50)
        
        for tr in target_returns:
            res = target_return_portfolio(mean_returns, cov_matrix, tr, bounds)
            if res.success:
                returns.append(tr)
                # Ensure we capture standard deviation
                vols.append(portfolio_performance(res.x, mean_returns, cov_matrix)[1])
                
    return vols, returns

def plot_efficient_frontier(mean_returns, cov_matrix, bounds, optimal_ret=None, optimal_vol=None, optimal_label=None):
    """
    Creates a Plotly figure of the Efficient Frontier, random portfolios, and highlights the chosen optimal portfolio.
    """
    # 1. Random portfolios
    rand_res, _ = generate_random_portfolios(mean_returns, cov_matrix, 2000, bounds)
    
    # 2. Efficient Frontier Curve
    ef_vols, ef_rets = generate_efficient_frontier(mean_returns, cov_matrix, bounds)
    
    fig = go.Figure()
    
    # Scatter of random portfolios
    fig.add_trace(go.Scatter(
        x=rand_res[1,:],
        y=rand_res[0,:],
        mode='markers',
        marker=dict(
            size=5,
            color=rand_res[2,:], # Color by Sharpe Ratio
            colorscale='GnBu_r', # Blue to Green colorscale
            showscale=True,
            colorbar=dict(title='Sharpe Ratio')
        ),
        name='Random Portfolios',
        hoverinfo='none' # Reduce clutter
    ))
    
    # Efficient Frontier Line
    if ef_vols and ef_rets:
        fig.add_trace(go.Scatter(
            x=ef_vols,
            y=ef_rets,
            mode='lines',
            line=dict(color='lightgreen', width=3, dash='dash'),
            name='Efficient Frontier'
        ))
        
    # Highlight Optimal Portfolio
    if optimal_ret is not None and optimal_vol is not None:
        fig.add_trace(go.Scatter(
            x=[optimal_vol],
            y=[optimal_ret],
            mode='markers',
            marker=dict(color='cyan', size=15, symbol='star', line=dict(color='black', width=1)),
            name=f'Optimal ({optimal_label})'
        ))
        
    fig.update_layout(
        title='Portfolio Optimization: Efficient Frontier',
        xaxis_title='Expected Risk (Annualized Volatility)',
        yaxis_title='Expected Annual Return',
        template='plotly_dark'
    )
    
    return fig

def plot_correlation_matrix(prices):
    """
    Plots a heatmap of the correlation matrix of daily returns.
    """
    returns = prices.pct_change().dropna()
    corr = returns.corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.index,
        colorscale='GnBu_r', # Consistent aesthetic
        zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        hoverinfo="z+x+y"
    ))
    
    fig.update_layout(
        title='Asset Correlation Matrix',
        template='plotly_dark',
        height=500
    )
    return fig

def plot_cumulative_returns(prices):
    """
    Plots the normalized cumulative returns of each asset (base 100).
    """
    normalized = (prices / prices.iloc[0]) * 100
    
    fig = go.Figure()
    for col in normalized.columns:
        fig.add_trace(go.Scatter(
            x=normalized.index,
            y=normalized[col],
            mode='lines',
            name=col
        ))
        
    fig.update_layout(
        title='Normalized Cumulative Returns ($100 Base)',
        xaxis_title='Date',
        yaxis_title='Value ($)',
        template='plotly_dark',
        height=500
    )
    return fig

def plot_optimal_pie_chart(tickers, weights):
    """
    Plots a donut chart of the optimal non-zero weights.
    """
    # Filter out virtually zero weights natively for the plot
    filtered_data = [(t, w) for t, w in zip(tickers, weights) if w > 1e-4]
    if not filtered_data:
        return go.Figure() # Empty fallback
        
    filt_tickers, filt_weights = zip(*filtered_data)
    
    fig = go.Figure(data=[go.Pie(
        labels=filt_tickers,
        values=filt_weights,
        hole=.4,
        marker=dict(colors=px.colors.sequential.GnBu_r)
    )])
    
    fig.update_layout(
        title='Optimal Allocation (%)',
        template='plotly_dark',
        showlegend=True,
        height=400
    )
    return fig

def plot_monte_carlo_scatter(mean_returns, cov_matrix, bounds, optimal_ret=None, optimal_vol=None, optimal_label=None):
    """Plots a focused scatter of simulated portfolios and overlays the optimal."""
    rand_res, _ = generate_random_portfolios(mean_returns, cov_matrix, 2000, bounds)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rand_res[1,:], y=rand_res[0,:], mode='markers',
        marker=dict(size=5, color=rand_res[2,:], colorscale='GnBu_r', showscale=True, colorbar=dict(title='Sharpe Ratio')),
        name='Simulations', hoverinfo='none'
    ))
    if optimal_ret is not None and optimal_vol is not None:
        fig.add_trace(go.Scatter(
            x=[optimal_vol], y=[optimal_ret], mode='markers',
            marker=dict(color='cyan', size=15, symbol='star', line=dict(color='black', width=1)),
            name=f'Optimal ({optimal_label})'
        ))
    fig.update_layout(title='Monte Carlo Simulations', xaxis_title='Expected Risk', yaxis_title='Expected Return', template='plotly_dark')
    return fig

def fetch_auxiliary_data(tickers):
    """Fetches Sector and ESG sustainability data."""
    sectors = {}
    esg_scores = {}
    for t in tickers:
        sectors[t] = 'Unknown'
        esg_scores[t] = 50.0
        try:
            stock = yf.Ticker(t)
            info = stock.info
            sectors[t] = info.get('sector', info.get('industry', 'Unknown'))
            if hasattr(stock, 'sustainability') and stock.sustainability is not None and not stock.sustainability.empty:
                if 'totalEsg' in stock.sustainability.index:
                    val = stock.sustainability.loc['totalEsg']
                    if isinstance(val, pd.Series):
                        esg_scores[t] = float(val.values[0])
                    elif isinstance(val, pd.DataFrame):
                        esg_scores[t] = float(val.iloc[0,0])
                    else:
                        esg_scores[t] = float(val)
        except Exception:
            pass
    return sectors, esg_scores

def fetch_benchmark_data(ticker, start_date, end_date):
    return fetch_data([ticker], start_date, end_date)

def plot_esg_breakdown(tickers, weights, esg_scores):
    filt_data = [(t, w) for t, w in zip(tickers, weights) if w > 1e-4]
    if not filt_data: return go.Figure()
    f_ticks, f_weights = zip(*filt_data)
    f_esg = [esg_scores[t] for t in f_ticks]
    fig = go.Figure(go.Bar(x=f_esg, y=f_ticks, orientation='h', marker=dict(color=f_esg, colorscale='GnBu_r')))
    fig.update_layout(title='Asset-Level ESG Scores', xaxis_title='ESG Score', yaxis_title='Asset', template='plotly_dark')
    return fig

def plot_sector_treemap(tickers, weights, sectors):
    filt_data = [(t, w) for t, w in zip(tickers, weights) if w > 1e-4]
    if not filt_data: return go.Figure()
    f_ticks, f_weights = zip(*filt_data)
    f_sectors = [sectors[t] for t in f_ticks]
    labels = ['Portfolio'] + list(set(f_sectors)) + list(f_ticks)
    parents = [''] + ['Portfolio']*len(set(f_sectors)) + f_sectors
    values = [sum(f_weights)] # Root
    for s in set(f_sectors):
        values.append(sum(w for t, w in zip(f_ticks, f_weights) if sectors[t] == s))
    values.extend(f_weights)
    fig = go.Figure(go.Treemap(labels=labels, parents=parents, values=values, branchvalues='total', marker=dict(colorscale='GnBu_r')))
    fig.update_layout(title='Sector Allocation', template='plotly_dark')
    return fig

def calculate_benchmark_metrics(port_returns, bench_returns):
    cov = np.cov(port_returns, bench_returns)[0,1]
    var = np.var(bench_returns)
    beta = cov / var if var != 0 else 1.0
    tracking_err = np.std(port_returns - bench_returns) * np.sqrt(252)
    return beta, tracking_err

def plot_benchmark_comparison(prices, optimal_weights, bench_prices):
    port_ret = prices.pct_change().dropna().dot(optimal_weights)
    bench_ret = bench_prices.pct_change().dropna()
    combined = pd.DataFrame({'Portfolio': port_ret, 'Benchmark': bench_ret.squeeze()}).dropna()
    cum_port = (1 + combined['Portfolio']).cumprod() * 100
    cum_bench = (1 + combined['Benchmark']).cumprod() * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cum_port.index, y=cum_port, mode='lines', name='Optimized Portfolio', line=dict(color='cyan')))
    fig.add_trace(go.Scatter(x=cum_bench.index, y=cum_bench, mode='lines', name='Benchmark', line=dict(color='gray', dash='dash')))
    fig.update_layout(title='Portfolio vs. Benchmark Growth', xaxis_title='Date', yaxis_title='Value ($100 Base)', template='plotly_dark')
    beta, te = calculate_benchmark_metrics(combined['Portfolio'], combined['Benchmark'])
    return fig, beta, te

def analyze_text_sentiment(text):
    """ Returns a polarity score from -1.0 to 1.0 """
    try:
        if not text or len(text.strip()) == 0:
            return 0.0
        blob = TextBlob(text)
        return float(blob.sentiment.polarity)
    except Exception:
        return 0.0

def maximize_utility(mean_returns, cov_matrix, risk_aversion, bounds, esg_scores=None, min_esg=None):
    """
    Maximizes Utility = Expected Return - (0.5 * Risk_Aversion * Portfolio_Variance)
    """
    num_assets = len(mean_returns)
    args = (mean_returns, cov_matrix, risk_aversion)
    
    def neg_utility(weights, mean_returns, cov_matrix, risk_aversion):
        p_ret, p_std = portfolio_performance(weights, mean_returns, cov_matrix)
        p_var = p_std ** 2
        return -(p_ret - (0.5 * risk_aversion * p_var))

    constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
    
    if esg_scores is not None and min_esg is not None:
        esg_arr = np.array(esg_scores)
        constraints.append({'type': 'ineq', 'fun': lambda x: np.sum(x * esg_arr) - min_esg})
        
    initial_guess = num_assets * [1. / num_assets,]
    
    result = sco.minimize(neg_utility, initial_guess, args=args,
                          method='SLSQP', bounds=bounds, constraints=constraints)
    return result
