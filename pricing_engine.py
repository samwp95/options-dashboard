import numpy as np
from scipy.stats import norm

def black_scholes(S, K, T, r, sigma, option_type='call'):
    """
    Calculates Black-Scholes price and Greeks.
    S: spot price, K: strike price, T: time to maturity (years), 
    r: risk-free rate, sigma: volatility
    """
    if T <= 0:
        price = max(0, S - K) if option_type == 'call' else max(0, K - S)
        return {'price': price, 'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0, 'rho': 0}

    # Ensure sigma is positive
    sigma = max(sigma, 1e-6)

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
        theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) 
                 - r * K * np.exp(-r * T) * norm.cdf(d2))
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = -norm.cdf(-d1)
        theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) 
                 + r * K * np.exp(-r * T) * norm.cdf(-d2))
    
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100
    rho = (K * T * np.exp(-r * T) * (norm.cdf(d2) if option_type == 'call' else -norm.cdf(-d2))) / 100
    
    return {
        'price': float(price),
        'delta': float(delta),
        'gamma': float(gamma),
        'theta': float(theta / 365), # Daily theta
        'vega': float(vega),
        'rho': float(rho)
    }

def binomial_price(S, K, T, r, sigma, option_type='call', steps=100, american=True):
    """
    Calculates Option Price using Binomial Tree (CRR).
    Suitable for American options where early exercise is possible.
    """
    if T <= 0:
        return max(0, S - K) if option_type == 'call' else max(0, K - S)
    
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)
    df = np.exp(-r * dt)
    
    # Initialize asset prices at maturity
    S_tree = np.zeros(steps + 1)
    for j in range(steps + 1):
        S_tree[j] = S * (u**j) * (d**(steps-j))
        
    # Initialize option values at maturity
    if option_type == 'call':
        V = np.maximum(S_tree - K, 0)
    else:
        V = np.maximum(K - S_tree, 0)
        
    # Step back through the tree
    for i in range(steps - 1, -1, -1):
        for j in range(i + 1):
            V[j] = df * (p * V[j+1] + (1 - p) * V[j])
            if american:
                S_at_node = S * (u**j) * (d**(i-j))
                if option_type == 'call':
                    V[j] = max(V[j], S_at_node - K)
                else:
                    V[j] = max(V[j], K - S_at_node)
                    
    return float(V[0])

def calculate_volatility(prices, window=30):
    """Calculates annualized realized volatility (rolling by default)."""
    log_returns = np.log(prices / prices.shift(1))
    if window:
        vol = log_returns.rolling(window=window).std() * np.sqrt(252)
    else:
        vol = log_returns.std() * np.sqrt(252)
    return vol
