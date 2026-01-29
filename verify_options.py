import yfinance as yf
import pandas as pd

def test_fetch_data():
    ticker_symbol = 'SPY'
    ticker = yf.Ticker(ticker_symbol)
    expirations = ticker.options
    
    if not expirations:
        print("FAIL: No expirations found")
        return False
    
    target_expiration = expirations[0]
    opt_chain = ticker.option_chain(target_expiration)
    puts = opt_chain.puts
    
    if puts.empty:
        print("FAIL: Put options dataframe is empty")
        return False
    
    current_price = ticker.fast_info['lastPrice']
    if current_price is None or current_price <= 0:
        print("FAIL: Could not fetch spot price")
        return False
    
    print(f"SUCCESS: Fetched {len(puts)} put options for {ticker_symbol} expiring {target_expiration}. Spot price: {current_price}")
    return True

if __name__ == "__main__":
    test_fetch_data()
