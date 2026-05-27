import yfinance as yf
import pandas as pd

def get_stock_data(symbol):
    import time
    import random
    time.sleep(random.uniform(0.1, 0.3))
    try:
        df = yf.download(symbol, period="2y", progress=False, auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]
        if "Close" not in df.columns:
            return pd.DataFrame()
        df.dropna(inplace=True)
        return df
    except:
        return pd.DataFrame()

def get_stock_info(symbol):
    try:
        stock = yf.Ticker(symbol)
        info = stock.info
        return {
            "name": info.get("longName", symbol),
            "sector": info.get("sector"),
            "price": info.get("currentPrice"),
        }
    except:
        return {
            "name": symbol,
            "sector": "Unknown",
            "price": None
        }