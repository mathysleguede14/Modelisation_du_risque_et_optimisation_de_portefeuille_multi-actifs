import yfinance as yf


def download_data(tickers, start, end):
    print(f"Téléchargement en cours pour {tickers}")
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]

    if df.empty:
        raise ValueError(f"Aucune donnée téléchargée pour {tickers}")

    return df


