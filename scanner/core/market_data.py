import time

import numpy as np
import pandas as pd
import yfinance as yf


def download_prices(tickers, period="2y", batch_size=50):
    """Download price history in small batches with one retry per batch."""
    tickers = list(dict.fromkeys(
        ticker for ticker in tickers
        if isinstance(ticker, str) and ticker.strip()
    ))
    if not tickers:
        return pd.DataFrame()

    batches = []
    failed = []

    for start in range(0, len(tickers), batch_size):
        batch = tickers[start:start + batch_size]
        result = None

        for attempt in range(2):
            try:
                candidate = yf.download(
                    tickers=batch,
                    period=period,
                    interval="1d",
                    auto_adjust=True,
                    progress=False,
                    group_by="ticker",
                    threads=False,
                    timeout=30,
                )
                if candidate is not None and not candidate.empty:
                    result = candidate
                    break
            except Exception as exc:
                print(
                    f"Download batch {start + 1}-{start + len(batch)}, "
                    f"attempt {attempt + 1}: {exc}"
                )
            if attempt == 0:
                time.sleep(2)

        if result is None or result.empty:
            failed.extend(batch)
            print(f"WARNING: price download failed for batch starting at {start + 1}.")
            continue

        if not isinstance(result.columns, pd.MultiIndex):
            if len(batch) == 1:
                result = result.copy()
                result.columns = pd.MultiIndex.from_product([[batch[0]], result.columns])
            else:
                failed.extend(batch)
                print("WARNING: unexpected flat columns; skipped batch.")
                continue
        else:
            level0 = set(map(str, result.columns.get_level_values(0)))
            level1 = set(map(str, result.columns.get_level_values(1)))
            batch_set = set(batch)
            if level1.intersection(batch_set) and not level0.intersection(batch_set):
                result = result.swaplevel(0, 1, axis=1).sort_index(axis=1)

        batches.append(result)
        print(f"Downloaded batch {start + 1}-{start + len(batch)} of {len(tickers)} tickers.")
        time.sleep(0.25)

    if not batches:
        print("ERROR: no price batches downloaded.")
        return pd.DataFrame()

    combined = pd.concat(batches, axis=1)
    if isinstance(combined.columns, pd.MultiIndex):
        combined = combined.loc[:, ~combined.columns.duplicated()]
        count = len(set(map(str, combined.columns.get_level_values(0))))
    else:
        count = 1

    print(f"Price data available for approximately {count} tickers.")
    if failed:
        print(f"WARNING: {len(failed)} ticker(s) failed; examples: {', '.join(failed[:15])}")
    return combined


def series_for(data, ticker, field="Close"):
    if data is None or data.empty:
        return pd.Series(dtype=float)

    if isinstance(data.columns, pd.MultiIndex):
        level0 = data.columns.get_level_values(0)
        level1 = data.columns.get_level_values(1)

        if ticker in level0:
            block = data[ticker]
            if field in block.columns:
                return pd.to_numeric(block[field], errors="coerce").dropna()

        if ticker in level1:
            try:
                return pd.to_numeric(data[field][ticker], errors="coerce").dropna()
            except (KeyError, TypeError):
                return pd.Series(dtype=float)

    if field in data.columns:
        return pd.to_numeric(data[field], errors="coerce").dropna()
    return pd.Series(dtype=float)


def indicators(df):
    x = df.copy().dropna()
    if len(x) < 220:
        return None

    close = x["Close"]
    high = x["High"]
    low = x["Low"]
    volume = x["Volume"]

    x["sma20"] = close.rolling(20).mean()
    x["sma50"] = close.rolling(50).mean()
    x["sma200"] = close.rolling(200).mean()
    x["vol20"] = volume.rolling(20).mean()

    # Wilder RSI-14, calculated only from current and prior daily closes.
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    average_gain = gains.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    average_loss = losses.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    x["rsi14"] = 100 - (100 / (1 + relative_strength))
    x.loc[(average_loss == 0) & (average_gain > 0), "rsi14"] = 100.0
    x.loc[(average_loss == 0) & (average_gain == 0), "rsi14"] = 50.0
    x["rsi14_prev"] = x["rsi14"].shift(1)
    x["rsi14_change"] = x["rsi14"] - x["rsi14_prev"]

    true_range = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    x["atr14"] = true_range.rolling(14).mean()

    x["ret1m"] = close.pct_change(21)
    x["ret3m"] = close.pct_change(63)
    x["ret6m"] = close.pct_change(126)
    x["ret12m"] = close.pct_change(252)
    x["vol6m"] = close.pct_change().rolling(126).std() * np.sqrt(252)

    x["high20"] = high.rolling(20).max().shift(1)
    x["high20_prev"] = x["high20"].shift(1)
    x["close_prev"] = close.shift(1)
    candle_range = (high - low).replace(0, np.nan)
    x["close_position"] = ((close - low) / candle_range).clip(0, 1)
    x["high52"] = high.rolling(252).max()
    x["dist52"] = (x["high52"] - close) / x["high52"]
    x["dist20res"] = (x["high20"] - close) / x["high20"]
    x["extension20_pct"] = (close / x["sma20"]) - 1.0
    x["extension50_pct"] = (close / x["sma50"]) - 1.0
    x["breakout_extension_pct"] = ((close / x["high20"]) - 1.0).clip(lower=0)
    x["atr_pct"] = x["atr14"] / close
    x["atr_pct_20ago"] = x["atr_pct"].shift(20)
    x["vol20_prev"] = x["vol20"].shift(20)
    x["vol5"] = volume.rolling(5).mean()
    x["volume_dryup_ratio"] = x["vol5"] / x["vol20"].replace(0, np.nan)
    up_volume = volume.where(close > close.shift(), 0.0).rolling(20).sum()
    down_volume = volume.where(close < close.shift(), 0.0).rolling(20).sum()
    x["up_down_volume_ratio"] = up_volume / down_volume.replace(0, np.nan)
    x["atr_contraction_ratio"] = x["atr_pct"] / x["atr_pct_20ago"].replace(0, np.nan)

    # Liquidity and compact-base measurements used by the quality filters.
    x["avg_traded_value_20d"] = (close * volume).rolling(20).mean()
    x["range10_pct"] = (
        high.rolling(10).max() - low.rolling(10).min()
    ) / close
    x["range20_pct"] = (
        high.rolling(20).max() - low.rolling(20).min()
    ) / close
    return x


def latest_metrics(x):
    row = x.iloc[-1]
    return {
        "price": float(row["Close"]),
        "sma20": float(row["sma20"]),
        "sma50": float(row["sma50"]),
        "sma200": float(row["sma200"]),
        "rsi14": float(row["rsi14"]) if pd.notna(row["rsi14"]) else np.nan,
        "rsi14_prev": float(row["rsi14_prev"]) if pd.notna(row["rsi14_prev"]) else np.nan,
        "rsi14_change": float(row["rsi14_change"]) if pd.notna(row["rsi14_change"]) else np.nan,
        "extension20_pct": float(row["extension20_pct"]) if pd.notna(row["extension20_pct"]) else np.nan,
        "extension50_pct": float(row["extension50_pct"]) if pd.notna(row["extension50_pct"]) else np.nan,
        "breakout_extension_pct": float(row["breakout_extension_pct"]) if pd.notna(row["breakout_extension_pct"]) else np.nan,
        "volume": float(row["Volume"]),
        "vol20": float(row["vol20"]),
        "vol20_prev": (
            float(row["vol20_prev"])
            if pd.notna(row["vol20_prev"])
            else float(row["vol20"])
        ),
        "atr_pct": float(row["atr_pct"]),
        "atr_pct_20ago": (
            float(row["atr_pct_20ago"])
            if pd.notna(row["atr_pct_20ago"])
            else float(row["atr_pct"])
        ),
        "ret1m": float(row["ret1m"]),
        "ret3m": float(row["ret3m"]),
        "ret6m": float(row["ret6m"]),
        "ret12m": float(row["ret12m"]),
        "vol6m": float(row["vol6m"]),
        "dist52": float(row["dist52"]),
        "dist20res": float(row["dist20res"]),
        "high20": float(row["high20"]),
        "high20_prev": float(row["high20_prev"]) if pd.notna(row["high20_prev"]) else np.nan,
        "close_prev": float(row["close_prev"]) if pd.notna(row["close_prev"]) else np.nan,
        "close_position": float(row["close_position"]) if pd.notna(row["close_position"]) else np.nan,
        "avg_traded_value_20d": (
            float(row["avg_traded_value_20d"])
            if pd.notna(row["avg_traded_value_20d"])
            else 0.0
        ),
        "range10_pct": (
            float(row["range10_pct"])
            if pd.notna(row["range10_pct"])
            else np.nan
        ),
        "range20_pct": (
            float(row["range20_pct"])
            if pd.notna(row["range20_pct"])
            else np.nan
        ),
        "volume_dryup_ratio": (
            float(row["volume_dryup_ratio"])
            if pd.notna(row["volume_dryup_ratio"])
            else np.nan
        ),
        "up_down_volume_ratio": (
            float(row["up_down_volume_ratio"])
            if pd.notna(row["up_down_volume_ratio"])
            else np.nan
        ),
        "atr_contraction_ratio": (
            float(row["atr_contraction_ratio"])
            if pd.notna(row["atr_contraction_ratio"])
            else np.nan
        ),
    }
