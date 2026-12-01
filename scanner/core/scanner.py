from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from .universe import get_universe
from .market_data import (
    download_prices,
    series_for,
    indicators,
    latest_metrics,
)
from .fundamentals import get_fundamentals
from .scoring import (
    score_fundamentals,
    technical_scores,
)


OUTPUT_DIR = Path("output")


# =========================================================
# HELPERS
# =========================================================

def _safe_float(
    value,
    default=0.0
):

    try:

        if pd.isna(value):
            return default

        return float(value)

    except Exception:

        return default


# =========================================================
# NIFTY 6M BENCHMARK
# =========================================================

def get_nifty_6m_return():

    try:

        nifty = yf.download(
            "^NSEI",
            period="2y",
            interval="1d",
            auto_adjust=True,
            progress=False,
        )

        if isinstance(
            nifty.columns,
            pd.MultiIndex
        ):

            if "Close" in nifty.columns.get_level_values(0):

                close = (
                    nifty
                    .xs(
                        "Close",
                        axis=1,
                        level=0
                    )
                    .iloc[:, 0]
                )

            else:

                close = nifty.iloc[:, 0]

        else:

            if "Close" in nifty.columns:

                close = nifty["Close"]

            else:

                close = nifty.iloc[:, 0]


        close = (
            pd.to_numeric(
                close,
                errors="coerce"
            )
            .dropna()
        )


        if len(close) <= 126:

            return 0.0


        return float(
            close.pct_change(126).iloc[-1]
        )


    except Exception as error:

        print(
            "Nifty benchmark unavailable:",
            error
        )

        return 0.0


# =========================================================
# SECTOR STRENGTH
# =========================================================

def calculate_sector_scores(df):

    df = df.copy()


    if "sector" not in df.columns:

        df["sector"] = "Unknown"


    df["sector"] = (
        df["sector"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )


    for column in [
        "ret3m",
        "ret6m",
        "relative_strength",
    ]:

        if column not in df.columns:

            df[column] = 0.0


        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        ).fillna(0.0)


    stats = (

        df
        .groupby(
            "sector",
            dropna=False
        )
        .agg(

            sector_ret3m=(
                "ret3m",
                "mean"
            ),

            sector_ret6m=(
                "ret6m",
                "mean"
            ),

            sector_rs=(
                "relative_strength",
                "mean"
            ),

            sector_count=(
                "symbol",
                "count"
            )

        )
        .reset_index()

    )


    def percentile(series):

        series = pd.to_numeric(
            series,
            errors="coerce"
        )


        if series.notna().sum() <= 1:

            return pd.Series(
                50.0,
                index=series.index
            )


        return (

            series
            .rank(
                pct=True,
                method="average"
            )
            * 100

        ).fillna(50.0)


    stats["score_3m"] = percentile(
        stats["sector_ret3m"]
    )

    stats["score_6m"] = percentile(
        stats["sector_ret6m"]
    )

    stats["score_rs"] = percentile(
        stats["sector_rs"]
    )


    stats["sector_score"] = (

        stats["score_3m"] * 0.30

        + stats["score_6m"] * 0.40

        + stats["score_rs"] * 0.30

    )


    stats.loc[
        stats["sector_count"] < 2,
        "sector_score"
    ] = 50.0


    stats["sector_score"] = (
        stats["sector_score"]
        .fillna(50.0)
        .clip(0, 100)
    )


    return (

        df
        .drop(
            columns=["sector_score"],
            errors="ignore"
        )
        .merge(
            stats[
                [
                    "sector",
                    "sector_score"
                ]
            ],
            on="sector",
            how="left"
        )

    )


# =========================================================
# PROCESS STOCKS
# =========================================================

def process_stocks(
    universe,
    data,
    nifty_return_6m
):

    rows = []


    for _, stock in universe.iterrows():

        ticker = stock["ticker"]


        try:

            close = series_for(
                data,
                ticker,
                "Close"
            )

            high = series_for(
                data,
                ticker,
                "High"
            )

            low = series_for(
                data,
                ticker,
                "Low"
            )

            volume = series_for(
                data,
                ticker,
                "Volume"
            )


            price_df = pd.concat(
                {
                    "Close": close,
                    "High": high,
                    "Low": low,
                    "Volume": volume,
                },
                axis=1
            ).dropna()


            # More robust than the old 220-day minimum.
            if len(price_df) < 260:

                continue


            ind = indicators(
                price_df
            )


            if ind is None:

                continue


            metrics = latest_metrics(
                ind
            )


            # Fix previous volume-history issue.
            if "vol20_prev" in ind.columns:

                metrics["vol20_prev"] = (
                    _safe_float(
                        ind[
                            "vol20_prev"
                        ].iloc[-1],
                        metrics.get(
                            "vol20",
                            0
                        )
                    )
                )

            else:

                metrics["vol20_prev"] = (
                    metrics.get(
                        "vol20",
                        0
                    )
                )


            # -------------------------------------------------
            # UNIVERSE DATA
            # -------------------------------------------------

            metrics.update(
                {
                    "symbol":
                        stock["symbol"],

                    "ticker":
                        ticker,

                    "index":
                        stock["index"],

                    "sector":
                        stock.get(
                            "sector",
                            "Unknown"
                        ),
                }
            )


            # -------------------------------------------------
            # IMPORTANT:
            # ACTUAL RELATIVE STRENGTH VS NIFTY
            # -------------------------------------------------

            metrics[
                "relative_strength"
            ] = (

                metrics["ret6m"]

                - nifty_return_6m

            )


            # -------------------------------------------------
            # FUNDAMENTALS
            # -------------------------------------------------

            try:

                fundamentals = (
                    get_fundamentals(
                        ticker
                    )
                )


                if fundamentals:

                    metrics.update(
                        fundamentals
                    )


            except Exception as error:

                print(
                    f"Fundamental data unavailable "
                    f"for {ticker}: {error}"
                )


            rows.append(
                metrics
            )


        except Exception as error:

            print(
                f"Skipping {ticker}: {error}"
            )


    return rows


# =========================================================
# OUTPUT COLUMNS
# =========================================================

OUTPUT_COLUMNS = [

    "rank",
    "symbol",
    "index",
    "sector",

    "price",

    "final_score",
    "ranking_score",
    "entry_readiness_score",
    "entry_ready",
    "early_score",

    "value_score",
    "quality_score",
    "trend_score",
    "momentum_score",
    "base_score",
    "volume_score",

    "sector_score",
    "fundamental_coverage",
    "quality_coverage",
    "avg_traded_value_20d",
    "range10_pct",
    "range20_pct",
    "liquidity_ok",
    "not_yet_in_range",

    "setup",
    "chase",

    "ret1m",
    "ret3m",
    "ret6m",
    "ret12m",

    "relative_strength",

    "sma20",
    "sma50",
    "sma200",
    "rsi14",
    "rsi14_prev",
    "rsi14_change",
    "extension20_pct",
    "extension50_pct",
    "breakout_extension_pct",

    "dist52",
    "dist20res",
    "high20",
    "high20_prev",
    "close_prev",
    "close_position",

    "atr_pct",
    "volume_ratio",
    "volume_dryup_ratio",
    "up_down_volume_ratio",
    "atr_contraction_ratio",
    "risk_per_share",
    "stop_distance_pct",

    "entry_low",
    "entry_ideal",
    "entry_high",

    "stop",

    "t1",
    "t2",
    "t3",
    "t4",

    "rr_t1",
    "rr_t2",
    "rr_t3",
    "rr_t4",

]


# =========================================================
# TELEGRAM MESSAGE
# =========================================================

def calculate_market_sentiment(df):
    """Estimate scan-time sentiment using Nifty 50 price action and stock breadth."""
    breadth20 = None
    breadth50 = None
    if not df.empty and {"price", "sma20", "sma50"}.issubset(df.columns):
        price = pd.to_numeric(df["price"], errors="coerce")
        sma20 = pd.to_numeric(df["sma20"], errors="coerce")
        sma50 = pd.to_numeric(df["sma50"], errors="coerce")
        valid20 = price.notna() & sma20.notna() & (sma20 > 0)
        valid50 = price.notna() & sma50.notna() & (sma50 > 0)
        if valid20.any():
            breadth20 = float((price[valid20] > sma20[valid20]).mean() * 100)
        if valid50.any():
            breadth50 = float((price[valid50] > sma50[valid50]).mean() * 100)

    nifty_change = None
    nifty_above20 = None
    try:
        nifty = yf.download(
            "^NSEI", period="3mo", interval="1d",
            auto_adjust=True, progress=False,
        )
        if nifty is not None and not nifty.empty:
            if isinstance(nifty.columns, pd.MultiIndex):
                if "Close" in nifty.columns.get_level_values(0):
                    close = nifty.xs("Close", axis=1, level=0).iloc[:, 0]
                elif "Close" in nifty.columns.get_level_values(1):
                    close = nifty.xs("Close", axis=1, level=1).iloc[:, 0]
                else:
                    close = pd.Series(dtype=float)
            else:
                close = nifty["Close"] if "Close" in nifty.columns else pd.Series(dtype=float)
            close = pd.to_numeric(close, errors="coerce").dropna()
            if len(close) >= 2:
                nifty_change = float(close.iloc[-1] / close.iloc[-2] - 1)
            if len(close) >= 20:
                nifty_above20 = bool(close.iloc[-1] > close.rolling(20).mean().iloc[-1])
    except Exception as error:
        print("Market sentiment data unavailable:", error)

    if nifty_change is None or breadth20 is None or nifty_above20 is None:
        return "UNAVAILABLE | Insufficient market data"

    bullish = int(nifty_change >= 0) + int(nifty_above20) + int(breadth20 >= 55)
    bearish = int(nifty_change < 0) + int(not nifty_above20) + int(breadth20 < 45)
    if bullish >= 2 and bearish == 0:
        label = "BULLISH"
    elif bearish >= 2 and bullish == 0:
        label = "BEARISH"
    else:
        label = "MIXED / NEUTRAL"

    details = [
        f"Nifty 50 {nifty_change * 100:+.2f}%",
        f"Stocks above 20-DMA {breadth20:.0f}%",
    ]
    if breadth50 is not None:
        details.append(f"above 50-DMA {breadth50:.0f}%")
    return f"{label} | " + " | ".join(details)


def create_telegram_message(df, market_sentiment="UNAVAILABLE | Not calculated"):

    setup_candidates = df[
        df["setup"].isin(["BREAKOUT", "PRE-BREAKOUT"])
    ].copy()

    # Only show setups as actionable when the live price is inside the
    # planned entry zone. Early/late candidates remain visible under WATCH.
    entry_ready = setup_candidates.get(
        "entry_ready", pd.Series(False, index=setup_candidates.index)
    ).fillna(False).astype(bool)
    qualified = setup_candidates[entry_ready].copy()

    watch = df[
        (df["setup"] == "WATCH")
        | (
            df["setup"].isin(["BREAKOUT", "PRE-BREAKOUT"])
            & ~df.index.isin(qualified.index)
        )
    ].copy()

    if "ranking_score" in qualified.columns:
        qualified = qualified.sort_values(
            ["ranking_score", "final_score"], ascending=False
        )
    if "ranking_score" in watch.columns:
        watch = watch.sort_values(
            ["ranking_score", "final_score"], ascending=False
        )


    lines = [

        "🚀 VALUE-MOMENTUM INSTITUTIONAL",

        "NIFTY 50 + NEXT 50 + MIDCAP 150 + SMALLCAP 250",
        "📅 DAILY-TIMEFRAME SCAN | BTST / SWING — NOT AN INTRADAY SIGNAL",

        "",
        f"📊 MARKET SENTIMENT: {market_sentiment}",
        (
            "⚖️ RISK MODE: SELECTIVE — reduce planned risk and demand confirmation."
            if market_sentiment.startswith("MIXED / NEUTRAL")
            else "🛡️ RISK MODE: DEFENSIVE — avoid marginal fresh longs."
            if market_sentiment.startswith("BEARISH")
            else "✅ RISK MODE: NORMAL — still require entry and volume discipline."
            if market_sentiment.startswith("BULLISH")
            else "⚠️ RISK MODE: DATA UNAVAILABLE — use conservative sizing."
        ),
        "",

        "🎯 ACTIONABLE SETUPS",

        "",
    ]


    # =====================================================
    # NO TRADE
    # =====================================================

    if qualified.empty:

        lines.extend(
            [

                "NO HIGH-QUALITY SETUP TODAY.",

                "",

                "Market/stock conditions do not",
                "justify a fresh trade.",

                "",

                "NO-TRADE IS A VALID SIGNAL.",

                "",
            ]
        )


    else:

        # =================================================
        # QUALIFIED STOCKS
        # =================================================

        for rank, (
            _,
            row
        ) in enumerate(
            qualified.head(8).iterrows(),
            1
        ):


            icon = (

                "🔥"

                if row["setup"] ==
                "BREAKOUT"

                else

                "⭐"

            )


            lines.extend(
                [

                    (
                        f"{icon} #{rank} "
                        f"<b>{row['symbol']}</b> — "
                        f"{row['setup']}"
                    ),

                    (
                        f"Score "
                        f"{row['final_score']:.0f} | "
                        f"Sector "
                        f"{row['sector_score']:.0f} | "
                        f"RSI-14 {row.get('rsi14', 0):.0f} | "
                        f"{row.get('extension20_pct', 0) * 100:+.1f}% vs 20-DMA"
                    ),

                    (
                        f"PRICE ₹{row['price']:.2f} | "
                        f"ENTRY STATUS: IN RANGE"
                    ),

                    (
                        f"BUY RANGE "
                        f"₹{row['entry_low']:.2f}"
                        f"–"
                        f"₹{row['entry_high']:.2f}"
                    ),

                    (
                        f"Ideal "
                        f"₹{row['entry_ideal']:.2f}"
                        f" | SL "
                        f"₹{row['stop']:.2f}"
                    ),
                    (
                        f"Risk/share ₹{row.get('risk_per_share', row['entry_ideal'] - row['stop']):.2f}"
                        f" | SL distance {row.get('stop_distance_pct', 0):.1f}%"
                    ),

                    (
                        f"T1 ₹{row['t1']:.2f}"
                        f" | T2 ₹{row['t2']:.2f}"
                    ),

                    (
                        f"T3 ₹{row['t3']:.2f}"
                        f" | T4 ₹{row['t4']:.2f}"
                    ),

                    (
                        f"R:R "
                        f"1:{row['rr_t1']:.1f}"
                        f" / "
                        f"1:{row['rr_t2']:.1f}"
                        f" / "
                        f"1:{row['rr_t3']:.1f}"
                        f" / "
                        f"1:{row['rr_t4']:.1f}"
                    ),

                    "",
                ]
            )


    # =====================================================
    # WATCH
    # =====================================================

    if not watch.empty:

        lines.extend(
            [
                "👀 WATCH",
                "",
            ]
        )


        for watch_rank, (_, row) in enumerate(watch.head(5).iterrows(), 1):

            current_price = float(row.get("price", 0) or 0)
            entry_low = float(row.get("entry_low", 0) or 0)
            entry_high = float(row.get("entry_high", 0) or 0)
            if bool(row.get("late_stage", False)):
                status = "LATE-STAGE — WAIT FOR RESET"
            elif current_price < entry_low:
                status = "WAIT BELOW ZONE"
            elif current_price > entry_high:
                status = "DO NOT CHASE"
            else:
                status = "IN RANGE; AWAIT SETUP CONFIRMATION"

            lines.append(
                (
                    f"#{watch_rank} <b>{row['symbol']}</b> | {row['setup']} | "
                    f"Score {row['final_score']:.0f} | "
                    f"Price ₹{current_price:.2f} | {status} | "
                    f"Zone ₹{entry_low:.2f}–₹{entry_high:.2f}"
                )
            )
            lines.append("")



    # =====================================================
    # FOOTER
    # =====================================================

    lines.extend(
        [

            (
                f"Qualified: "
                f"{len(qualified)}"
                f" | Watch: "
                f"{len(watch)}"
            ),

            "",

            "Quality + Value + Trend + Momentum",

            "Base + Volume + Relative Strength",

            "",

            "Fresh buying only inside the stated range.",

            "Do not chase above the range.",

        ]
    )


    message = "\n".join(
        lines
    )


    (
        OUTPUT_DIR /
        "telegram_message.txt"
    ).write_text(
        message,
        encoding="utf-8"
    )


# =========================================================
# MAIN
# =========================================================

def run():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # -----------------------------------------------------
    # UNIVERSE
    # -----------------------------------------------------

    universe = get_universe()


    tickers = (
        universe["ticker"]
        .tolist()
    )


    print(
        f"Universe loaded: "
        f"{len(tickers)} stocks"
    )


    # -----------------------------------------------------
    # PRICE DATA
    # -----------------------------------------------------

    data = download_prices(
        tickers
    )


    # -----------------------------------------------------
    # NIFTY BENCHMARK
    # -----------------------------------------------------

    nifty_return_6m = (
        get_nifty_6m_return()
    )


    print(
        f"Nifty 6M return: "
        f"{nifty_return_6m * 100:.2f}%"
    )


    # -----------------------------------------------------
    # PROCESS
    # -----------------------------------------------------

    rows = process_stocks(
        universe,
        data,
        nifty_return_6m
    )


    if not rows:

        raise RuntimeError(
            "No stocks could be processed."
        )


    df = pd.DataFrame(
        rows
    )


    print(
        f"Successfully processed: "
        f"{len(df)} stocks"
    )


    # -----------------------------------------------------
    # FUNDAMENTALS
    # -----------------------------------------------------

    df = score_fundamentals(
        df
    )


    # -----------------------------------------------------
    # SECTORS
    # -----------------------------------------------------

    df = calculate_sector_scores(
        df
    )


    # -----------------------------------------------------
    # TECHNICALS
    # -----------------------------------------------------

    df = technical_scores(
        df,
        nifty_return_6m
    )


    # -----------------------------------------------------
    # RANK
    # -----------------------------------------------------

    df = (
        df
        .sort_values(
            [
                "ranking_score",
                "final_score",
                "early_score",
                "momentum_raw"
            ],
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )


    df["rank"] = (
        df.index + 1
    )

    # Explain why each processed stock did or did not qualify.
    def _diagnostic_reason(row):
        reasons = []
        try:
            price = float(row.get("price", 0) or 0)
            sma20 = float(row.get("sma20", 0) or 0)
            sma50 = float(row.get("sma50", 0) or 0)
            sma200 = float(row.get("sma200", 0) or 0)
            if not (price > sma200 > 0):
                reasons.append("Price not above 200-day average")
            if not (sma50 > sma200 > 0):
                reasons.append("50-day average not above 200-day average")
            if not (sma20 > sma50 > 0):
                reasons.append("20-day average not above 50-day average")
            if float(row.get("relative_strength", 0) or 0) <= 0:
                reasons.append("6-month relative strength versus Nifty is not positive")
            if float(row.get("momentum_raw", 0) or 0) < 55:
                reasons.append("Momentum score below 55")
            if float(row.get("trend_raw", 0) or 0) < 70:
                reasons.append("Trend score below 70")
            if float(row.get("sector_score", 50) or 0) < 45:
                reasons.append("Sector score below 45")
            if float(row.get("rsi14", 0) or 0) >= 70:
                reasons.append("RSI-14 above 70; check extension and avoid chasing")
            if bool(row.get("late_stage", False)):
                reasons.append("Late-stage / extended move; wait for a reset or fresh base")
            if bool(row.get("chase", False)):
                reasons.append("Price above calculated buy range; do not chase")
            if bool(row.get("not_yet_in_range", False)):
                reasons.append("Setup is early; wait until price enters the planned buy range")
            if not bool(row.get("liquidity_ok", False)):
                reasons.append("Average daily traded value below ₹1 crore")
            if int(row.get("quality_coverage", 0) or 0) < 2:
                reasons.append("Insufficient reliable quality-fundamental data")
            setup = str(row.get("setup", "REJECT"))
            if not reasons and setup == "REJECT":
                reasons.append("Failed combined setup rules; inspect the metrics")
            elif not reasons and setup == "WATCH":
                reasons.append("Watchlist only; wait for confirmation")
            elif not reasons:
                reasons.append("Passed key qualification checks")
        except Exception as error:
            reasons.append(f"Diagnostic calculation issue: {error}")
        return "; ".join(reasons)

    df["diagnostic_reason"] = df.apply(_diagnostic_reason, axis=1)
    diagnostic_columns = [
        col for col in [
            "rank", "symbol", "ticker", "index", "sector", "price",
            "final_score", "early_score", "setup", "rsi14",
            "rsi14_prev", "rsi14_change", "extension20_pct",
            "extension50_pct", "breakout_extension_pct", "late_stage",
            "entry_extension_penalty", "trend_raw",
            "momentum_raw", "relative_strength", "sector_score",
            "quality_score", "fundamental_coverage", "quality_coverage",
            "dist20res", "high20", "high20_prev", "close_prev", "close_position", "range10_pct", "range20_pct",
            "avg_traded_value_20d", "liquidity_ok",
            "volume_ratio", "volume_dryup_ratio", "up_down_volume_ratio",
            "rsi14", "rsi14_prev", "rsi14_change", "extension20_pct",
            "extension50_pct", "breakout_extension_pct", "late_stage",
            "entry_extension_penalty",
            "atr_contraction_ratio", "chase", "not_yet_in_range",
            "entry_ready", "entry_readiness_score", "ranking_score",
            "diagnostic_reason",
        ] if col in df.columns
    ]
    df[diagnostic_columns].to_csv(
        OUTPUT_DIR / "qualification_diagnostics.csv",
        index=False,
    )
    print("Diagnostic report saved: output/qualification_diagnostics.csv")

    # -----------------------------------------------------
    # SAFETY: OUTPUT COLUMNS
    # -----------------------------------------------------

    for column in OUTPUT_COLUMNS:

        if column not in df.columns:

            df[column] = np.nan


    # -----------------------------------------------------
    # MASTER 30
    # -----------------------------------------------------

    df[
        OUTPUT_COLUMNS
    ].head(30).to_csv(

        OUTPUT_DIR /
        "master_top30.csv",

        index=False
    )


    # -----------------------------------------------------
    # QUALIFIED
    # -----------------------------------------------------

    qualified = (

        df[
            df["setup"].isin(
                [
                    "BREAKOUT",
                    "PRE-BREAKOUT"
                ]
            )
            & df["entry_ready"].fillna(False).astype(bool)
        ]
        .sort_values(
            [
                "ranking_score",
                "final_score",
                "early_score"
            ],
            ascending=False
        )
    )


    qualified[
        OUTPUT_COLUMNS
    ].head(15).to_csv(

        OUTPUT_DIR /
        "qualified_setups.csv",

        index=False
    )


    # -----------------------------------------------------
    # EARLY
    # -----------------------------------------------------

    early = (

        df[
            df["setup"].isin(
                [
                    "PRE-BREAKOUT",
                    "WATCH"
                ]
            )
        ]
        .sort_values(
            "early_score",
            ascending=False
        )
    )


    early[
        OUTPUT_COLUMNS
    ].head(10).to_csv(

        OUTPUT_DIR /
        "top10_early_momentum.csv",

        index=False
    )


    # -----------------------------------------------------
    # VALUE + MOMENTUM
    # -----------------------------------------------------

    vm = df[
        (df["value_score"] >= 5.5)

        &

        (df["momentum_score"] >= 13.75)

        &

        (df["trend_score"] >= 14)
    ].sort_values(
        "ranking_score",
        ascending=False
    )


    vm[
        OUTPUT_COLUMNS
    ].head(10).to_csv(

        OUTPUT_DIR /
        "top10_value_momentum.csv",

        index=False
    )


    # -----------------------------------------------------
    # BREAKOUT
    # -----------------------------------------------------

    breakout = (

        df[
            (df["setup"] == "BREAKOUT")
            & df["entry_ready"].fillna(False).astype(bool)
        ]
        .sort_values(
            "ranking_score",
            ascending=False
        )
    )


    breakout[
        OUTPUT_COLUMNS
    ].head(10).to_csv(

        OUTPUT_DIR /
        "top10_breakout_ready.csv",

        index=False
    )


    # -----------------------------------------------------
    # TELEGRAM
    # -----------------------------------------------------

    market_sentiment = calculate_market_sentiment(df)
    print(f"Market sentiment: {market_sentiment}")

    create_telegram_message(
        df,
        market_sentiment=market_sentiment,
    )

    # Persist signal snapshots and their 1/3/5/10-session forward returns.
    # These are research observations, not assumed trade fills or P&L.
    from .performance_tracker import update_performance_tracker
    update_performance_tracker(df, data, market_sentiment)


    # -----------------------------------------------------
    # CONSOLE
    # -----------------------------------------------------

    print("")
    print(
        "======================================"
    )

    print(
        "VALUE-MOMENTUM INSTITUTIONAL SCANNER"
    )

    print(
        "======================================"
    )

    print(
        f"Stocks processed : "
        f"{len(df)}"
    )

    print(
        f"Qualified setups : "
        f"{len(qualified)}"
    )

    print(
        f"Breakouts        : "
        f"{(df['setup'] == 'BREAKOUT').sum()}"
    )

    print(
        f"Pre-breakouts    : "
        f"{(df['setup'] == 'PRE-BREAKOUT').sum()}"
    )

    print(
        f"Watch candidates : "
        f"{(df['setup'] == 'WATCH').sum()}"
    )


    if not df.empty:

        print(
            f"Top stock        : "
            f"{df.iloc[0]['symbol']}"
        )

        print(
            f"Top score        : "
            f"{df.iloc[0]['final_score']:.1f}"
        )

        print(
            f"Top setup        : "
            f"{df.iloc[0]['setup']}"
        )


    print(
        "======================================"
    )


if __name__ == "__main__":

    run()
