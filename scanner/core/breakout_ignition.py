"""Separate pre-breakout radar and first-breakout ignition detector.

Signals are based on daily OHLCV diagnostics. At the 3:20 PM scan they are
provisional until the daily candle closes; this module does not alter the
core scanner's existing setup classifications or quality gates.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_DIR = Path("output")


def _num(df, column, default=np.nan):
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def build_breakout_stages(diagnostics: pd.DataFrame):
    """Return (pre_breakout, early_ignition) ranked dataframes."""
    empty = pd.DataFrame()
    if diagnostics is None or diagnostics.empty:
        return empty.copy(), empty.copy()

    df = diagnostics.copy()
    for col in [
        "price", "high20", "high20_prev", "close_prev", "close_position",
        "dist20res", "range10_pct", "early_score", "trend_raw",
        "momentum_raw", "relative_strength", "sector_score",
        "quality_score", "fundamental_coverage", "quality_coverage",
        "avg_traded_value_20d", "volume_ratio", "rsi14",
        "extension20_pct", "breakout_extension_pct", "atr_pct", "ranking_score",
    ]:
        df[col] = _num(df, col)

    liquidity = (
        df["liquidity_ok"].astype(str).str.lower().isin(["true", "1", "yes"])
        if "liquidity_ok" in df.columns
        else df["avg_traded_value_20d"].ge(10_000_000)
    )
    late = (
        df["late_stage"].astype(str).str.lower().isin(["true", "1", "yes"])
        if "late_stage" in df.columns
        else pd.Series(False, index=df.index)
    )
    base_quality = (
        df["price"].gt(0)
        & df["relative_strength"].gt(0)
        & df["sector_score"].ge(40)
        & df["quality_coverage"].ge(2)
        & liquidity
    )

    # Before the breakout: a constructive, tight base within 0.5%-5% of
    # the prior 20-session high. Observation only; not an entry signal.
    pre_mask = (
        base_quality
        & df["early_score"].ge(60)
        & df["trend_raw"].ge(50)
        & df["momentum_raw"].ge(45)
        & df["dist20res"].between(0.005, 0.05, inclusive="both")
        & df["range10_pct"].le(0.12)
        & ~late
    )
    pre = df.loc[pre_mask].copy()
    if not pre.empty:
        pre["resistance"] = pre["high20"]
        pre["trigger_price"] = pre["resistance"] * 1.003
        pre["distance_to_resistance_pct"] = pre["dist20res"] * 100
        pre["stage_score"] = (
            pre["early_score"] * 0.45
            + pre["trend_raw"] * 0.20
            + pre["momentum_raw"] * 0.15
            + (100 - (pre["dist20res"] * 1000).clip(0, 50)) * 0.10
            + (100 - (pre["range10_pct"] * 500).clip(0, 100)) * 0.10
        ).clip(0, 100)
        pre["signal_label"] = "PRE-BREAKOUT"
        pre = pre.sort_values(
            ["stage_score", "early_score"], ascending=False
        ).reset_index(drop=True)

    # First breakout only: today's close crosses above the prior 20-session
    # resistance while yesterday's close was at/below its own prior resistance.
    crossed_today = (
        df["price"].gt(df["high20"] * 1.003)
        & df["close_prev"].le(df["high20_prev"])
    )
    ignition_mask = (
        base_quality
        & df["trend_raw"].ge(70)
        & df["momentum_raw"].ge(55)
        & df["sector_score"].ge(45)
        & df["quality_score"].ge(9)
        & df["fundamental_coverage"].ge(3)
        & df["quality_coverage"].ge(2)
        & df["volume_ratio"].ge(1.50)
        & df["close_position"].ge(0.70)
        & df["rsi14"].between(50, 78, inclusive="both")
        & df["extension20_pct"].le(0.08)
        & df["breakout_extension_pct"].le(0.02)
        & crossed_today
        & ~late
    )
    ignition = df.loc[ignition_mask].copy()
    if not ignition.empty:
        ignition["resistance"] = ignition["high20"]
        ignition["breakout_price"] = ignition["price"]
        ignition["entry_low"] = ignition["resistance"] * 1.003
        ignition["entry_high"] = ignition["resistance"] * 1.010
        ignition["stop_loss"] = ignition["resistance"] * (
            1 - np.maximum(0.015, ignition["atr_pct"].fillna(0.02) * 1.25)
        )
        ignition["distance_above_resistance_pct"] = (
            ignition["price"] / ignition["resistance"] - 1
        ) * 100
        ignition["stage_score"] = (
            ignition["trend_raw"] * 0.20
            + ignition["momentum_raw"] * 0.15
            + ignition["sector_score"] * 0.10
            + (ignition["volume_ratio"].clip(1.5, 3.0) - 1.5) / 1.5 * 20
            + ignition["close_position"] * 20
            + (100 - (ignition["extension20_pct"].clip(0, 0.08) / 0.08 * 100)) * 0.15
        ).clip(0, 100)
        ignition["signal_label"] = "EARLY IGNITION"
        ignition = ignition.sort_values(
            ["stage_score", "ranking_score"], ascending=False
        ).reset_index(drop=True)

    return pre, ignition


def append_breakout_stages(
    diagnostics_path: Path = OUTPUT_DIR / "qualification_diagnostics.csv",
    message_path: Path = OUTPUT_DIR / "telegram_message.txt",
    pre_path: Path = OUTPUT_DIR / "pre_breakout_radar.csv",
    ignition_path: Path = OUTPUT_DIR / "early_ignition_alerts.csv",
) -> tuple[int, int]:
    """Append separate PRE-BREAKOUT and EARLY IGNITION Telegram sections."""
    if not diagnostics_path.exists() or not message_path.exists():
        print("Breakout-stage module skipped: scanner output files are missing.")
        return 0, 0

    diagnostics = pd.read_csv(diagnostics_path)
    pre, ignition = build_breakout_stages(diagnostics)
    pre.to_csv(pre_path, index=False)
    ignition.to_csv(ignition_path, index=False)

    lines = [
        "",
        "🔭 PRE-BREAKOUT RADAR — EARLY WARNING, NOT A BUY SIGNAL",
        "",
    ]
    if pre.empty:
        lines.append("No candidates currently meet the pre-breakout structure and quality filters.")
    else:
        for rank, row in pre.head(5).iterrows():
            lines.append(
                f"#{rank + 1} {row['symbol']} | Price ₹{row['price']:.2f} | "
                f"Resistance ₹{row['resistance']:.2f} | Trigger ₹{row['trigger_price']:.2f} | "
                f"{row['distance_to_resistance_pct']:.1f}% below resistance | "
                f"RSI {row['rsi14']:.0f} | Base score {row['stage_score']:.0f}"
            )
    lines.extend([
        "",
        "🔥 EARLY IGNITION — FIRST BREAKOUT CANDLE, PROVISIONAL UNTIL DAILY CLOSE",
        "",
    ])
    if ignition.empty:
        lines.append("No first-breakout candidates passed volume, candle-strength and quality confirmation.")
    else:
        for rank, row in ignition.head(5).iterrows():
            lines.append(
                f"#{rank + 1} {row['symbol']} | Price ₹{row['price']:.2f} | "
                f"Resistance ₹{row['resistance']:.2f} | Volume {row['volume_ratio']:.2f}x | "
                f"Candle close-position {row['close_position'] * 100:.0f}% | "
                f"RSI {row['rsi14']:.0f} | Entry zone ₹{row['entry_low']:.2f}–₹{row['entry_high']:.2f} | "
                f"SL ₹{row['stop_loss']:.2f}"
            )
    lines.extend([
        "",
        "At the 3:20 PM scan, treat ignition alerts as provisional; confirm the daily close before acting.",
        "Do not chase if price moves above the stated entry zone.",
        "",
    ])
    with message_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"Breakout-stage module appended: {len(pre)} pre-breakout, {len(ignition)} early ignition.")
    return len(pre), len(ignition)
