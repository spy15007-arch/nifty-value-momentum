import unittest

import pandas as pd

from scanner.core.breakout_ignition import build_breakout_stages


def candidate(symbol, **overrides):
    row = {
        "symbol": symbol,
        "price": 101.0,
        "high20": 100.0,
        "high20_prev": 100.0,
        "close_prev": 99.5,
        "close_position": 0.85,
        "dist20res": -0.01,
        "breakout_extension_pct": 0.01,
        "range10_pct": 0.04,
        "early_score": 75.0,
        "trend_raw": 80.0,
        "momentum_raw": 70.0,
        "relative_strength": 0.10,
        "sector_score": 75.0,
        "quality_score": 12.0,
        "fundamental_coverage": 5,
        "quality_coverage": 4,
        "avg_traded_value_20d": 50_000_000,
        "liquidity_ok": True,
        "volume_ratio": 1.8,
        "rsi14": 65.0,
        "extension20_pct": 0.04,
        "atr_pct": 0.02,
        "ranking_score": 80.0,
        "late_stage": False,
    }
    row.update(overrides)
    return row


class BreakoutIgnitionTests(unittest.TestCase):
    def test_pre_breakout_is_separate_from_first_ignition(self):
        pre_row = candidate(
            "PRE", price=96.0, high20=100.0, high20_prev=100.0,
            close_prev=95.0, dist20res=0.04, breakout_extension_pct=0.0,
            volume_ratio=0.9, close_position=0.55,
        )
        ignition_row = candidate("IGNITION")
        pre, ignition = build_breakout_stages(pd.DataFrame([pre_row, ignition_row]))
        self.assertIn("PRE", pre["symbol"].tolist())
        self.assertNotIn("IGNITION", pre["symbol"].tolist())
        self.assertIn("IGNITION", ignition["symbol"].tolist())
        self.assertNotIn("PRE", ignition["symbol"].tolist())
        self.assertEqual(ignition.iloc[0]["signal_label"], "EARLY IGNITION")

    def test_ignition_requires_volume_and_strong_candle_close(self):
        weak_volume = candidate("LOWVOL", volume_ratio=1.2)
        weak_close = candidate("WEAKCLOSE", close_position=0.60)
        pre, ignition = build_breakout_stages(pd.DataFrame([weak_volume, weak_close]))
        self.assertTrue(ignition.empty)

    def test_ignition_requires_first_cross_not_already_above_resistance(self):
        already_above = candidate("OLDMOVE", close_prev=101.0)
        pre, ignition = build_breakout_stages(pd.DataFrame([already_above]))
        self.assertTrue(ignition.empty)

    def test_late_or_overextended_breakout_is_excluded(self):
        late = candidate("LATE", late_stage=True)
        stretched = candidate("STRETCHED", extension20_pct=0.10)
        pre, ignition = build_breakout_stages(pd.DataFrame([late, stretched]))
        self.assertTrue(ignition.empty)


if __name__ == "__main__":
    unittest.main()
