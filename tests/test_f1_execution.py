from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

import daily_result_checker as checker
from config import futures_charges
from src.strategies.nifty_futures_trend import step_futures_bars


class F1ExecutionTests(unittest.TestCase):
    def test_stop_uses_available_price_and_original_quantity(self):
        cases = [(91, 90, None, 90), (101, 100, 89, 88)]
        for opening, low, tick, expected in cases:
            with self.subTest(opening=opening, low=low, tick=tick):
                t = datetime(2026, 4, 2, 10, 5)
                pos = dict(
                    opt_type="LONG",
                    entry_time=t - timedelta(minutes=5),
                    entry_p=102,
                    sl_p=95,
                    lot_size=65,
                    lots=1,
                )
                candles = pd.DataFrame(
                    [dict(timestamp=t, open=opening, high=opening + 1, low=low, close=opening, volume=1)]
                )
                _, _, closed, _, _ = step_futures_bars(
                    candles,
                    pos,
                    t - timedelta(minutes=1),
                    t - timedelta(minutes=15),
                    t + timedelta(minutes=1),
                    lot_size=75,
                    slip_pts=1,
                    live_ltp=tick,
                )
                self.assertEqual(closed[0]["exit_p"], expected)
                self.assertEqual(closed[0]["gross_pnl"], (expected - 102) * 65)

    def test_futures_stt_change(self):
        self.assertEqual(
            round(
                futures_charges(1e6, 1e6, "2026-04-01")
                - futures_charges(1e6, 1e6, "2026-03-31"),
                2,
            ),
            300,
        )

    def test_failed_roll_keeps_old_candles(self):
        with TemporaryDirectory() as tmp_dir:
            cache = Path(tmp_dir) / "candles.csv"
            cache.write_text("old candle file", encoding="utf-8")
            new = dict(symbol="NEXT", token="2", expiry_date="2026-12-29")
            with patch.object(checker, "get_active_futures_contract", return_value=new), patch(
                "src.utils.journal_manager.load_futures_state", return_value={"active_symbol": "OLD"}
            ), patch.object(checker, "sync_and_update_candles", return_value=pd.DataFrame()), patch(
                "src.utils.journal_manager.save_futures_state"
            ) as save:
                candles, _ = checker.sync_futures_candles(object(), local_file=str(cache))
            self.assertTrue(candles.empty)
            self.assertEqual(cache.read_text(encoding="utf-8"), "old candle file")
            save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
