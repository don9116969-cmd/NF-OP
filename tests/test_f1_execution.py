import json
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

import daily_result_checker as checker
from config import futures_charges
from src.strategies.nifty_futures_trend import compute_futures_15m_indicators, step_futures_bars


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

    def test_asym_short_requires_rsi_below_40(self):
        # 1) Gradual saw-tooth drift triggers SMA(10) < SMA(30) while RSI stays in 40..50 -> filtered out
        mild_closes = [25000.0] * 24 + [25015.0 + i * 25.0 for i in range(6)]
        cur_p = mild_closes[-1]
        for k in range(50):
            cur_p += (-22.0 if k % 2 == 0 else 16.0)
            mild_closes.append(cur_p)
        t0 = datetime(2026, 4, 1, 9, 15)
        df_mild = pd.DataFrame([
            {
                "timestamp": t0 + timedelta(minutes=15 * i),
                "open": c,
                "high": c + 10.0,
                "low": c - 10.0,
                "close": c,
                "volume": 100,
            }
            for i, c in enumerate(mild_closes)
        ])
        ind_mild = compute_futures_15m_indicators(df_mild)
        cross_dn_mild = ind_mild[
            (ind_mild["sma_fast"] < ind_mild["sma_slow"])
            & (ind_mild["sma_fast"].shift(1) >= ind_mild["sma_slow"].shift(1))
        ]
        self.assertEqual(len(cross_dn_mild), 1)
        mild_rsi = float(cross_dn_mild.iloc[0]["rsi"])
        self.assertGreaterEqual(mild_rsi, 40.0)
        self.assertLess(mild_rsi, 50.0)
        self.assertEqual(int(cross_dn_mild.iloc[0]["signal"]), 0)

        # 2) Sharp selloff drops RSI < 40 on bearish cross -> triggers SHORT signal (-1)
        sharp_closes = [25000.0] * 25 + [25040.0 + i * 30.0 for i in range(6)] + [25120.0 - i * 55.0 for i in range(8)]
        df_sharp = pd.DataFrame([
            {
                "timestamp": t0 + timedelta(minutes=15 * i),
                "open": c,
                "high": c + 10.0,
                "low": c - 10.0,
                "close": c,
                "volume": 100,
            }
            for i, c in enumerate(sharp_closes)
        ])
        ind_sharp = compute_futures_15m_indicators(df_sharp)
        cross_dn_sharp = ind_sharp[
            (ind_sharp["sma_fast"] < ind_sharp["sma_slow"])
            & (ind_sharp["sma_fast"].shift(1) >= ind_sharp["sma_slow"].shift(1))
        ]
        self.assertEqual(len(cross_dn_sharp), 1)
        self.assertLess(float(cross_dn_sharp.iloc[0]["rsi"]), 40.0)
        self.assertEqual(int(cross_dn_sharp.iloc[0]["signal"]), -1)

    def test_breakeven_lock_arms_at_1_5r_without_same_bar_peek_and_exits_at_be(self):
        # LONG: high hits +1.5R and low dips below Entry+15 on the SAME bar -> must NOT exit on same bar
        t = datetime(2026, 4, 2, 10, 5)
        pos = dict(
            opt_type="LONG",
            direction="LONG",
            entry_time=t - timedelta(minutes=5),
            entry_p=25000.0,
            sl_p=24900.0,
            init_risk=100.0,
            be_armed=False,
            be_trigger_p=25150.0,
            lot_size=65,
            lots=1,
        )
        bar1 = pd.DataFrame([
            dict(timestamp=t, open=25010.0, high=25160.0, low=24910.0, close=25140.0, volume=1)
        ])
        pos_after_1, _, closed_1, l1m, l15m = step_futures_bars(
            bar1,
            pos,
            t - timedelta(minutes=1),
            t - timedelta(minutes=15),
            t + timedelta(minutes=1),
            lot_size=65,
            slip_pts=1.0,
            be_trigger_r=1.5,
            be_offset_pts=15.0,
        )
        self.assertEqual(closed_1, [])
        self.assertIsNotNone(pos_after_1)
        self.assertTrue(pos_after_1["be_armed"])
        self.assertEqual(pos_after_1["sl_p"], 25015.0)

        # Round-trip through JSON (simulating restart) -> next bar hitting 25015 exits at BE SL (+15 pts)
        persisted = json.loads(json.dumps(pos_after_1, default=str))
        t2 = t + timedelta(minutes=1)
        bar2 = pd.DataFrame([
            dict(timestamp=t2, open=25030.0, high=25035.0, low=25010.0, close=25012.0, volume=1)
        ])
        pos_after_2, _, closed_2, _, _ = step_futures_bars(
            bar2,
            persisted,
            l1m,
            l15m,
            t2 + timedelta(minutes=1),
            lot_size=65,
            slip_pts=1.0,
            be_trigger_r=1.5,
            be_offset_pts=15.0,
        )
        self.assertIsNone(pos_after_2)
        self.assertEqual(len(closed_2), 1)
        self.assertEqual(closed_2[0]["exit_reason"], "BE SL Hit (+15 pts)")
        self.assertEqual(closed_2[0]["exit_p"], 25014.0)

        # SHORT live LTP arming -> next LTP exits at BE SL
        short_pos = dict(
            opt_type="SHORT",
            direction="SHORT",
            entry_time=t - timedelta(minutes=5),
            entry_p=25000.0,
            sl_p=25100.0,
            init_risk=100.0,
            be_armed=False,
            be_trigger_p=24850.0,
            lot_size=65,
            lots=1,
        )
        s_bar1 = pd.DataFrame([
            dict(timestamp=t, open=24990.0, high=24995.0, low=24860.0, close=24865.0, volume=1)
        ])
        short_armed, _, closed_s1, l1m_s, l15m_s = step_futures_bars(
            s_bar1,
            short_pos,
            t - timedelta(minutes=1),
            t - timedelta(minutes=15),
            t + timedelta(minutes=1, seconds=30),
            lot_size=65,
            slip_pts=1.0,
            live_ltp=24840.0,
            be_trigger_r=1.5,
            be_offset_pts=15.0,
        )
        self.assertEqual(closed_s1, [])
        self.assertTrue(short_armed["be_armed"])
        self.assertEqual(short_armed["sl_p"], 24985.0)

        short_exit_pos, _, closed_s2, _, _ = step_futures_bars(
            s_bar1,
            short_armed,
            l1m_s,
            l15m_s,
            t + timedelta(minutes=1, seconds=45),
            lot_size=65,
            slip_pts=1.0,
            live_ltp=24986.0,
            be_trigger_r=1.5,
            be_offset_pts=15.0,
        )
        self.assertIsNone(short_exit_pos)
        self.assertEqual(len(closed_s2), 1)
        self.assertEqual(closed_s2[0]["exit_reason"], "BE SL Hit (+15 pts)")
        self.assertEqual(closed_s2[0]["exit_p"], 24987.0)


if __name__ == "__main__":
    unittest.main()
