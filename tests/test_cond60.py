"""Offline transition tests. No network, orders, or Telegram delivery."""
import datetime as dt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src.notifications import notifier, telegram_interactive_bot as telegram
from src.strategies import nifty_cond60 as s2


class Cond60Tests(TestCase):
    def setUp(self):
        self.ts = pd.Timestamp("2026-06-12 11:59")
        self.c = dict(symbol="TESTCE", token="1", expiry="2026-06-23", lotsize=65)
        q = self.candles([[99., 100., 98., 99.]], self.ts + s2.MIN)
        with patch.object(s2, "select", return_value=(self.c, q)):
            self.pos = s2.enter(None, self.ts, "CE", 25000, 38000)

    def candles(self, rows, start):
        return pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                            index=pd.date_range(start, periods=len(rows), freq="min")).assign(volume=65)

    def test_cond60_waits_for_next_open_and_never_recounts(self):
        bars = self.candles([[99., 100., 78., 79.]] * 60, self.ts + s2.MIN)
        now = bars.index[-1] + s2.MIN
        for _ in range(2):
            self.assertIsNone(s2.advance(self.pos, bars, {}, now))
        self.assertEqual(self.pos["bars"], 60)
        self.assertEqual(self.pos["pending"], "COND60_CUT")
        trade = s2.advance(self.pos, self.candles([[75, 80, 70, 75]], now), {}, now)
        self.assertEqual(trade["exit_reason"], "COND60_CUT")
        self.assertAlmostEqual(trade["exit_p"], 75*.995)

    def test_opposite_during_quote_gap(self):
        now = self.ts + 32*s2.MIN
        events = {now - 2*s2.MIN: ("PE", 24800)}
        trade = s2.advance(self.pos, self.candles([[91, 92, 90, 91]], now), events, now)
        self.assertEqual(trade["exit_reason"], "OPP_SIG")
        self.assertAlmostEqual(trade["exit_p"], 91*.995)

    def test_lock_next_bar_then_weekend_gap(self):
        bars = self.candles([[99, 132, 95, 119]], "2026-06-12 15:29")
        self.assertIsNone(s2.advance(self.pos, bars, {}, pd.Timestamp("2026-06-12 15:30")))
        self.assertAlmostEqual(self.pos["sl_p"], 99*1.005*1.15)
        mon = self.candles([[80, 81, 75, 77]], "2026-06-15 09:15")
        trade = s2.advance(self.pos, mon, {}, pd.Timestamp("2026-06-15 09:16"))
        self.assertEqual(trade["exit_reason"], "LOCK")
        self.assertEqual(trade["exit_p"], 80*.995)

    def test_opposite_after_cutoff_and_expiry(self):
        bars = self.candles([[99, 100, 98, 99], [96, 97, 95, 96]], "2026-06-12 14:29")
        events = {bars.index[0]: ("PE", 24900)}
        self.assertEqual(s2.advance(dict(self.pos), bars, events, bars.index[1])["exit_reason"], "OPP_SIG")
        bars = self.candles([[99, 100, 98, 99]], "2026-06-23 15:15")
        self.assertEqual(s2.advance(self.pos, bars, {}, bars.index[0]+s2.MIN)["exit_reason"], "EXPIRY")

    def test_monthly_pause_and_entry_day_are_independent(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"trades.csv"
            pd.DataFrame([
                [s2.NAME, "2026-06-15", "12:00", "2026-06-12T11:59", 4000],
                [s2.NAME, "2026-06-16", "10:00", "2026-06-15T13:59", -100],
            ], columns=["strategy","date","exit_time","signal_time","net_pnl"]).to_csv(path,index=False)
            self.assertEqual(s2.limits(dt.date(2026,6,15), path), (False, False))
            self.assertEqual(s2.limits(dt.date(2026,6,16), path), (True, False))
            self.assertEqual(s2.limits(dt.date(2026,7,1), path), (False, False))

    def test_expiry_rank_and_no_switch_after_gap(self):
        master = [dict(symbol="TESTCE", expiry=e, token="1", strike=2500000, lotsize=65)
                  for e in ["30JUN2026", "16JUN2026", "23JUN2026"]]
        with patch.object(s2, "ensure_scrip_master", return_value=master):
            self.assertEqual(s2.contracts(self.ts.date(), "CE", 25000)[0]["expiry"], "2026-06-23")
        q = self.candles([[99,99,99,99], [105,106,104,105]], self.ts)
        with patch.object(s2, "contracts", return_value=[dict(self.c,strike=k) for k in [25000,25050]]), patch.object(s2,"quotes",return_value=q) as fetch:
            self.assertIsNone(s2.enter(None, self.ts, "CE", 25000, 38000))
            self.assertEqual(fetch.call_count, 1)

    def test_telegram_no_fixed_target_or_fake_quote(self):
        with patch.object(notifier, "send_telegram_alert", return_value=True) as send:
            notifier.send_trade_entry_alert(s2.NAME, strike="TESTCE", opt_type="CE", entry_p=99, lose_stop_pct=.30)
            self.assertIn("Cond60", send.call_args.args[0])
            self.assertNotIn("Time Stop", send.call_args.args[0])
            self.assertIn(":S2:", send.call_args.kwargs["alert_key"])
        with patch.object(telegram,"load_live_active_positions",return_value={"s2":dict(self.pos,strategy_name=s2.NAME)}), patch.object(telegram,"get_latest_spot_price",return_value=25000):
            text = telegram.format_live_status_card()[0]
            self.assertIn("live premium unavailable", text)
            self.assertNotIn("UNREALIZED", text)
