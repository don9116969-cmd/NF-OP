"""Transport tests. No broker login, order, external feed or Telegram traffic."""
import unittest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

from src.data.history_gate import HistoryGate, HistoryThrottle
from src.growth.feed import Feed
from live_paper_trader import f1_boundary


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.gate = HistoryGate(lambda:self.now,self.sleep)
        self.ok = dict(status=True,data=[])
        self.blocked = ValueError("Access denied because of exceeding access rate")

    def sleep(self,t):
        self.now += t

    def test_throttle_recovers_and_counts_attempts(self):
        fetch = Mock(side_effect=[self.blocked,dict(status=False,message="Too many requests"),self.ok])
        self.assertEqual(self.gate.read(fetch,{},attempts=3),self.ok)
        self.assertGreaterEqual(self.now,9)
        self.assertEqual((self.gate.throttles,self.gate.streak),(2,0))

    def test_rate_limit_shared_across_symbols(self):
        with self.assertRaises(HistoryThrottle):
            self.gate.read(Mock(side_effect=self.blocked),{"symboltoken":"1"},attempts=1)
        self.gate.read(Mock(return_value=self.ok),{"symboltoken":"2"})
        self.assertGreaterEqual(self.now,3)

    def test_expired_signal_never_retries(self):
        fetch = Mock(side_effect=self.blocked)
        with self.assertRaises(TimeoutError):
            self.gate.read(fetch,{},deadline=2)
        self.assertEqual(fetch.call_count,1)

    def test_other_errors_are_not_retried(self):
        fetch = Mock(side_effect=ValueError("invalid token"))
        with self.assertRaises(ValueError):
            self.gate.read(fetch,{})
        fetch.assert_called_once()

    def test_143_failed_calls_are_bounded(self):
        with patch("builtins.print"):
            for _ in range(143):
                with self.assertRaises(HistoryThrottle):
                    self.gate.read(Mock(side_effect=self.blocked),{},attempts=1)
        self.assertEqual(self.gate.calls,143)
        self.assertGreater(self.now,1600)
        self.assertLess(self.now,2000)

    def test_cache_does_not_hide_late_minutes(self):
        end = datetime(2026,12,21,10,29)
        start = end-timedelta(minutes=1)
        api = Mock()
        bar = [end.isoformat(),100,100,100,100,1]
        api.getCandleData.side_effect = [self.ok,dict(status=True,data=[bar])]
        feed = Feed(api,Mock())
        with patch("src.growth.feed.history",self.gate):
            self.assertFalse(feed.candles("1",start,end))
            for _ in range(2):
                self.assertIn(end,feed.candles("1",start,end))
        self.assertEqual(api.getCandleData.call_count,2)

    def test_five_minute_schedule(self):
        start = datetime(2026,12,21,9,15)
        self.assertEqual(len({f1_boundary(start+timedelta(seconds=i)) for i in range(3600)}),12)
        self.assertEqual(f1_boundary(start+timedelta(minutes=4,seconds=59)),start)
