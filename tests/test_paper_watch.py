import datetime as dt
import unittest
from unittest.mock import patch
from src.growth import watch
from src.growth.reconcile import Historical


class WatchTests(unittest.TestCase):
    def test_expired_and_incomplete_are_distinct(self):
        now=dt.datetime(2026,12,22,10,10)
        state={"health":"2026-12-22 10:00 IST","telegram":{"polling":True},
               "f1":{"cursor":"2026-12-22T10:00:00"}}
        self.assertEqual(watch.health(state,now),["NIFTY unresolved 09:29"])
        state["audit"]={"2026-12-22 09:29":"no qualified setup"}
        self.assertEqual(watch.health(state,now),[])
        self.assertTrue(watch.health(state,now+dt.timedelta(minutes=15)))

    def test_log_matching_and_active_broker_guard(self):
        def get(path,raw=False):
            if "workflows" in path:
                return {"workflow_runs":[dict(id=2,head_branch="main",head_sha="abc",status="in_progress")]}
            if path.endswith("logs"):
                return b"Telegram command received 10\nTelegram command accepted 11\n[History] throttled\n[Feed]"
            return {"jobs":[dict(id=4,status="completed",conclusion="success",
                            steps=[dict(name="Monitor read-only market data",conclusion="success")])]}
        with patch.object(watch,"api",get):
            evidence,issues,active=watch.logs(watch.DAYS[0])
        self.assertTrue(active)
        self.assertTrue(any("command" in i for i in issues))
        self.assertEqual(evidence[0]["throttles"],1)

    def test_closed_replay_limits_data_to_requested_interval(self):
        class ReadOnly:
            def getCandleData(self,params):
                raise AssertionError()
        feed=Historical(ReadOnly(),dt.date(2026,12,22))
        t=feed.opening
        later=t+dt.timedelta(minutes=1)
        feed.rows["NFO","12"]={t:(),later:()}
        self.assertEqual(feed.candles("12",t,t),{t:()})
        self.assertIsNone(feed.tape)

    def test_no_message_outside_dates(self):
        with patch.object(watch,"DAYS",()),patch.object(watch,"notify") as send:
            watch.main()
            send.assert_not_called()
