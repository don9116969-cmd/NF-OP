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

    def test_retry_only_unconfirmed_reports(self):
        import os
        saved={"day":watch.DAYS[0],"accepted":True,"report":"audit"}
        with patch.dict(os.environ,MODE="close"),patch.object(watch,"dt",wraps=dt) as clock, \
                patch.object(watch,"previous_report",return_value=saved),patch.object(watch,"deliver") as deliver:
            clock.datetime.now.return_value=dt.datetime(2026,12,22,18,20,tzinfo=watch.IST)
            clock.time=dt.time
            watch.main()
            deliver.assert_not_called()
            saved["accepted"]=False
            watch.main()
            deliver.assert_called_once_with(saved)

    def test_record_only_after_telegram_acceptance(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"audit.json"
            with patch.object(watch,"Path",return_value=path),patch.object(watch,"notify",side_effect=[RuntimeError(),None]):
                record=dict(report="audit",day=watch.DAYS[0])
                with self.assertRaises(RuntimeError):
                    watch.deliver(record)
                self.assertFalse(json.loads(path.read_text())["accepted"])
                watch.deliver(record)
                self.assertTrue(json.loads(path.read_text())["accepted"])
