"""Unified paper wiring. No external order, data or Telegram traffic."""
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timedelta
import tempfile
import unittest
from unittest.mock import patch,Mock
from src.growth import runner
from src.growth.engine import Engine
from src.growth.state import initial,load
from src.growth.telegram import report,chart
from src.growth.unified import CombinedStore,Futures
from src.growth.paper_depth import Depth


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        self.now=datetime(2026,12,21,15,10,5)
        self.state=dict(initial(),mode="unified")
        self.state["f1"]=dict(base=350000,balance=348776.03,cursor="2026-12-21T10:30",
            history=[],position=dict(direction="SHORT",symbol="NIFTY29DEC26FUT",lots=1,
                                     entry_p=25627.6,sl_p=25684.46,cost=165000))
        self.enterContext(patch.dict(os.environ,{"STOP_PAPER":"0","GROWTH_CHECKPOINT":""}))
        self.store=Mock(failed=False)
        self.depth=Mock()
        self.api=Mock()
        self.engine=Engine(self.state,self.store,Mock(),self.api,self.depth)
        self.addCleanup(self.engine.worker.shutdown)

    def test_all_growth_windows_and_one_book(self):
        self.assertEqual(self.engine.signals,{339:"E4",354:"BN1",359:"Buffer"})
        self.assertEqual(self.engine.books,("growth",))
        with patch.object(self.engine.worker,"submit") as submit:
            for h,m,s in [(10,0,"NIFTY"),(14,55,"E4"),(15,10,"BN1"),(15,15,"Buffer")]:
                now=self.now.replace(hour=h,minute=m)
                self.engine.process(now)
                submit.assert_called_once_with(self.engine.feed.scan,now.replace(second=0)-timedelta(minutes=1),s)
                self.engine.jobs.clear()
                submit.reset_mock()

    def offer(self,s,now,price,lot):
        token=str(len(self.state["growth"]["positions"])+1)
        c=dict(slot=s,price=price,token=token,lot=lot,symbol=s+"CE",strike=60000,
               side="CE",liq=40000,expiry="2026-12-29")
        self.engine.offers[s]=(now.replace(second=0)-timedelta(minutes=1),c,now)
        self.depth.snapshot.return_value=Depth(token,now,((price-1,300),),((price,300),),"WS")
        with patch("src.growth.engine.ist_now",return_value=now):
            self.engine.enter(now)

    def test_late_buffer_result_never_enters(self):
        end = self.now.replace(minute=14,second=0)
        task = Mock()
        task.result.return_value = {"token":"59924"}
        self.engine.jobs["scan","Buffer",end] = task
        self.engine.process(end+timedelta(minutes=2))
        self.assertFalse(self.engine.offers)
        self.assertEqual(self.state["audit"]["2026-12-21 15:14"],"paused or timed out")
        self.depth.track_open.assert_not_called()

    def test_four_fills_share_one_account(self):
        for h,m,s,price,lot in [(10,0,"NIFTY",50,65),(14,55,"E4",100,30),
                                (15,10,"BN1",160,30),(15,15,"Buffer",150,30)]:
            self.offer(s,self.now.replace(hour=h,minute=m),price,lot)
        pos=self.state["growth"]["positions"]
        self.assertEqual(set(pos),{"NIFTY","E4","BN1","Buffer"})
        self.assertEqual(sum(p["premium"] for p in pos.values()),15550)
        self.assertFalse(self.state["shadow"]["positions"])
        self.assertEqual(self.state["f1"]["balance"],348776.03)

    def test_bank_slots_share_premium_ceiling(self):
        self.offer("E4",self.now.replace(hour=14,minute=55),250,30)
        self.offer("BN1",self.now,250,30)
        self.offer("Buffer",self.now.replace(minute=15),100,30)
        self.assertEqual(set(self.state["growth"]["positions"]),{"E4","BN1"})
        self.assertFalse(self.state["shadow"]["positions"])

    def test_pool_isolation_and_shadow(self):
        offer=dict(slot="BN1",price=400,token="34",lot=30,symbol="TESTCE",strike=60000,
                   side="CE",liq=40000,expiry="2026-12-29")
        self.engine.offers["BN1"]=(self.now.replace(second=0)-timedelta(minutes=1),offer,self.now)
        self.depth.snapshot.return_value=Depth("34",self.now,((399,300),),((400,300),),"WS")
        with patch("src.growth.engine.ist_now",return_value=self.now):
            self.engine.enter(self.now)
        self.assertEqual(self.state["growth"]["positions"]["BN1"]["lots"],1)
        self.assertFalse(self.state["shadow"]["positions"])
        self.assertEqual(self.state["f1"]["balance"],348776.03)
        self.assertEqual(self.state["growth"]["balance"],75000)

    def test_reply_buttons(self):
        from src.growth.telegram import command,keyboard
        self.assertEqual(command("📊 Live Status & PnL"),"/status")
        self.assertEqual(command("/positions@nfop"),"/positions")
        self.assertIsNone(command("hello"))
        for row in keyboard()["keyboard"]:
            for label in row:
                self.assertTrue(command(label))
        self.state["f1"]["position"].update(mark=25600,lot_size=65,asof="15:05")
        text=report(self.state,"/status",self.now.date())
        self.assertIn("+1,794.00",text)
        self.assertIn("15:05",text)
        self.assertIn("0 exits",text)

    def test_dashboard(self):
        for cmd in ("/status","/positions","/portfolio","/today","/weekly","/monthly","/strategies"):
            text=report(self.state,cmd,self.now.date())
            self.assertIn("F1",text)
            self.assertIn("BN-1",text)
            self.assertIn("Buffer",text)
            self.assertIn("E4",text)
        self.assertIn("SHORT",report(self.state,"/positions",self.now.date()))
        self.assertIn("423,776.03",report(self.state,"/portfolio",self.now.date()))
        self.assertTrue(chart(self.state).startswith(b"\x89PNG"))

    def test_f1_uses_same_api_and_no_extra_login(self):
        with patch("src.growth.unified.LivePaperTrader") as trader, patch("src.growth.unified.Path.exists",return_value=False):
            f=Futures(self.api,self.store,self.now.date(),Mock())
            self.assertIs(f.trader.smart_api,self.api)
            self.assertIs(self.engine.feed.fetch,self.api.getCandleData)
            trader.return_value.connect_angel_one.assert_not_called()
            trader.return_value.run_live_loop.assert_not_called()
            f.close(self.state)

    def test_one_login_listener_and_connection(self):
        t=self.now.replace(hour=11,minute=39)
        times=iter([t]*5)
        auth=Mock()
        auth.generateSession.return_value={"data":{"jwtToken":"test","feedToken":"test"}}
        with patch.dict(os.environ,dict(ANGEL_API_KEY="test",ANGEL_CLIENT_CODE="test",
                        ANGEL_PASSWORD="test",ANGEL_TOTP_SECRET="JBSWY3DPEHPK3PXP")), \
             patch.object(runner,"SmartConnect",return_value=auth), \
             patch.object(runner,"MarketDepth") as depth, patch.object(runner,"Telegram") as bot, \
             patch.object(runner,"load",return_value=self.state), patch.object(Engine,"warm"), \
             patch.object(runner,"ist_now",side_effect=lambda:next(times,t+timedelta(minutes=2))), \
             patch("src.growth.unified.Futures") as f,patch("src.growth.unified.CombinedStore"), \
             patch("src.growth.unified.snapshot",return_value=self.state["f1"]):
            runner.run("am",unified=True)
            self.assertEqual(self.state["handoff"],str(t.date()))
            auth.generateSession.assert_called_once()
            depth.assert_called_once_with(auth)
            depth.return_value.start.assert_called_once()
            bot.assert_called_once()
            self.assertIs(f.call_args.args[0],auth)
            f.return_value.close.assert_called_once()

    def test_atomic_cloud_checkpoint_in_local_repository(self):
        here=Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                def git(*args):
                    return subprocess.run(["git",*args],check=True,capture_output=True).stdout
                git("init","-b","main")
                git("init","--bare","remote.git")
                git("config","user.name","test")
                git("config","user.email","test@example.invalid")
                git("config","core.autocrlf","false")
                git("remote","add","origin",str(Path(tmp)/"remote.git"))
                Path("data").mkdir()
                Path("data/growth.json").write_text(json.dumps(initial()))
                Path("data/futures_state.json").write_text('{"cursor":1}')
                store=CombinedStore(Mock())
                store.save(self.state)
                store.sync()
                self.assertTrue(store.done.is_set())
                self.assertEqual(load()["mode"],"unified")
                files=git("--git-dir=remote.git","ls-tree","--name-only","-r","main").decode()
                self.assertEqual(set(files.splitlines()),{"data/growth.json","data/futures_state.json"})
                def peer(name,content):
                    Path(name).write_text(content)
                    git("add",name)
                    git("commit","-m","peer")
                    git("push","origin","HEAD:main")
                git("clone","-b","main","remote.git","peer")
                os.chdir("peer")
                git("config","user.name","peer")
                git("config","user.email","peer@example.invalid")
                peer("code.txt","upgrade")
                os.chdir(tmp)
                for i in (2,3):
                    Path("data/futures_state.json").write_text(str(i))
                    store.sync()
                    self.assertFalse(Path("code.txt").exists())
                    self.assertEqual(git("--git-dir=remote.git","show","main:code.txt"),b"upgrade")
                    self.assertEqual(git("--git-dir=remote.git","show","main:data/futures_state.json"),str(i).encode())
                os.chdir("peer")
                git("pull","--ff-only")
                peer("data/futures_state.json","other")
                os.chdir(tmp)
                Path("data/futures_state.json").write_text("4")
                with self.assertRaisesRegex(RuntimeError,"Another writer"):
                    store.sync()
            finally:
                os.chdir(here)
