"""Offline stream acceptance checks using recorded minute bars and wire fixtures."""
import csv
from datetime import datetime, timedelta
from pathlib import Path
import struct
import unittest
from unittest.mock import Mock, patch

from src.growth.feed import Feed, MIN
from src.growth.paper_depth import MarketDepth, IST
from src.growth.stream_minutes import SPOT, BANK
from src.data.history_gate import HistoryThrottle


class TestStreamRouting(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.depth = MarketDepth(self.api)
        self.feed = Feed(self.api,self.depth)
        self.tape = self.feed.tape
        self.stream = self.depth.minutes
        self.t = datetime(2026,12,21,10,29)

    def recorded(self, name):
        # Frozen from the three checked-in real CSVs at 73e392b. The
        # rolling futures file is replaced on expiry. Only use the final open.
        with Path(__file__).with_name("stream_recorded.csv").open() as f:
            return {datetime.fromisoformat(r[1]):tuple(map(float,r[2:7])) for r in csv.reader(f)
                    if r[0]==name}

    def seed(self, token, name, lot):
        rows = self.recorded(name)
        self.assertEqual(len(rows),6)
        for t,(o,h,l,c,v) in rows.items():
            self.stream.closed[token][t] = (o,h,l,c,v*lot,None)
        _,_,_,c,v = rows[self.t]
        self.stream.reconcile(token,[(self.t,c,v*lot)],lot)
        return rows

    def test_both_index_wire_routes_and_silent_gap(self):
        for token in (BANK,SPOT):
            for i in range(-1,61):
                t = self.t+timedelta(seconds=i)
                msg = struct.pack("<BB25sqqq",1,1,token.encode(),i,
                                  int(t.replace(tzinfo=IST).timestamp()*1000),2558135)
                self.assertEqual(self.stream.packet(msg,t,IST),token)
            self.assertEqual(self.tape.read(token,self.t,self.t,"NSE")[self.t][3],25581.35)
            self.stream.observe(token,self.t+2*MIN,25581.35,0,self.t+2*MIN,None)
            self.assertIsNone(self.stream.lookup(token,self.t+MIN,self.t+MIN))
        self.api.getCandleData.assert_not_called()

    def test_real_f1_boundaries_and_bank_stream_no_history(self):
        for token,name,lot in ((SPOT,"nifty",1),("58875","nifty_fut",65),(BANK,"banknifty",1)):
            if lot>1:
                self.tape.watch(token,lot)
            rows = self.seed(token,name,lot)
            now = self.t+MIN
            bar = rows[now]
            self.stream.closed[token].pop(now)
            self.stream.current[token] = dict(valid=True,minute=now,prices=bar[:4],total=bar[4]*lot,base=0)
            with patch("src.growth.tape.ist_now",return_value=now):
                got = self.tape.f1(dict(symboltoken=token,exchange="NFO" if lot>1 else "NSE",
                                        fromdate=str(now-5*MIN),todate=str(now)))["data"]
            self.assertEqual(len(got),6)
            for t,*values in got:
                self.assertEqual(tuple(values),rows[datetime.fromisoformat(t)])
        self.api.getCandleData.assert_not_called()

    def test_scale_and_reconnect(self):
        self.tape.watch("58875",65)
        rows = self.seed("58875","nifty_fut",65)
        t = self.t
        self.tape.download = Mock(return_value={t:rows[t]})
        self.stream.reconcile("58875",[(t,rows[t][3],-1)],65)
        self.assertEqual(self.tape.read("58875",t,t,"NFO")[t],rows[t])
        self.tape.download.assert_called_once()
        self.stream.reset()
        self.tape.download.side_effect = HistoryThrottle()
        with self.assertRaises(HistoryThrottle):
            self.tape.read("58875",t,t,"NFO")
        self.assertFalse(self.stream.scale)

    def test_all_option_scans_route_and_normalize_once(self):
        t = self.t
        for slot in ("NIFTY","E4","BN1","Buffer"):
            n = slot=="NIFTY"
            t = self.t if n else self.t.replace(hour=9,minute=15)+{"BN1":354,"E4":339,"Buffer":359}[slot]*MIN
            chain = {}
            for k in (24900,25000,25100):
                for side in ("CE","PE"):
                    token = str(k+int(side=="PE"))
                    chain[k,side] = token,65,"fixture","2026-12-29"
                    for i in range(61):
                        self.stream.closed[token][t-i*MIN] = (90.,91.,89.,90.,6500,None)
                    self.stream.reconcile(token,[(t,90.,6500)],65)
            self.feed.chains[n] = chain
            self.feed.nifty = lambda end:{end:("CE",25000)}
            prior = t.replace(day=18,hour=9,minute=15)
            start = t.replace(hour=9,minute=15)
            self.feed.prefix[BANK,start-timedelta(days=8)] = {
                **{prior+i*MIN:(24900,24950,24800,24900,0) for i in range(375)},
                **{start+i*MIN:(24500,25000,24490,24500+500*i/359,0) for i in range(360)}}
            with patch("src.growth.feed.ist_now",return_value=t+MIN):
                result = self.feed.scan(t,slot)
                self.assertEqual(result["liq"],6500)
                self.assertEqual(result["slot"],slot)
        self.api.getCandleData.assert_not_called()

    def test_f1_repair_missing_interior_minute_cannot_advance(self):
        self.tape.download = Mock(return_value={self.t:(1.,1.,1.,1.,0.)})
        with self.assertRaises(ConnectionError):
            self.tape.f1(dict(symboltoken=SPOT,exchange="NSE",
                              fromdate=str(self.t-2*MIN),todate=str(self.t)))

    def test_slow_full_request_cannot_block_live_quote(self):
        import threading
        from src.growth.paper_depth import Depth
        started,release = threading.Event(),threading.Event()
        def wait(*args):
            started.set()
            release.wait(4)
            raise RuntimeError("429")
        self.api.getMarketData.side_effect = wait
        self.depth.waiting["58875"] = -100
        with patch("src.growth.paper_depth.ist_now",return_value=self.t):
            try:
                self.assertIsNone(self.depth.live_quote("58875",self.t-2*MIN))
                self.assertTrue(started.wait(2))
                q = Depth("34",self.t,((90.,65),),((91.,65),),"WS")
                self.depth.latest["34"] = q
                self.assertIs(self.depth.live_quote("34",self.t),q)
            finally:
                release.set()
                self.depth.pending_full.join(3)
            self.assertEqual(self.depth.rest_errors,1)

    def test_subscribe_both_grids_and_keep_held(self):
        now = self.t+timedelta(seconds=5)
        self.tape.watch("58875",65)
        for token,price in ((SPOT,25581.35),(BANK,63239.7)):
            self.stream.observe(token,now,price,0,now,None)
        self.tape.warm_grid({True:{(25600,"CE"):("11",65,"","")},
                             False:{(63200,"PE"):("22",30,"","")}},now)
        self.assertEqual(self.depth.tokens,{"58875","11","22"})

    def test_depth_throttle_does_not_repeat_on_every_tick(self):
        self.api.getMarketData.side_effect = RuntimeError("429")
        with patch.object(self.depth.condition,"wait_for",return_value=False):
            with self.assertRaises(RuntimeError):
                self.depth.snapshot("58875",self.t)
            self.assertIsNone(self.depth.snapshot("58875",self.t))
            self.api.getMarketData.assert_called_once()
