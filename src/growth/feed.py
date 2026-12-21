"""Read-only SmartAPI histories. Never reconstruct missing prices."""
from datetime import datetime, timedelta
from itertools import groupby
from pathlib import Path
import time
from math import isfinite

import pandas as pd

from src.data.real_option_feed import ensure_scrip_master, SCRIP_MASTER_PATH
from src.strategies.nifty_cond60 import signals
from src.utils.market_calendar import get_next_trading_day
from . import model as gm
from src.data.history_gate import history
from .paper_depth import ist_now
from .tape import Tape
from .stream_minutes import StreamMinutes

MIN = timedelta(minutes=1)


def minute(t):
    return t.hour * 60 + t.minute - 555


def universe(day, nifty):
    name = "NIFTY" if nifty else "BANKNIFTY"
    rows = ensure_scrip_master(max_age_hours=16, name=name)
    if time.time() - Path(SCRIP_MASTER_PATH).stat().st_mtime > 16*3600:
        raise ValueError("old master")
    chain = {}
    for r in rows:
        expiry = datetime.strptime(r["expiry"], "%d%b%Y").date()
        if expiry >= day and r["exch_seg"] == "NFO":
            key = int(float(r["strike"])/100), r["symbol"][-2:]
            chain.setdefault(expiry, {})[key] = (str(r["token"]),int(r["lotsize"]),r["symbol"])
    expiry = sorted(chain)[int(nifty)]
    dte = (expiry-day).days
    if not (5<=dte<=21 if nifty else 1<=dte<=10 and get_next_trading_day(day)<=expiry):
        return {}
    return {key:(*v,expiry.isoformat()) for key,v in chain[expiry].items()}


class Feed:
    def __init__(self,api,depth):
        self.fetch = api.getCandleData
        self.depth = depth
        self.deadline = None
        self.cache = {}
        self.nifty_cache = {}
        self.chains = {}
        self.prefix = {}
        self.tape = Tape(depth,self.download) if isinstance(depth.minutes,StreamMinutes) else None

    def candles(self, token, start, end, exchange="NFO"):
        key = (exchange,token,start,end)
        if key in self.cache:
            return self.cache[key]
        if self.tape:
            if exchange=="NSE":
                # Session prefixes are immutable. A late first scan or shift
                # change needs a single backfill, then only the new tail.
                prefix = self.prefix.setdefault((token,start),{})
                left = max(prefix)+MIN if prefix else start
                if left<=end:
                    rows = self.tape.read(token,left,end,exchange,self.deadline)
                    today = max(left,end.replace(hour=9,minute=15))
                    if any(today+i*MIN not in rows for i in range(minute(end)-minute(today)+1)):
                        raise ValueError("incomplete spot interval")
                    if not prefix and (len(rows)<(3000 if token=="99926000" else 375)
                                       or get_next_trading_day(max(t.date() for t in rows
                                           if t.date()<end.date()))!=end.date()):
                        raise ValueError("incomplete prior history")
                    if not prefix:
                        prior = max(t.date() for t in rows if t.date()<end.date())
                        if sum(t.date()==prior for t in rows)!=375:
                            raise ValueError("incomplete prior session")
                    prefix.update(rows)
                return {t:r for t,r in prefix.items() if t<=end}
            ordered = self.tape.read(token,start,end,exchange,self.deadline)
        else:
            ordered = self.download(token,start,end,exchange,self.deadline)
        if end in ordered and ordered[end][4]>0 and exchange=="NFO":
            self.cache = {k:v for k,v in self.cache.items() if k[-1]>=end-MIN}
            self.cache[key] = ordered
        return ordered

    def download(self, token, start, end, exchange, deadline):
        payload = dict(exchange=exchange,symboltoken=str(token),interval="ONE_MINUTE",
                       fromdate=start.strftime("%Y-%m-%d %H:%M"),todate=end.strftime("%Y-%m-%d %H:%M"))
        # A cooldown must not park the serial option worker while healthy
        # contracts already have usable WebSocket bars.
        if deadline is None:
            deadline = time.monotonic()+2.5
        result = history.read(self.fetch,payload,deadline=deadline,attempts=1)
        if not result or not result.get("status"):
            raise ConnectionError("candle feed")
        bars = {}
        for row in result.get("data") or []:
            t = datetime.fromisoformat(row[0]).replace(tzinfo=None)
            if start<=t<=end and 0<=minute(t)<375:
                o,h,l,c,v = map(float,row[1:6])
                if not all(map(isfinite,(o,h,l,c,v))) or t in bars or not 0<l<=min(o,c)<=max(o,c)<=h or not v>=0:
                    raise ValueError("invalid candle")
                bars[t] = (o,h,l,c,v)
        return dict(sorted(bars.items()))

    def prepare(self, now, held):
        # Seed before the first signal of each shift. Never use a forming bar.
        end = now.replace(second=0,microsecond=0)-2*MIN
        for token,days in (("99926000",25),("99926009",8)):
            if minute(end)<0 or (days==8 and (now.hour<13 or not self.chains.get(False))):
                continue
            start = end.replace(hour=9,minute=15)-timedelta(days=days)
            if not self.prefix.get((token,start)):
                self.tape.next_probe = time.monotonic()+60
                self.deadline = time.monotonic()+1
                try:
                    self.candles(token,start,end,"NSE")
                except Exception as exc:
                    print("Prefix deferred",token,type(exc).__name__)
                finally:
                    self.deadline = None
                return
        self.tape.probe(now,held)

    def nifty(self,end):
        if end in self.nifty_cache:
            return self.nifty_cache[end]
        data = self.candles("99926000",end.replace(hour=9,minute=15)-timedelta(days=25),end,"NSE")
        if (end not in data or len(data)<3000 or
                sum(t.date()==end.date() for t in data)!=minute(end)+1):
            raise ValueError("missing NIFTY history")
        frame = pd.DataFrame([(t,r[3]) for t,r in data.items()],columns=["timestamp","close"])
        computed = signals(frame,pd.Timestamp(end+MIN))
        self.nifty_cache = {end:computed}
        return computed

    def scan(self,end,slot):
        # Only this serial history worker owns the deadline. Never hold the
        # live exit monitor while waiting for a retry.
        self.deadline = time.monotonic() + (end+2*MIN-ist_now()).total_seconds()
        try:
            return self._scan(end,slot)
        finally:
            self.deadline = None

    def expired(self,end):
        return ist_now()>=end+2*MIN

    def _scan(self,end,slot):
        nifty = slot=="NIFTY"
        m = minute(end)
        if nifty:
            side,spot = self.nifty(end).get(end,(None,None))
            if not side:
                return
        if nifty not in self.chains:
            self.chains[nifty] = universe(end.date(),nifty)
        chain = self.chains[nifty]
        if not chain:
            return
        cache = {}
        def history(key):
            if key not in cache:
                if self.expired(end):
                    raise TimeoutError("signal expired")
                token = chain[key][0]
                if self.tape:
                    self.tape.watch(token,chain[key][1])
                else:
                    self.depth.subscribe([token])
                rows = self.tape.buffer(token,end) if self.tape and slot=="Buffer" else None
                if not rows:
                    rows = self.candles(token,end-(60 if slot=="Buffer" else 4)*MIN,end)
                # Angel historical NFO volume is lots. Depth quantities already use units.
                lot = chain[key][1]
                if any(not r[4].is_integer() for r in rows.values()):
                    raise ValueError("fractional contracts")
                cache[key] = {minute(t):(*r[:4],r[4]*lot) for t,r in rows.items()}
            return cache[key]
        if not nifty:
            rows = self.candles("99926009",end.replace(hour=9,minute=15)-timedelta(days=8),end,"NSE")
            bars = {minute(t):r for t,r in rows.items() if t.date()==end.date()}
            prior = max(t.date() for t in rows if t.date()<end.date())
            prev = [r for t,r in rows.items() if t.date()==prior]
            if len(bars)!=m+1 or len(prev)!=375 or get_next_trading_day(prior)!=end.date():
                raise ValueError("missing BankNIFTY minutes")
            spot = bars[m][3]
            def quote(k,s,i):
                r = history((k,s)).get(i)
                return r[3] if r and r[4]>0 else 0
            side = gm.bank_signal(slot,bars,(max(r[1] for r in prev),min(r[2] for r in prev)),quote)
            if not side:
                return
        ranked = [(gm.rank(slot,side,spot,k),k) for k,s in chain if s==side]
        ordered = sorted((rank,k) for rank,k in ranked if rank is not None)
        for _,group in groupby(ordered,key=lambda x:x[0]):
            eligible = []
            for _,k in group:
                token,lot,symbol,expiry = chain[k,side]
                data = history((k,side))
                if m not in data:
                    # An absent near strike cannot be treated as unaffordable.
                    raise ValueError("unconfirmed signal minute")
                price,v = data[m][3:]
                if gm.eligible(slot,price,v,lot):
                    liq = min(data[i][4] if i in data else 0 for i in range(m-4,m+1))
                    eligible.append(dict(token=token,lot=lot,symbol=symbol,expiry=expiry,side=side,
                                         strike=k,price=price,v=v,liq=liq,slot=slot))
            if eligible:
                return min(eligible,key=lambda x:(-x["v"],x["strike"]))

    def completed(self,token,start,end,nifty):
        bars = self.candles(token,start,end)
        if end not in bars and ist_now()<end+MIN+timedelta(seconds=12):
            raise ValueError("candle not published")
        # Opposite signals only become actionable at a completed clock boundary.
        crosses = self.nifty(end) if nifty and any(t.minute in (29,59) for t in bars) else {}
        return bars,crosses
