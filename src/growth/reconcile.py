"""After-close comparison only. No order, polling or paper-ledger writes."""
import base64
import csv
import datetime as dt
import json
import os
from pathlib import Path
import time

import pandas as pd
import pyotp

from . import model
from .feed import Feed, MIN, minute
from .watch import api, SLOTS
from src.data.history_gate import history
from src.data.real_option_feed import get_active_futures_contract
from src.data.smartapi_client import SmartConnect
from src.strategies.f1_hybrid import step_hybrid_f1
from src.utils.journal_manager import futures_paper_equity


class Historical(Feed):
    def __init__(self,broker,day):
        super().__init__(broker,self)
        self.day=day
        self.opening=dt.datetime.combine(day,dt.time(9,15))
        self.rows={}
        self.budget=time.monotonic()+390

    minutes=None

    def subscribe(self,tokens):
        pass

    def expired(self,end):
        return time.monotonic()>self.budget

    def candles(self,token,start,end,exchange="NFO"):
        key=(exchange,token)
        if key not in self.rows:
            for attempt in range(3):
                if self.expired(end):
                    raise TimeoutError()
                try:
                    rows=self.download(token,min(start,self.opening),self.opening+374*MIN,exchange,self.budget)
                    if not rows or (exchange=="NSE" and sum(t.date()==self.day for t in rows)!=375):
                        raise ValueError("incomplete session")
                    self.rows[key]=rows
                    break
                except Exception:
                    if attempt==2:
                        raise
                    time.sleep(2)
        return {t:r for t,r in self.rows[key].items() if start<=t<=end}


def before(day):
    sha=api(f"commits?sha=main&until={day}T02:30:00Z&per_page=1")[0]["sha"]
    def read(name):
        return json.loads(base64.b64decode(api(f"contents/data/{name}.json?ref={sha}")["content"]))
    return read("growth")["growth"],read("active_positions").get("f1"),read("futures_state")


def futures(feed,prior,cursor,issues):
    day=str(feed.day)
    contract=get_active_futures_contract(feed.day,"NIFTY")
    start=feed.opening
    end=start+350*MIN
    spot=feed.candles("99926000",start-25*dt.timedelta(days=1),end,"NSE")
    if not cursor.get("last_1m_bar"):
        raise ValueError("missing F1 cursor")
    # The 15:05 checkpoint leaves four prior-session boundaries to replay.
    left=min(start,dt.datetime.fromisoformat(cursor["last_1m_bar"])+MIN)
    fut=feed.candles(str(contract["token"]),left,end)
    if sum(t>=start for t in fut)!=351 or len(spot)<3000 or (prior and prior["symbol"]!=contract["symbol"]):
        raise ValueError("F1 data or roll")
    def frame(rows):
        return pd.DataFrame([(t,*r) for t,r in rows.items()],
                            columns=["timestamp","open","high","low","close","volume"])
    path=Path("data/futures_journal.csv")
    closed=[]
    if path.exists():
        with path.open(encoding="utf-8-sig") as f:
            closed=[r for r in csv.DictReader(f) if r["exit_date"]==day and r.get("record_type","forward_paper")=="forward_paper"]
    equity=futures_paper_equity()-sum(float(r["net_pnl"]) for r in closed)
    pos,opened,exited,last,_=step_hybrid_f1(frame(fut),prior,cursor["last_1m_bar"],
        cursor.get("last_15m_bar"),end,contract,frame(spot),equity)
    actual=json.loads(Path("data/active_positions.json").read_bytes()).get("f1")
    def entry(p):
        return (str(p["entry_time"])[-8:],p["direction"],float(p["entry_p"]),int(p["lots"]))
    def exit_key(p):
        return (p["exit_time"],p["direction"],float(p["exit_p"]))
    if ([entry(p) for p in opened]!=[entry(p) for p in closed+([actual] if actual else []) if p["entry_date"]==day]
        or [exit_key(p) for p in exited]!=[exit_key(p) for p in closed]
        or bool(pos)!=bool(actual) or last!=end or (pos and abs(pos["sl_p"]-actual["sl_p"])>.01)):
        issues.append("F1 entry, exit, stop or cursor mismatch")
    return f"F1 · replay {len(opened)} entries / {len(exited)} exits"


def check_exit(feed,p,old,issues):
    day=str(feed.day)
    slot=p["strategy"]
    start=max(feed.opening,dt.datetime.fromisoformat(p["entry"]))
    end=feed.opening+374*MIN
    rows=feed.candles(p["token"],start,end)
    if p["entry"][:10]<day:
        q=old["positions"][slot].copy()
        if q["fill"]!=p["fill"]:
            raise ValueError("position mismatch")
    else:
        q=dict(strategy=slot,entry=p["entry"],expiry=p["expiry"],ep=p["ep"],stop=p["ep"]*(1-model.SL[slot]),
               target=p["target"],state="stop",pending="",last="",bars=0,peak=0.,mae=0.,dip=0,recovered=False)
    crosses=feed.nifty(end) if slot=="NIFTY" else {}
    actual=p.get("exit","")
    expected=None
    for t,r in rows.items():
        if r[4]<=0:
            continue
        stamp=t.isoformat(" ",timespec="minutes")
        if actual and stamp>actual:
            break
        if q["pending"] or model.timed(q,day,minute(t)):
            expected=t
            break
        h,l,c=r[1:4]
        if stamp==p["entry"]:
            h,l,c=p["first_high"],p["first_low"],p["first_close"]
        if model.barrier(q,l,h):
            expected=t
            break
        model.advance(q,stamp,h,l,c,crosses.get(t,(p["side"],))[0]!=p["side"])
        if q["pending"]:
            expected=t+MIN
            break
    if expected and (not actual or dt.datetime.fromisoformat(actual)>expected+MIN):
        issues.append(f"{slot} possible late/missing exit near {expected:%H:%M}")
    if actual and not expected:
        issues.append(f"{slot} exit {actual[-5:]} requires bid evidence")
    if not rows or (not actual and max(rows)<end-2*MIN):
        issues.append(slot+" exit coverage incomplete")


def replay(day,state,checks,issues):
    old,pos,cursor=before(day)
    key=os.environ
    broker=SmartConnect(api_key=key["ANGEL_API_KEY"],timeout=8)
    auth=broker.generateSession(key["ANGEL_CLIENT_CODE"],key["ANGEL_PASSWORD"],
                                pyotp.TOTP(key["ANGEL_TOTP_SECRET"]).now())
    if not auth or not auth.get("data"):
        raise ConnectionError("audit login")
    feed=Historical(broker,day)
    try:
        checks.append(futures(feed,pos,cursor,issues))
    except Exception as exc:
        issues.append("F1 unverified · "+type(exc).__name__)
    book=state["growth"]
    trades=book["history"]+list(book["positions"].values())
    for slot in model.SLOTS:
        slots=[i for i,s in SLOTS.items() if s==slot]
        filled=[p for p in trades if p["strategy"]==slot and p["entry"][:10]==str(day)]
        verified=candidates=blocks=0
        valid_times={(feed.opening+(i+1)*MIN).isoformat(" ",timespec="minutes") for i in slots}
        if any(p["entry"] not in valid_times for p in filled):
            issues.append(slot+" entry outside decision window")
        for i in slots:
            end=feed.opening+i*MIN
            stamp=end.isoformat(" ",timespec="minutes")
            result=state.get("audit",{}).get(stamp,"missed")
            actual=[p for p in filled if p["entry"]==(end+MIN).isoformat(" ",timespec="minutes")]
            try:
                candidate=feed._scan(end,slot)
                verified+=1
                candidates+=int(bool(candidate))
                if actual:
                    if (len(actual)!=1 or not candidate or actual[0]["token"]!=candidate["token"]
                            or not result.startswith("filled")):
                        issues.append(f"{slot} {stamp[-5:]} entry/contract mismatch")
                elif result.startswith("filled"):
                    issues.append(slot+" fill missing from ledger")
                elif candidate:
                    if result=="blocked by limits or depth" or result.startswith("blocked · "):
                        blocks+=1
                    else:
                        issues.append(f"{slot} {stamp[-5:]} candidate without fill · {result}")
            except Exception as exc:
                issues.append(f"{slot} {stamp[-5:]} unverified · {type(exc).__name__}")
        for p in trades:
            if p["strategy"]==slot and p.get("exit",str(day))[:10]==str(day):
                try:
                    check_exit(feed,p,old,issues)
                except Exception as exc:
                    issues.append(slot+" exit unverified · "+type(exc).__name__)
        checks.append(f"{slot} · {verified}/{len(slots)} scans · {candidates} eligible · {len(filled)} fills · {blocks} blocked")
    if history.throttles:
        issues.append(f"Separate audit requests throttled {history.throttles} times")
