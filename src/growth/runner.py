"""GitHub paper sessions. No order client is exposed to the engine."""
import argparse
import copy
import os
import time
import pyotp

from src.data.smartapi_client import SmartConnect
from src.utils.market_calendar import is_trading_day
from .state import Store,load,initial
from .engine import Engine
from .paper_depth import MarketDepth,ist_now
from .telegram import Telegram,report


def run(session,unified=False):
    now = ist_now()
    day = now.date()
    stop = now.replace(hour=11 if session=="am" else 15,minute=40 if session=="am" else 31,
                       second=0,microsecond=0)
    if not is_trading_day(day) or now>=stop:
        print("Outside scheduled session")
        return
    state = load()
    futures = None
    if unified:
        from .unified import CombinedStore,Futures,snapshot
        os.environ["NFOP_UNIFIED"] = "1"
        os.environ["GROWTH_OPTIONS"] = "1"
    first_start = (session=="pm" and os.getenv("INITIAL_START_DATE")==str(day)
                   and state==initial())
    if unified:
        state["mode"] = "unified"
    state["health"] = "Connecting"
    state.pop("entry_pause",None)
    state.pop("history_requests",None)
    state["scan_errors"] = {k:v for k,v in state.get("scan_errors",{}).items() if k.startswith(str(day))}
    state.pop("f1",None)
    telegram = Telegram(lambda:copy.deepcopy(state))
    store = (CombinedStore if unified else Store)(telegram.send)
    handoff = state.get("handoff","")
    if session=="am":
        state["handoff"] = ""
    state["audit"] = {k:v for k,v in state.get("audit",{}).items() if k.startswith(str(day))}
    depth = None
    try:
        api_key,client = os.environ["ANGEL_API_KEY"],os.environ["ANGEL_CLIENT_CODE"]
        for attempt in range(3):
            try:
                api = SmartConnect(api_key=api_key,timeout=8)
                code = pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"]).now()
                auth = api.generateSession(client,os.environ["ANGEL_PASSWORD"],code)["data"]
                depth = MarketDepth(api)
                depth.start(api_key,client,auth["jwtToken"],auth["feedToken"])
                break
            except Exception:
                if attempt==2:
                    raise RuntimeError("market data login failed") from None
                time.sleep(32)
        if unified:
            futures = Futures(api,store,day,telegram.send)
            state["f1"] = snapshot(futures.trader)
            if state["shadow"]["positions"]:
                telegram.send("Existing shadow holdings are exit-only until flat.")
        engine = Engine(state,store,telegram.send,api,depth)
        if futures:
            futures.tape = engine.feed.tape
        warm = engine.warm(day)
        if first_start:
            state["initial_start"] = now.isoformat()
        if session=="pm" and handoff!=str(day) and not first_start:
            engine.paused = True
            telegram.send("Missing morning handoff. Managing recorded exits only. Review the morning run and ledger.")
        if engine.paused:
            telegram.send("New entries paused")
        state["entry_pause"] = engine.paused
        label = "First start · missed signals skipped" if first_start else ("Morning" if session=="am" else "Handoff")
        opening = (report(state,"/status",day) if unified else
                   report(state,"/portfolio",day)+"\n"+report(state,"/positions",day))
        engine.notify(str(day)+session,f"{label} · {ist_now():%H:%M} IST\n"+opening)
        last_status = None
        errors = 0
        while ist_now()<stop:
            try:
                engine.step(ist_now())
                if futures and warm.done():
                    futures.tick(state,ist_now())
                status = (telegram.polling,telegram.delivered,telegram.replied,telegram.confirmed.copy())
                if status!=last_status:
                    state["telegram"] = dict(polling=status[0],delivered=status[1],replied=status[2],commands=status[3])
                    store.save(state)
                    last_status = status
                errors = 0
            except Exception as exc:
                engine.notify(str(day)+type(exc).__name__,"Monitor error · "+type(exc).__name__)
                errors += 1
                if errors>=10:
                    raise
                time.sleep(1)
            time.sleep(.2)
        if futures:
            futures.close(state)
            futures = None
        if session=="pm":
            engine.summaries(day)
            if not unified:
                telegram.send(("/equity",copy.deepcopy(state)))
        else:
            state["handoff"] = str(day)
        engine.worker.shutdown(wait=False,cancel_futures=True)
    except Exception as exc:
        telegram.send("Paper runner failed · "+type(exc).__name__+" · inspect Actions")
        raise RuntimeError(type(exc).__name__) from None
    finally:
        if futures:
            futures.close(state)
        if depth:
            depth.close()
        store.save(state)
        store.flush()
        telegram.messages.join()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session",choices=["am","pm"],required=True)
    parser.add_argument("--unified",action="store_true")
    args = parser.parse_args()
    run(args.session,args.unified)
