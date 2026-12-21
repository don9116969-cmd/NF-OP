"""Single NF-OP paper process. F1 and options never share buying power."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import csv
import json
import os
import tempfile
from pathlib import Path
import subprocess
import threading
import time

import pandas as pd

from config import config
from daily_result_checker import CANDLE_FILE, sync_and_update_candles, sync_futures_candles
from live_paper_trader import LivePaperTrader, f1_boundary
from src.utils.journal_manager import load_futures_state, futures_paper_equity
from src.utils.git_sync import LIVE_STATE_FILES
from src.notifications.notifier import retry_pending_alerts
from .paper_depth import ist_now
from .state import Store, PATH, blob



class CombinedStore(Store):
    """Only one publisher. Commit the F1 journal, position and cursor together."""
    def __init__(self, warn):
        self.lock = threading.Lock()
        self.done = threading.Event()
        super().__init__(warn)

    def save(self,state,publish=True):
        if publish:
            self.done.clear()
        super().save(state,publish)

    def sync(self):
        def git(*args,env=None,data=None):
            return subprocess.run(["git",*args],check=True,capture_output=True,
                                  env=env,input=data,timeout=35).stdout
        with self.lock:
            files = [str(PATH),*LIVE_STATE_FILES,"data/nifty_1min_real.csv","data/nifty_fut_1min_real.csv"]
            if not hasattr(self,"published"):
                try:
                    self.published = git("rev-parse","--verify","HEAD").strip()
                except subprocess.CalledProcessError:  # new local test repository
                    self.published = None
            git("add","--",*[f for f in files if Path(f).exists()])
            sha = git("rev-parse",":data/growth.json").decode().strip()
            if git("diff","--cached","--name-only"):
                git("commit","-m","Unified paper checkpoint [skip ci]")
        # A code push must not replace running modules or the paper book.
        head = git("rev-parse","HEAD").strip()
        try:
            git("push","origin","HEAD:main")
            self.published = head
        except subprocess.CalledProcessError:
            if not self.published:
                raise
            git("fetch","--no-tags","origin","main")
            remote = git("rev-parse","FETCH_HEAD").strip()
            def snapshot_at(ref):
                return git("ls-tree","-z",ref.decode(),"--",*files)
            ours = snapshot_at(head)
            theirs = snapshot_at(remote)
            if theirs==ours:
                self.published = remote
            elif theirs!=snapshot_at(self.published):
                raise RuntimeError("Another writer changed paper data")
            else:
                # Overlay only tracked state on the new main in an isolated index.
                with tempfile.TemporaryDirectory() as tmp:
                    env = dict(os.environ,GIT_INDEX_FILE=str(Path(tmp)/"index"))
                    git("read-tree",remote.decode(),env=env)
                    git("update-index","-z","--index-info",env=env,data=ours)
                    tree = git("write-tree",env=env).decode().strip()
                tip = git("commit-tree",tree,"-p",remote.decode(),"-m",
                          "Unified paper checkpoint [skip ci]").strip()
                git("push","origin",tip.decode()+":main")
                self.published = tip
        self.last = sha
        if not self.dirty.is_set():
            self.done.set()

    def flush(self):
        if self.cloud:
            self.done.clear()
            self.dirty.set()
            if not self.done.wait(110) or self.last!=blob(self.path.read_bytes()):
                raise RuntimeError("Unified checkpoint failed, inspect recovery artifact")


def snapshot(trader):
    path = Path("data/futures_journal.csv")
    rows = []
    if path.exists():
        with path.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("record_type","forward_paper")=="forward_paper":
                    rows.append(dict(exit=r.get("exit_date") or r["date"],net=float(r["net_pnl"]),
                                     symbol=r["symbol"],direction=r["direction"]))
    pos = trader.active_positions.get("f1")
    fields = ("symbol","direction","entry_p","sl_p","lots","lot_size","cost","stop_stage","peak_pts")
    return dict(balance=futures_paper_equity(),base=config.FUTURES_INITIAL_CAPITAL,
                cursor=load_futures_state().get("last_1m_bar"),history=rows,
                position={k:pos.get(k) for k in fields} if pos else None)


class Futures:
    """Use the legacy F1 decision and rollover methods against the shared API."""
    def __init__(self,api,store,day,send):
        self.store,self.send = store,send
        self.trader = LivePaperTrader("futures")
        self.trader.smart_api = api
        self.trader.init_today_state(day)
        if Path("data/active_positions.json").exists():
            raw = json.loads(Path("data/active_positions.json").read_bytes())
            if bool(raw.get("f1"))!=bool(self.trader.active_positions.get("f1")):
                raise ValueError("F1 position did not restore")
        self.pool = ThreadPoolExecutor(1)
        self.job = None
        self.boundary = None
        self.next_try = self.alert_retry = 0
        self.lagging = False
        self.tape = None

    def cycle(self,day):
        api = self.trader.smart_api
        with self.store.lock:
            spot = sync_and_update_candles(api,CANDLE_FILE,"99926000",refresh_overlap=True,tape=self.tape)
            fut, contract = sync_futures_candles(api,day,tape=self.tape)
            if not contract or fut.empty or spot.empty:
                raise ConnectionError("missing F1 candles")
            now = ist_now()
            cutoff = now.replace(hour=15,minute=5,second=59)
            self.trader.process_live_futures_f1(fut,day,min(now,cutoff),contract=contract,df_spot_1m=spot)
            if time.monotonic()>=self.alert_retry:
                retry_pending_alerts()
                self.alert_retry = time.monotonic()+300
            current = snapshot(self.trader)
            pos = current["position"]
            if pos and pos["symbol"]==contract["symbol"] and current["cursor"]:
                # Mark only with the open the paper runner has already processed.
                bars = fut.set_index("timestamp") if "timestamp" in fut.columns else fut
                ts = pd.Timestamp(current["cursor"])
                if ts in bars.index and ts>=pd.Timestamp(self.trader.active_positions["f1"]["entry_time"]):
                    pos.update(mark=float(bars.loc[ts,"open"]),asof=str(ts)[:16])
            return current

    def collect(self,state):
        job,self.job = self.job,None
        try:
            current = job.result()
            state["f1"] = current
            if not current["cursor"] or pd.Timestamp(current["cursor"])<self.boundary:
                raise ConnectionError("stale cursor")
            if self.lagging:
                self.send(f"F1 caught up through {current['cursor']} IST")
            self.lagging = False
            print("F1 processed",current["cursor"])
        except Exception as exc:
            self.next_try = time.monotonic()+12
            if not self.lagging:
                self.send(f"F1 delayed · {type(exc).__name__} · retrying from saved cursor")
            self.lagging = True
            print("F1 retry",type(exc).__name__)
        self.store.save(state)

    def tick(self,state,now):
        if self.job:
            if not self.job.done():
                return
            self.collect(state)
        # F1 previously reconciled once at 15:05 and carried overnight.
        start = now.replace(hour=9,minute=15,second=0,microsecond=0)
        last = start.replace(hour=15,minute=5)
        if now<start or time.monotonic()<self.next_try:
            return
        boundary = f1_boundary(min(now,last))
        if now < boundary+timedelta(seconds=9):
            return
        cursor = state["f1"].get("cursor")
        if cursor and pd.Timestamp(cursor)>=boundary and not self.lagging:
            return
        self.boundary = boundary
        self.job = self.pool.submit(self.cycle,now.date())

    def close(self,state):
        self.pool.shutdown(wait=True)
        if self.job:
            self.collect(state)
