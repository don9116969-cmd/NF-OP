"""
Live Market Paper Trading Bot for Nifty & BankNifty Options + Nifty Futures Trend Engine.
Portfolio Architecture:
Options Core (INR 38,000 Pool, INR 9,500 Cap/Trade):
1. Strategy 1: Nifty 15M Directional Breakout (Trend-Aligned ATM, SL -14%, TP +60%)
2. Strategy 2: BankNIFTY 15M Directional Breakout (Trend-Aligned 100-pt OTM, SL -25%, TP +80%)
3. Strategy 3: Nifty 1M Pullback Option Scalper (Paper Only - Target +10%, SL -11.5%, 1-Loss Kill Switch)

Futures Core (Dedicated INR 3,50,000 Pool · Overnight Persistent):
F1. Futures F1: Nifty 15M SMA 10/30 Trend (2.0x ATR SL, RSI 50/50, Opposite-Cross Reversal)

Connects to Angel One SmartAPI to track Nifty Spot, BankNifty Spot, Options, and NIFTY Futures in real time.
Pushes instant alerts to Telegram and syncs data/trade_journal.csv, data/futures_journal.csv, and data/trade_journal.md.
"""

import os
import sys
import time
import math
import json
import argparse
import pandas as pd
import numpy as np
from datetime import date, datetime, timezone, timedelta, time as dtime
from dotenv import load_dotenv

try:
    from src.data.smartapi_client import SmartConnect
    import pyotp
except ImportError:
    SmartConnect = None

from src.features.greeks import black_scholes_price, compute_calendar_dte
from config import config, option_charges, futures_charges
from src.strategies.nifty_1m_scalper import evaluate_strategy_3
from src.strategies.nifty_futures_trend import step_futures_bars, _build_closed_trade_record
from src.notifications.notifier import (
    send_telegram_alert,
    send_trade_entry_alert,
    send_trade_exit_alert,
    send_futures_entry_alert,
    send_futures_exit_alert,
    retry_pending_alerts,
    send_daily_summary_alert,
    is_alert_already_sent,
)
from src.notifications.telegram_interactive_bot import start_interactive_bot_daemon

from daily_result_checker import (
    evaluate_strategy_1,
    evaluate_strategy_2,
    sync_and_update_candles,
    sync_futures_candles,
    CANDLE_FILE,
    BANKNIFTY_CANDLE_FILE,
    FUTURES_CANDLE_FILE,
)
from src.utils.journal_manager import (
    load_active_positions,
    save_active_positions,
    log_trade_to_journal,
    log_futures_trade_to_journal,
    load_futures_state,
    save_futures_state,
    get_futures_journal_path,
    refresh_markdown_journal,
    auto_catchup_missing_trading_days,
    mark_day_as_audited
)
from src.utils.git_sync import git_sync_push
from src.data.real_option_feed import (
    get_active_option_contract,
    get_active_futures_contract,
    fetch_real_option_candles,
    get_candle_feed,
    select_dynamic_affordable_strike
)

load_dotenv()

def get_ist_now() -> datetime:
    """Returns the current datetime in Indian Standard Time (IST, UTC+5:30) as a timezone-naive datetime."""
    return (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).replace(tzinfo=None)

def get_banknifty_dte(ist_now: datetime, target_date) -> float:
    """Calculates accurate DTE in years for BankNIFTY using real contract expiry from database."""
    target_dt = target_date if isinstance(target_date, datetime) else datetime.combine(target_date, dtime(15, 30))
    from src.data.real_option_feed import get_nearest_expiry_date
    exp_dt = get_nearest_expiry_date(target_dt.date(), "BANKNIFTY")
    days_ahead = max(0, (exp_dt - target_dt.date()).days)
    return max(0.001, float(days_ahead) / 365.25)

class LiveTriPaperTrader:
    """
    Unified Options (S1-S3) + Futures (F1) Paper Trading Engine.
    """
    OPTION_KEYS = ("s1", "s2", "s3")

    def __init__(self, target_strategy: str = "all"):
        self.target_strategy = target_strategy.lower()  # 'all', 'options', 'futures', 's1', 's2', 's3', 'f1'
        self.lot_size = config.LOT_SIZE
        self.bn_lot_size = config.BANKNIFTY_LOT_SIZE
        self.capital = config.INITIAL_CAPITAL

        self.smart_api = None
        self.auth_token = None
        self.feed_token = None

        # Real-time state machine tracking for live positions (Options + Overnight Futures)
        self.active_positions = {
            "s1": None,
            "s2": None,
            "s3": None,
            "f1": None,
        }
        self.cooldown_until = {
            "s1": None,
            "s2": None,
            "s3": None,
        }
        self.daily_trade_count = {
            "s1": 0,
            "s2": 0,
            "s3": 0,
        }
        self.daily_loss_count = {
            "s3": 0,
        }

    def _active_option_count(self) -> int:
        return sum(1 for k in self.OPTION_KEYS if self.active_positions.get(k) is not None)

    def _deployed_option_capital(self) -> float:
        return sum(
            float(self.active_positions[k].get("cost", 0.0))
            for k in self.OPTION_KEYS
            if self.active_positions.get(k) is not None
        )

        # Output log
        self.log_file = "data/live_paper_trades.csv"
        os.makedirs("data", exist_ok=True)
        if not os.path.exists(self.log_file):
            pd.DataFrame(columns=[
                "date", "strategy", "entry_time", "exit_time", "spot_entry", "ce_strike", "pe_strike",
                "ce_entry", "ce_exit", "pe_entry", "pe_exit", "gross_pnl", "charges", "net_pnl", "exit_reason"
            ]).to_csv(self.log_file, index=False)

    def connect_angel_one(self) -> bool:
        api_key = os.getenv("ANGEL_API_KEY")
        client_code = os.getenv("ANGEL_CLIENT_CODE")
        pin = os.getenv("ANGEL_PASSWORD") or os.getenv("ANGEL_PIN") or os.getenv("ANGEI_PASSWORD")
        totp_secret = os.getenv("ANGEL_TOTP_SECRET")

        if not all([api_key, client_code, pin, totp_secret]):
            print("[INFO] Angel One credentials not fully configured in .env. Running in offline/simulation mode.")
            return False

        import time as time_lib
        for attempt in range(3):
            try:
                self.smart_api = SmartConnect(api_key=api_key, timeout=30)
                totp = pyotp.TOTP(totp_secret).now()
                data = self.smart_api.generateSession(client_code, pin, totp)
                if data and data.get("status"):
                    print(f"[SUCCESS] Connected to Angel One SmartAPI for Multi-Index Live Trading. (Client: {client_code})")
                    return True
                elif data and "exceeding access rate" in str(data):
                    time_lib.sleep(1.5)
                else:
                    if attempt == 2:
                        print(f"[WARN] Angel One login failed: {data.get('message', 'Unknown error')}")
            except Exception as e:
                if attempt < 2:
                    time_lib.sleep(1.5)
                else:
                    print(f"[ERROR] Angel One connection error: {e}")
        return False

    def get_nifty_spot_price(self) -> float:
        """Fetches live Nifty 50 spot price from Angel One LTP."""
        if self.smart_api:
            try:
                ltp_data = self.smart_api.ltpData("NSE", "Nifty 50", "99926000")
                if ltp_data and ltp_data.get("status"):
                    return float(ltp_data["data"]["ltp"])
            except Exception:
                pass
        return 24800.0

    def get_banknifty_spot_price(self) -> float:
        """Fetches live BankNIFTY spot price from Angel One LTP."""
        if self.smart_api:
            try:
                ltp_data = self.smart_api.ltpData("NSE", "Nifty Bank", "99926009")
                if ltp_data and ltp_data.get("status"):
                    return float(ltp_data["data"]["ltp"])
            except Exception:
                pass
        return 55000.0

    def is_market_open_now(self) -> bool:
        """Checks if current time is within live NSE trading hours (Mon-Fri 09:15 - 15:05 IST, non-holiday)."""
        now = get_ist_now()
        if now.weekday() in [5, 6]:  # Saturday or Sunday
            return False
        from src.utils.market_calendar import is_nse_holiday
        if is_nse_holiday(now.date()):
            return False
        return dtime(9, 15) <= now.time() < dtime(15, 5)

    def wait_for_market_open(self):
        """If started before 09:15 AM IST on a weekday, waits until 09:15:00 IST."""
        now = get_ist_now()
        if now.weekday() in [5, 6]:
            return False
        if now.time() < dtime(9, 15):
            open_time = datetime(now.year, now.month, now.day, 9, 15, 0)
            now_naive = datetime(now.year, now.month, now.day, now.hour, now.minute, now.second)
            wait_secs = (open_time - now_naive).total_seconds()
            if 0 < wait_secs <= 3600:
                print(f"\n[PRE-MARKET STANDBY] Bot initialized early at {now.strftime('%I:%M:%S %p')} IST.")
                print(f"Waiting {int(wait_secs)} seconds until NSE market opens at 09:15:00 AM IST...")
                send_telegram_alert(
                    f"⏳ *Options + Futures Bot Initialized Early (Pre-Market)*\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⏰ *Current Time:* {now.strftime('%I:%M:%S %p')} IST\n"
                    f"📅 *Date:* {now.strftime('%A, %d-%b-%Y')}\n\n"
                    f"Market opens at 09:15:00 AM IST. Bot is standing by across Options (S1-S3) & NIFTY Futures (F1)! 🔔",
                    alert_key=f"PREMARKET:{now.date()}"
                )
                time.sleep(max(1.0, wait_secs))
                return True
        return False

    def save_active_positions(self):
        """Persists in-flight open positions to data/active_positions.json for crash resilience."""
        data_to_save = {}
        for s_key, pos in self.active_positions.items():
            if pos is not None:
                p_copy = dict(pos)
                if "entry_time" in p_copy and hasattr(p_copy["entry_time"], "isoformat"):
                    p_copy["entry_time"] = p_copy["entry_time"].isoformat()
                if "c_ce" in p_copy and isinstance(p_copy["c_ce"], dict):
                    p_copy["c_ce"] = {k: str(v) for k, v in p_copy["c_ce"].items() if k in ["token", "symbol"]}
                if "c_pe" in p_copy and isinstance(p_copy["c_pe"], dict):
                    p_copy["c_pe"] = {k: str(v) for k, v in p_copy["c_pe"].items() if k in ["token", "symbol"]}
                if "c_opt" in p_copy and isinstance(p_copy["c_opt"], dict):
                    p_copy["c_opt"] = {k: str(v) for k, v in p_copy["c_opt"].items() if k in ["token", "symbol", "expiry"]}
                if "contract" in p_copy and isinstance(p_copy["contract"], dict):
                    keep_keys = ["token", "symbol", "expiry", "expiry_date", "exch_seg", "lotsize"]
                    p_copy["contract"] = {k: str(v) for k, v in p_copy["contract"].items() if k in keep_keys}
                data_to_save[s_key] = p_copy
        os.makedirs("data", exist_ok=True)
        try:
            with open("data/active_positions.json.tmp", "w", encoding="utf-8") as f:
                json.dump(data_to_save, f, indent=2, default=str)
            os.replace("data/active_positions.json.tmp", "data/active_positions.json")
        except Exception as e:
            print(f"[WARN] Failed to save active positions: {e}")

    def capture_depth(self, pos, side):
        contracts = [pos.get("contract")] if pos.get("contract") else [pos.get("c_ce"), pos.get("c_pe")]
        tokens = [str(c["token"]) for c in contracts if c and c.get("token")]
        snapshot = {"observed_at": get_ist_now().isoformat(), "side": side, "quotes": {}}
        if tokens and self.smart_api:
            try:
                response = self.smart_api.getMarketData("FULL", {"NFO": tokens})
                for quote in (response.get("data") or {}).get("fetched", []):
                    book = (quote.get("depth") or {}).get("sell" if side == "ask" else "buy") or []
                    if book and float(book[0]["price"]) > 0:
                        snapshot["quotes"][quote["symbolToken"]] = book[0]["price"]
            except Exception:
                pass
        snapshot["observed_at"] = get_ist_now().isoformat()
        return snapshot

    def on_trade_entry(self, s_key: str, s_name: str, pos: dict):
        """Called immediately upon trade entry: updates active positions, journal, and pushes to git."""
        pos["entry_depth"] = self.capture_depth(pos, "ask")
        pos["strategy_name"] = s_name
        self.active_positions[s_key] = pos
        self.daily_trade_count[s_key] += 1
        self.save_active_positions()
        try:
            refresh_markdown_journal()
        except Exception as e:
            print(f"[WARN] Failed to refresh markdown journal: {e}")
        sym_str = pos.get("strike") or pos.get("symbol") or f"{pos.get('ce_symbol', '')} + {pos.get('pe_symbol', '')}"
        print(f"[LIVE JOURNAL] [ENTRY] Active trade logged in trade_journal.md for {s_name} ({sym_str})")
        try:
            git_sync_push(f"Auto-Journal: 🟢 Entry {s_name} ({sym_str})")
        except Exception as e:
            print(f"[WARN] Non-blocking git push deferred: {e}")

    def on_trade_exit(self, s_key: str, s_name: str, tr_log: dict):
        """Called immediately upon trade exit: clears active position, appends to journal, and pushes to git."""
        pos = self.active_positions.get(s_key) or {}
        tr_log["signal_time"] = pos.get("signal_time", pos.get("entry_time", ""))
        tr_log["entry_alert_accepted"] = pos.get("entry_alert_accepted")
        tr_log["entry_depth"] = pos.get("entry_depth")
        tr_log["exit_depth"] = self.capture_depth(pos, "bid")
        # Compare a single-leg alert pair only when both API sends succeeded and
        # the same instrument has visible quotes on both sides. Depth is a
        # sampled price and does not establish a broker fill.
        contract = pos.get("contract") or {}
        token = str(contract.get("token", ""))
        ask = (pos.get("entry_depth") or {}).get("quotes", {}).get(token)
        bid = tr_log["exit_depth"]["quotes"].get(token)
        if ask and bid and pos.get("entry_alert_accepted") and tr_log.get("exit_alert_accepted"):
            qty = self.bn_lot_size if s_key == "s2" else self.lot_size
            buy_value, sell_value = float(ask) * qty, float(bid) * qty
            tr_log["quoted_net_pnl"] = round(sell_value - buy_value
                                             - option_charges(buy_value, sell_value, tr_log["date"]), 2)
        tr_log["record_type"] = "forward_paper"
        try:
            log_trade_to_journal(tr_log["date"], s_name, tr_log)
            self.active_positions[s_key] = None
            self.save_active_positions()
            refresh_markdown_journal()
        except Exception as e:
            raise RuntimeError("Could not persist the closed paper trade") from e
        net_val = float(tr_log.get("net_pnl", 0.0))
        print(f"[LIVE JOURNAL] [EXIT] Trade exit logged in trade_journal.md for {s_name} [PnL: INR {net_val:+.2f}]")
        try:
            git_sync_push(f"Auto-Journal: 🔴 Exit {s_name} [PnL: INR {net_val:+.2f}]")
        except Exception as e:
            print(f"[WARN] Non-blocking git push deferred: {e}")

    def on_futures_entry(self, pos: dict):
        """Persists overnight Futures F1 entry, captures depth, updates markdown, and pushes to git."""
        pos["entry_depth"] = self.capture_depth(pos, "bid" if pos.get("direction") == "SHORT" else "ask")
        pos["strategy_name"] = config.F1_STRATEGY_NAME
        self.active_positions["f1"] = pos
        self.save_active_positions()
        try:
            refresh_markdown_journal()
        except Exception as e:
            print(f"[WARN] Failed to refresh markdown journal: {e}")
        sym_str = pos.get("symbol", "NIFTYFUT")
        direction = pos.get("direction", pos.get("opt_type", "LONG"))
        print(f"[FUTURES JOURNAL] [ENTRY] {direction} {sym_str} @ INR {float(pos.get('entry_p', 0)):,.2f}")
        try:
            git_sync_push(f"Auto-Journal: ⚡ Futures Entry {direction} {sym_str}")
        except Exception as e:
            print(f"[WARN] Non-blocking git push deferred: {e}")

    def on_futures_exit(self, tr_log: dict):
        """Persists closed Futures F1 trade to data/futures_journal.csv, clears slot, and pushes to git."""
        pos = self.active_positions.get("f1") or {}
        tr_log["signal_time"] = pos.get("signal_time", tr_log.get("signal_time", ""))
        tr_log["entry_alert_accepted"] = pos.get("entry_alert_accepted")
        tr_log["entry_depth"] = pos.get("entry_depth")
        tr_log["exit_depth"] = self.capture_depth(pos, "ask" if tr_log["direction"] == "SHORT" else "bid")
        contract = pos.get("contract") or {}
        token = str(contract.get("token", ""))
        entry_quote = (pos.get("entry_depth") or {}).get("quotes", {}).get(token)
        exit_quote = tr_log["exit_depth"]["quotes"].get(token)
        expected_side = "bid" if tr_log["direction"] == "SHORT" else "ask"
        if (pos.get("entry_depth") or {}).get("side") == expected_side and entry_quote and exit_quote and pos.get("entry_alert_accepted") and tr_log.get("exit_alert_accepted"):
            qty = int(tr_log.get("lot_size", config.LOT_SIZE)) * int(tr_log.get("lots", config.FUTURES_LOTS))
            direction = str(tr_log.get("direction", "LONG")).upper()
            if direction == "LONG":
                buy_v, sell_v = float(entry_quote) * qty, float(exit_quote) * qty
            else:
                sell_v, buy_v = float(entry_quote) * qty, float(exit_quote) * qty
            tr_log["quoted_net_pnl"] = round(
                sell_v - buy_v - futures_charges(buy_v, sell_v, tr_log["entry_date"] if direction == "SHORT" else tr_log["date"], lots=int(tr_log.get("lots", 1))),
                2,
            )
        tr_log["record_type"] = "forward_paper"
        try:
            log_futures_trade_to_journal(tr_log)
            self.active_positions["f1"] = None
            self.save_active_positions()
            refresh_markdown_journal()
        except Exception as e:
            raise RuntimeError("Could not persist the closed futures trade") from e
        net_val = float(tr_log.get("net_pnl", 0.0))
        print(f"[FUTURES JOURNAL] [EXIT] {tr_log.get('direction')} {tr_log.get('symbol')} [PnL: INR {net_val:+.2f}]")
        try:
            git_sync_push(f"Auto-Journal: ⚡ Futures Exit {tr_log.get('direction')} [PnL: INR {net_val:+.2f}]")
        except Exception as e:
            print(f"[WARN] Non-blocking git push deferred: {e}")

    def load_active_positions(self, today_date):
        """Loads today's open Option positions plus any overnight persistent Futures F1 position."""
        pos_file = "data/active_positions.json"
        if os.path.exists(pos_file):
            try:
                with open(pos_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for s_key, p in data.items():
                    if s_key in self.active_positions and p:
                        if "entry_time" in p and isinstance(p["entry_time"], str):
                            p["entry_time"] = datetime.fromisoformat(p["entry_time"].replace("Z", ""))
                        if "entry_time" in p and hasattr(p["entry_time"], "tzinfo") and p["entry_time"].tzinfo is not None:
                            p["entry_time"] = p["entry_time"].replace(tzinfo=None)
                        is_fut = (s_key == "f1") or (p.get("instrument_type") == "FUTURES")
                        if is_fut or (p.get("entry_time") and p["entry_time"].date() == today_date):
                            self.active_positions[s_key] = p
                            tag = "OVERNIGHT Futures" if is_fut else "in-flight"
                            print(f"[RECOVERY] Restored {tag} position for {s_key} entered at {p.get('entry_time')}")
            except Exception as e:
                print(f"[WARN] Failed to load active positions: {e}")

    def init_today_state(self, today_date):
        """Initializes position tracking and synchronizes with existing journal entries today."""
        self.active_positions = {
            "s1": None,
            "s2": None,
            "s3": None,
            "f1": None,
        }
        self.cooldown_until = {
            "s1": None,
            "s2": None,
            "s3": None,
        }
        self.daily_trade_count = {
            "s1": 0,
            "s2": 0,
            "s3": 0,
        }
        self.daily_loss_count = {
            "s3": 0,
        }
        if os.path.exists("data/trade_journal.csv"):
            try:
                df_j = pd.read_csv("data/trade_journal.csv")
                if not df_j.empty and "date" in df_j.columns and "strategy" in df_j.columns:
                    today_j = df_j[df_j["date"].astype(str) == str(today_date)]
                    for _, row in today_j.iterrows():
                        s_name = str(row["strategy"])
                        strategy_key = None
                        if "Strategy 1" in s_name:
                            strategy_key = "s1"
                        elif "Strategy 2" in s_name:
                            strategy_key = "s2"
                        elif "Pullback Scalper" in s_name:
                            strategy_key = "s3"

                        if strategy_key:
                            exited = pd.to_datetime(f"{today_date} {row.get('exit_time', '')}", errors="coerce")
                            if not pd.isna(exited):
                                minutes = {"s1": 30, "s2": 30, "s3": config.S3_COOLDOWN_MINS}[strategy_key]
                                until = exited.to_pydatetime() + timedelta(minutes=minutes)
                                self.cooldown_until[strategy_key] = max(until, self.cooldown_until[strategy_key] or until)
                            self.daily_trade_count[strategy_key] += 1
                            if strategy_key == "s3" and float(row.get("net_pnl", 0.0)) <= 0:
                                self.daily_loss_count["s3"] += 1
            except Exception:
                pass
        self.load_active_positions(today_date)
        for key, position in self.active_positions.items():
            if position and key in self.daily_trade_count:
                self.daily_trade_count[key] += 1

    def process_live_strategy_1(self, df_all: pd.DataFrame, today_date, ist_now, spot: float):
        """Real-time live position tracking and entry engine for Strategy 1: Nifty 15M Directional Breakout."""
        pos = self.active_positions["s1"]

        if pos is not None:
            c_opt = pos.get("contract")
            cur_p = pos["entry_p"]
            high_p = pos.get("high_p", cur_p)
            low_p = pos.get("low_p", cur_p)

            # 1. Priority 1: Instant live LTP from Angel One SmartAPI
            live_p_found = False
            if self.smart_api and c_opt and c_opt.get("token"):
                try:
                    ltp_res = self.smart_api.ltpData(c_opt.get("exch_seg", "NFO"), c_opt["symbol"], str(c_opt["token"]))
                    if ltp_res and ltp_res.get("status") and ltp_res.get("data") and float(ltp_res["data"].get("ltp", 0)) > 0:
                        cur_p = round(float(ltp_res["data"]["ltp"]), 2)
                        high_p = max(high_p, cur_p)
                        low_p = min(low_p, cur_p)
                        pos["high_p"] = high_p
                        pos["low_p"] = low_p
                        live_p_found = True
                except Exception:
                    pass

            exit_triggered = False
            exit_p = cur_p
            exit_reason = ""

            # Check candle sequence first (chronological order without lookahead bias)
            if self.smart_api and c_opt:
                df_opt = fetch_real_option_candles(self.smart_api, c_opt, pos["entry_time"], ist_now)
                if not df_opt.empty:
                    df_opt = df_opt[(df_opt.index > pos["entry_time"]) & (df_opt.index < pd.Timestamp(ist_now).floor("min"))]
                    for _, c_row in df_opt.iterrows():
                        # Strict risk-first: check Stop Loss before Target on each candle
                        if float(c_row["low"]) <= pos["sl_p"]:
                            exit_triggered = True
                            exit_p = round(pos["sl_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                            exit_reason = f"SL Hit (-{int(config.S1_SL_PCT * 100)}%)"
                            break
                        elif float(c_row["high"]) >= pos["target_p"]:
                            exit_triggered = True
                            exit_p = round(pos["target_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                            exit_reason = f"Target Hit (+{int(config.S1_TARGET_PCT * 100)}%)"
                            break
                    if not exit_triggered and not live_p_found and not df_opt.empty:
                        cur_p = float(df_opt.iloc[-1]["close"])
                        live_p_found = True

            # If no candle triggered, check latest real-time tick (LTP) or BSM fallback
            if not exit_triggered:
                if not live_p_found:
                    t_exp_years = max(1e-4, compute_calendar_dte(ist_now) / 365.0)
                    cur_p = black_scholes_price(spot, pos["strike"], t_exp_years, config.RISK_FREE_RATE, 0.14, pos["opt_type"])

                if cur_p <= pos["sl_p"]:
                    exit_triggered = True
                    exit_p = round(pos["sl_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                    exit_reason = f"SL Hit (-{int(config.S1_SL_PCT * 100)}%)"
                elif cur_p >= pos["target_p"]:
                    exit_triggered = True
                    exit_p = round(pos["target_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                    exit_reason = f"Target Hit (+{int(config.S1_TARGET_PCT * 100)}%)"
                elif ist_now.time() >= dtime(15, 5):
                    exit_triggered = True
                    exit_p = round(cur_p * (1.0 - config.SLIPPAGE_PCT), 2)
                    exit_reason = "EOD Squareoff (15:05)"

            if exit_triggered:
                gross = (exit_p - pos["entry_p"]) * self.lot_size
                charges = option_charges(pos["entry_p"] * self.lot_size, exit_p * self.lot_size, today_date)
                net = round(gross - charges, 2)

                tr_log = {
                    "date": str(today_date),
                    "strategy": "Strategy 1: Nifty 15M Directional Breakout",
                    "leg": pos["opt_type"],
                    "strike": pos["symbol"],
                    "entry_time": pos["entry_time"].strftime("%H:%M:%S") if hasattr(pos["entry_time"], "strftime") else str(pos["entry_time"]),
                    "exit_time": ist_now.strftime("%H:%M:%S"),
                    "entry_p": pos["entry_p"],
                    "exit_p": exit_p,
                    "cost": pos["cost"],
                    "capital_used": pos["cost"],
                    "gross_pnl": round(gross, 2),
                    "charges": charges,
                    "net_pnl": net,
                    "exit_reason": exit_reason,
                    "data_feed": pos.get("data_feed", "Angel One Real Traded")
                }
                try:
                    tr_log["exit_alert_accepted"] = send_trade_exit_alert(
                        strategy="Strategy 1: Nifty 15M Directional Breakout",
                        exit_reason=exit_reason,
                        gross_pnl=round(gross, 2),
                        charges=charges,
                        net_pnl=net,
                        details=f"{pos['symbol']} | Entry: ₹{pos['entry_p']:.2f} -> Exit: ₹{exit_p:.2f}",
                        time_str=ist_now.strftime("%H:%M:%S"),
                        date_str=str(today_date),
                        entry_time=str(tr_log["entry_time"]),
                        strike=str(pos["symbol"])
                    )
                except Exception as e:
                    print(f"[WARN] Failed to send S1 exit alert: {e}")
                self.on_trade_exit("s1", "Strategy 1: Nifty 15M Directional Breakout", tr_log)
                self.cooldown_until["s1"] = ist_now + timedelta(minutes=30)
                return

        else:
            if not config.S1_ENABLED:
                return
            if self._active_option_count() >= config.MAX_CONCURRENT_POSITIONS:
                return
            if self.daily_trade_count["s1"] >= 1:
                return
            if self.cooldown_until["s1"] and ist_now < self.cooldown_until["s1"]:
                return
            s1_cut_h, s1_cut_m = map(int, getattr(config, "S1_ENTRY_CUTOFF", "13:00").split(":"))
            if ist_now.time() < dtime(9, 30) or ist_now.time() > dtime(s1_cut_h, s1_cut_m):
                return
            if df_all.empty:
                return

            if "ema_20" not in df_all.columns:
                df_all = df_all.sort_values("timestamp")
                df_all["ema_20"] = df_all["close"].ewm(span=20, adjust=False).mean()
            day_bars = df_all[df_all["timestamp"].dt.date == today_date].sort_values("timestamp")
            if day_bars.empty or len(day_bars) < 15:
                return

            box_bars = day_bars[(day_bars["timestamp"].dt.time >= dtime(9, 15)) & (day_bars["timestamp"].dt.time <= dtime(9, 30))]
            if len(box_bars) < 10:
                return

            box_h = float(box_bars["high"].max())
            box_l = float(box_bars["low"].min())
            open_p = float(box_bars["close"].iloc[0])
            box_range = box_h - box_l
            box_pct = (box_range / open_p) * 100.0
            if box_pct > config.S1_MAX_BOX_PCT:
                return
            u_trig = box_h + config.S1_BUFFER_PTS
            l_trig = box_l - config.S1_BUFFER_PTS

            post_bars = day_bars[(day_bars["timestamp"].dt.time > dtime(9, 30)) & (day_bars["timestamp"].dt.time <= dtime(s1_cut_h, s1_cut_m))]
            if post_bars.empty:
                return

            breakout_bar = None
            opt_type = None
            for _, b_row in post_bars.iterrows():
                b_c = float(b_row["close"])
                b_ema = float(b_row["ema_20"])
                if b_c >= u_trig and (not config.S1_USE_EMA_TREND or b_c > b_ema):
                    breakout_bar = b_row
                    opt_type = "CE"
                    break
                elif b_c <= l_trig and (not config.S1_USE_EMA_TREND or b_c < b_ema):
                    breakout_bar = b_row
                    opt_type = "PE"
                    break

            if breakout_bar is None:
                return

            c = float(breakout_bar["close"])
            candle_ts = pd.to_datetime(breakout_bar["timestamp"]).to_pydatetime()
            if ist_now - candle_ts > timedelta(minutes=2):
                return
            atm = int(round(c / 50.0) * 50)

            # Dynamic strike scan within MAX_CAPITAL_PER_TRADE budget
            offsets = list(range(0, 650, 50))
            chosen_strike = None
            chosen_c_opt = None
            chosen_p = None
            chosen_cost = None
            chosen_feed = "Mathematical (BSM)"

            for off in offsets:
                cand_k = (atm + off) if opt_type == "CE" else (atm - off)
                cand_opt = get_active_option_contract(today_date, cand_k, opt_type, underlying="NIFTY") if self.smart_api else None
                cand_p = None
                cand_feed = "Mathematical (BSM)"

                if self.smart_api and cand_opt and cand_opt.get("token"):
                    try:
                        ltp_res = self.smart_api.ltpData(cand_opt.get("exch_seg", "NFO"), cand_opt["symbol"], str(cand_opt["token"]))
                        if ltp_res and ltp_res.get("status") and ltp_res.get("data") and float(ltp_res["data"].get("ltp", 0)) > 0:
                            cand_p = round(float(ltp_res["data"]["ltp"]) * (1.0 + config.SLIPPAGE_PCT), 2)
                            cand_feed = f"Angel One Real Traded LTP ({cand_opt['symbol']})"
                    except Exception:
                        pass

                if cand_p is None and self.smart_api and cand_opt:
                    df_o = fetch_real_option_candles(self.smart_api, cand_opt, candle_ts - timedelta(minutes=5), ist_now)
                    sub_o = df_o[df_o.index >= candle_ts] if not df_o.empty else df_o
                    if not sub_o.empty:
                        cand_p = round(float(sub_o.iloc[-1]["close"]) * (1.0 + config.SLIPPAGE_PCT), 2)
                        cand_feed = f"Angel One Real Traded ({cand_opt['symbol']})"

                if cand_p is None:
                    t_exp_years = max(1e-4, compute_calendar_dte(candle_ts) / 365.0)
                    cand_p = round(black_scholes_price(c, cand_k, t_exp_years, config.RISK_FREE_RATE, 0.14, opt_type), 2)

                cand_cost = round(cand_p * self.lot_size, 2)
                if chosen_strike is None or cand_cost < chosen_cost:
                    chosen_strike = cand_k
                    chosen_c_opt = cand_opt
                    chosen_p = cand_p
                    chosen_cost = cand_cost
                    chosen_feed = cand_feed

                if cand_cost <= config.MAX_CAPITAL_PER_TRADE and cand_p >= config.DYNAMIC_MIN_PREMIUM:
                    chosen_strike = cand_k
                    chosen_c_opt = cand_opt
                    chosen_p = cand_p
                    chosen_cost = cand_cost
                    chosen_feed = cand_feed
                    break

            strike = chosen_strike
            c_opt = chosen_c_opt
            entry_p = chosen_p
            cost = chosen_cost
            feed_label = chosen_feed

            if cost > config.MAX_CAPITAL_PER_TRADE or entry_p < config.DYNAMIC_MIN_PREMIUM:
                return

            total_deployed = self._deployed_option_capital()
            if (total_deployed + cost) > config.INITIAL_CAPITAL:
                return

            target_p = round(entry_p * (1.0 + config.S1_TARGET_PCT), 2)
            sl_p = round(entry_p * (1.0 - config.S1_SL_PCT), 2)

            sym_str = c_opt["symbol"] if c_opt else f"NIFTY{strike}{opt_type}"

            decision_time = get_ist_now()
            pos_data = {
                "signal_time": candle_ts.isoformat(),
                "entry_time": decision_time,
                "spot_entry": c,
                "contract": c_opt,
                "opt_type": opt_type,
                "strike": strike,
                "symbol": sym_str,
                "entry_p": entry_p,
                "cost": cost,
                "target_p": target_p,
                "sl_p": sl_p,
                "trailed": False,
                "data_feed": feed_label
            }
            try:
                pos_data["entry_alert_accepted"] = send_trade_entry_alert(
                    strategy="Strategy 1: Nifty 15M Directional Breakout",
                    spot=c,
                    opt_type=opt_type,
                    strike=str(sym_str),
                    entry_p=entry_p,
                    ce_str=sym_str if opt_type == "CE" else "",
                    pe_str=sym_str if opt_type == "PE" else "",
                    ce_p=entry_p if opt_type == "CE" else 0.0,
                    pe_p=entry_p if opt_type == "PE" else 0.0,
                    tot_cost=cost,
                    win_target_pct=config.S1_TARGET_PCT,
                    lose_stop_pct=config.S1_SL_PCT,
                    max_hold_mins=360,
                    time_str=decision_time.strftime("%H:%M:%S"),
                    qty=self.lot_size,
                    date_str=str(today_date)
                )
            except Exception as e:
                print(f"[WARN] Failed to send S1 entry alert: {e}")
            self.on_trade_entry("s1", "Strategy 1: Nifty 15M Directional Breakout", pos_data)

    def process_live_strategy_2(self, df_bn: pd.DataFrame, today_date, ist_now, bn_spot: float):
        """Real-time live position tracking and entry engine for Strategy 2: BankNIFTY 15M Directional Breakout."""
        pos = self.active_positions["s2"]

        if pos is not None:
            c_opt = pos.get("contract")
            cur_p = pos["entry_p"]
            high_p = pos.get("high_p", cur_p)
            low_p = pos.get("low_p", cur_p)

            # 1. Priority 1: Instant live LTP from Angel One SmartAPI
            live_p_found = False
            if self.smart_api and c_opt and c_opt.get("token"):
                try:
                    ltp_res = self.smart_api.ltpData(c_opt.get("exch_seg", "NFO"), c_opt["symbol"], str(c_opt["token"]))
                    if ltp_res and ltp_res.get("status") and ltp_res.get("data") and float(ltp_res["data"].get("ltp", 0)) > 0:
                        cur_p = round(float(ltp_res["data"]["ltp"]), 2)
                        high_p = max(high_p, cur_p)
                        low_p = min(low_p, cur_p)
                        pos["high_p"] = high_p
                        pos["low_p"] = low_p
                        live_p_found = True
                except Exception:
                    pass

            exit_triggered = False
            exit_p = cur_p
            exit_reason = ""

            trig_pct = getattr(config, "S2_TRAIL_TRIGGER_PCT", 0.50)
            floor_pct = getattr(config, "S2_TRAIL_FLOOR_PCT", 0.10)
            trig_p = round(pos["entry_p"] * (1.0 + trig_pct), 2)
            floor_p = round(pos["entry_p"] * (1.0 + floor_pct), 2)

            # Check candle sequence first (chronological order without lookahead bias)
            if self.smart_api and c_opt:
                df_opt = fetch_real_option_candles(self.smart_api, c_opt, pos["entry_time"], ist_now)
                if not df_opt.empty:
                    df_opt = df_opt[(df_opt.index > pos["entry_time"]) & (df_opt.index < pd.Timestamp(ist_now).floor("min"))]
                    cursor = pos.get("last_option_bar")
                    if cursor:
                        df_opt = df_opt[df_opt.index > pd.Timestamp(cursor)]
                    elif pos.get("trailed"):
                        # Older persisted positions have no cursor for the armed floor.
                        pos["last_option_bar"] = pd.Timestamp(ist_now).floor("min").isoformat()
                        self.save_active_positions()
                        df_opt = df_opt.iloc[0:0]
                    for bar_time, c_row in df_opt.iterrows():
                        # Strict risk-first: check Stop Loss before Target on each candle
                        if float(c_row["low"]) <= pos["sl_p"]:
                            exit_triggered = True
                            exit_p = round(pos["sl_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                            exit_reason = f"Profit Floor Hit (+{int(floor_pct * 100)}%)" if pos.get("trailed", False) else f"SL Hit (-{int(config.S2_SL_PCT * 100)}%)"
                            break
                        elif float(c_row["high"]) >= pos["target_p"]:
                            exit_triggered = True
                            exit_p = round(pos["target_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                            exit_reason = f"Target Hit (+{int(config.S2_TARGET_PCT * 100)}%)"
                            break
                        pos["last_option_bar"] = bar_time.isoformat()
                        if not pos.get("trailed") and float(c_row["high"]) >= trig_p:
                            pos["trailed"] = True
                            pos["sl_p"] = floor_p
                    if not df_opt.empty and not exit_triggered:
                        self.save_active_positions()
                    if not exit_triggered and not live_p_found and not df_opt.empty:
                        cur_p = float(df_opt.iloc[-1]["close"])
                        live_p_found = True

            # If no candle triggered, check latest real-time tick (LTP) or BSM fallback
            if not exit_triggered:
                if not live_p_found:
                    dte = max(1e-4, get_banknifty_dte(ist_now, today_date))
                    from src.banknifty.banknifty_das import bs_price
                    cur_p = bs_price(bn_spot, pos["strike"], dte, pos["opt_type"], sigma=0.18)

                # Dynamic Return Floor Lock on live tick
                if not pos.get("trailed", False) and cur_p >= trig_p:
                    pos["trailed"] = True
                    pos["sl_p"] = max(pos["sl_p"], floor_p)
                    pos["last_option_bar"] = pd.Timestamp(ist_now).floor("min").isoformat()
                    self.save_active_positions()

                if cur_p <= pos["sl_p"]:
                    exit_triggered = True
                    exit_p = round(pos["sl_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                    exit_reason = f"Profit Floor Hit (+{int(floor_pct * 100)}%)" if pos.get("trailed", False) else f"SL Hit (-{int(config.S2_SL_PCT * 100)}%)"
                elif cur_p >= pos["target_p"]:
                    exit_triggered = True
                    exit_p = round(pos["target_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                    exit_reason = f"Target Hit (+{int(config.S2_TARGET_PCT * 100)}%)"
                elif ist_now.time() >= dtime(15, 5):
                    exit_triggered = True
                    exit_p = round(cur_p * (1.0 - config.SLIPPAGE_PCT), 2)
                    exit_reason = "EOD Squareoff (15:05)"

            if exit_triggered:
                gross = (exit_p - pos["entry_p"]) * self.bn_lot_size
                charges = option_charges(pos["entry_p"] * self.bn_lot_size, exit_p * self.bn_lot_size, today_date)
                net = round(gross - charges, 2)

                tr_log = {
                    "date": str(today_date),
                    "strategy": "Strategy 2: BankNIFTY 15M Directional Breakout",
                    "leg": pos["opt_type"],
                    "strike": pos["symbol"],
                    "entry_time": pos["entry_time"].strftime("%H:%M:%S") if hasattr(pos["entry_time"], "strftime") else str(pos["entry_time"]),
                    "exit_time": ist_now.strftime("%H:%M:%S"),
                    "entry_p": pos["entry_p"],
                    "exit_p": exit_p,
                    "cost": pos["cost"],
                    "capital_used": pos["cost"],
                    "gross_pnl": round(gross, 2),
                    "charges": charges,
                    "net_pnl": net,
                    "exit_reason": exit_reason,
                    "data_feed": pos.get("data_feed", "Angel One Real Traded")
                }
                try:
                    tr_log["exit_alert_accepted"] = send_trade_exit_alert(
                        strategy="Strategy 2: BankNIFTY 15M Directional Breakout",
                        exit_reason=exit_reason,
                        gross_pnl=round(gross, 2),
                        charges=charges,
                        net_pnl=net,
                        details=f"{pos['symbol']} | Entry: ₹{pos['entry_p']:.2f} -> Exit: ₹{exit_p:.2f}",
                        time_str=ist_now.strftime("%H:%M:%S"),
                        date_str=str(today_date),
                        entry_time=str(tr_log["entry_time"]),
                        strike=str(pos["symbol"])
                    )
                except Exception as e:
                    print(f"[WARN] Failed to send S2 exit alert: {e}")
                self.on_trade_exit("s2", "Strategy 2: BankNIFTY 15M Directional Breakout", tr_log)
                self.cooldown_until["s2"] = ist_now + timedelta(minutes=30)
                return

        else:
            if not config.S2_ENABLED:
                return
            if self._active_option_count() >= config.MAX_CONCURRENT_POSITIONS:
                return
            if self.daily_trade_count["s2"] >= 1:
                return
            if self.cooldown_until["s2"] and ist_now < self.cooldown_until["s2"]:
                return
            s2_cut_h, s2_cut_m = map(int, getattr(config, "S2_ENTRY_CUTOFF", "13:00").split(":"))
            if ist_now.time() < dtime(9, 30) or ist_now.time() > dtime(s2_cut_h, s2_cut_m):
                return
            if df_bn.empty:
                return

            df = df_bn.copy()
            df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
            df = df.sort_values("timestamp")
            df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
            day_df = df[df["timestamp"].dt.date == today_date].sort_values("timestamp")
            if len(day_df) < 15:
                return

            box15 = day_df[(day_df["timestamp"].dt.time >= dtime(9, 15)) & (day_df["timestamp"].dt.time <= dtime(9, 30))]
            if len(box15) < 8:
                return

            box_h = float(box15["high"].max())
            box_l = float(box15["low"].min())
            open_p = float(box15["close"].iloc[0])
            b_rng = box_h - box_l
            b_pct = (b_rng / open_p) * 100.0
            if b_pct > config.S2_MAX_BOX_PCT:
                return
            u_trig = box_h + config.S2_BUFFER_PTS
            l_trig = box_l - config.S2_BUFFER_PTS

            post_bars = day_df[(day_df["timestamp"].dt.time > dtime(9, 30)) & (day_df["timestamp"].dt.time <= dtime(s2_cut_h, s2_cut_m))]
            if post_bars.empty:
                return

            breakout_bar = None
            opt_type = None
            for _, b_row in post_bars.iterrows():
                b_c = float(b_row["close"])
                b_ema = float(b_row["ema_20"])
                if b_c >= u_trig and (not config.S2_USE_EMA_TREND or b_c > b_ema):
                    breakout_bar = b_row
                    opt_type = "CE"
                    break
                elif b_c <= l_trig and (not config.S2_USE_EMA_TREND or b_c < b_ema):
                    breakout_bar = b_row
                    opt_type = "PE"
                    break

            if breakout_bar is None:
                return

            c = float(breakout_bar["close"])
            candle_ts = pd.to_datetime(breakout_bar["timestamp"]).to_pydatetime()
            if ist_now - candle_ts > timedelta(minutes=2):
                return
            atm = int(round(c / 100.0) * 100)
            dte_y = max(1e-4, get_banknifty_dte(candle_ts, today_date))

            # Dynamic strike scan for affordable BankNifty contract
            offsets = list(range(config.S2_OTM_OFFSET, 3600, 100))
            chosen_strike = None
            chosen_c_opt = None
            chosen_p = None
            chosen_cost = None
            chosen_feed = "Mathematical (BSM)"

            for off in offsets:
                cand_k = (atm + off) if opt_type == "CE" else (atm - off)
                cand_opt = get_active_option_contract(today_date, cand_k, opt_type, underlying="BANKNIFTY") if self.smart_api else None
                cand_p = None
                cand_feed = "Mathematical (BSM)"

                if self.smart_api and cand_opt and cand_opt.get("token"):
                    try:
                        ltp_res = self.smart_api.ltpData(cand_opt.get("exch_seg", "NFO"), cand_opt["symbol"], str(cand_opt["token"]))
                        if ltp_res and ltp_res.get("status") and ltp_res.get("data") and float(ltp_res["data"].get("ltp", 0)) > 0:
                            cand_p = round(float(ltp_res["data"]["ltp"]) * (1.0 + config.SLIPPAGE_PCT), 2)
                            cand_feed = f"Angel One Real Traded LTP ({cand_opt['symbol']})"
                    except Exception:
                        pass

                if cand_p is None and self.smart_api and cand_opt:
                    df_o = fetch_real_option_candles(self.smart_api, cand_opt, candle_ts - timedelta(minutes=5), ist_now)
                    sub_o = df_o[df_o.index >= candle_ts] if not df_o.empty else df_o
                    if not sub_o.empty:
                        cand_p = round(float(sub_o.iloc[-1]["close"]) * (1.0 + config.SLIPPAGE_PCT), 2)
                        cand_feed = f"Angel One Real Traded ({cand_opt['symbol']})"

                if cand_p is None:
                    from src.banknifty.banknifty_das import bs_price
                    cand_p = round(bs_price(c, cand_k, dte_y, opt_type, sigma=0.18), 2)

                cand_cost = round(cand_p * self.bn_lot_size, 2)
                if chosen_strike is None or cand_cost < chosen_cost:
                    chosen_strike = cand_k
                    chosen_c_opt = cand_opt
                    chosen_p = cand_p
                    chosen_cost = cand_cost
                    chosen_feed = cand_feed

                if cand_cost <= config.MAX_CAPITAL_PER_TRADE and cand_p >= config.DYNAMIC_MIN_PREMIUM:
                    chosen_strike = cand_k
                    chosen_c_opt = cand_opt
                    chosen_p = cand_p
                    chosen_cost = cand_cost
                    chosen_feed = cand_feed
                    break

            strike = chosen_strike
            c_opt = chosen_c_opt
            entry_p = chosen_p
            cost = chosen_cost
            feed_label = chosen_feed

            if cost > config.MAX_CAPITAL_PER_TRADE or entry_p < config.DYNAMIC_MIN_PREMIUM:
                return

            total_deployed = self._deployed_option_capital()
            if (total_deployed + cost) > config.INITIAL_CAPITAL:
                return

            target_p = round(entry_p * (1.0 + config.S2_TARGET_PCT), 2)
            sl_p = round(entry_p * (1.0 - config.S2_SL_PCT), 2)
            trig_pct = getattr(config, "S2_TRAIL_TRIGGER_PCT", 0.50)
            floor_pct = getattr(config, "S2_TRAIL_FLOOR_PCT", 0.10)
            trig_p = round(entry_p * (1.0 + trig_pct), 2)
            floor_p = round(entry_p * (1.0 + floor_pct), 2)

            sym_str = c_opt["symbol"] if c_opt else f"BANKNIFTY{strike}{opt_type}"

            decision_time = get_ist_now()
            pos_data = {
                "signal_time": candle_ts.isoformat(),
                "entry_time": decision_time,
                "spot_entry": c,
                "contract": c_opt,
                "opt_type": opt_type,
                "strike": strike,
                "symbol": sym_str,
                "entry_p": entry_p,
                "cost": cost,
                "target_p": target_p,
                "sl_p": sl_p,
                "trailed": False,
                "data_feed": feed_label
            }
            try:
                pos_data["entry_alert_accepted"] = send_trade_entry_alert(
                    strategy="Strategy 2: BankNIFTY 15M Directional Breakout",
                    spot=c,
                    opt_type=opt_type,
                    strike=str(sym_str),
                    entry_p=entry_p,
                    ce_str=sym_str if opt_type == "CE" else "",
                    pe_str=sym_str if opt_type == "PE" else "",
                    ce_p=entry_p if opt_type == "CE" else 0.0,
                    pe_p=entry_p if opt_type == "PE" else 0.0,
                    tot_cost=cost,
                    win_target_pct=config.S2_TARGET_PCT,
                    lose_stop_pct=config.S2_SL_PCT,
                    max_hold_mins=360,
                    time_str=decision_time.strftime("%H:%M:%S"),
                    qty=self.bn_lot_size,
                    date_str=str(today_date)
                )
            except Exception as e:
                print(f"[WARN] Failed to send S2 entry alert: {e}")
            self.on_trade_entry("s2", "Strategy 2: BankNIFTY 15M Directional Breakout", pos_data)

    def process_live_futures_f1(self, df_fut_1m: pd.DataFrame, today_date, ist_now, contract: dict = None):
        """
        Real-time & overnight execution engine for Futures F1: Nifty 15M SMA 10/30 Trend.
        - Dedicated INR 3,50,000 capital pool (never blocks Options S1-S3).
        - Persists multi-day overnight positions cleanly via active_positions['f1'] + data/futures_state.json.
        - Automatically rolls over on monthly expiry day after F1_ROLLOVER_TIME.
        """
        if not config.F1_ENABLED:
            return
        if df_fut_1m is None or df_fut_1m.empty:
            return

        f_state = load_futures_state()
        cur_pos = self.active_positions.get("f1")

        # 1. Monthly Expiry Day Rollover Guard
        if cur_pos is not None and contract is not None:
            pos_contract = cur_pos.get("contract") or {}
            pos_exp_raw = pos_contract.get("expiry_date") or pos_contract.get("expiry")
            exp_dt = None
            if isinstance(pos_exp_raw, datetime):
                exp_dt = pos_exp_raw.date()
            elif isinstance(pos_exp_raw, date):
                exp_dt = pos_exp_raw
            elif pos_exp_raw:
                try:
                    exp_dt = date.fromisoformat(str(pos_exp_raw)[:10])
                except Exception:
                    try:
                        exp_dt = datetime.strptime(str(pos_exp_raw), "%d%b%Y").date()
                    except Exception:
                        exp_dt = None

            roll_h, roll_m = map(int, config.F1_ROLLOVER_TIME.split(":"))
            if exp_dt is not None and (today_date > exp_dt or (today_date == exp_dt and ist_now.time() >= dtime(roll_h, roll_m))):
                next_c = get_active_futures_contract(today_date, "NIFTY", exclude_expiry_today=True)
                if next_c and next_c["symbol"] != pos_contract.get("symbol"):
                    old_raw = None
                    if self.smart_api and pos_contract.get("token"):
                        try:
                            ltp_o = self.smart_api.ltpData(pos_contract.get("exch_seg", "NFO"), pos_contract["symbol"], str(pos_contract["token"]))
                            if ltp_o and ltp_o.get("status") and ltp_o.get("data") and float(ltp_o["data"].get("ltp", 0)) > 0:
                                old_raw = float(ltp_o["data"]["ltp"])
                        except Exception:
                            pass
                    new_raw = None
                    if self.smart_api and next_c.get("token"):
                        try:
                            ltp_n = self.smart_api.ltpData(next_c.get("exch_seg", "NFO"), next_c["symbol"], str(next_c["token"]))
                            if ltp_n and ltp_n.get("status") and ltp_n.get("data") and float(ltp_n["data"].get("ltp", 0)) > 0:
                                new_raw = float(ltp_n["data"]["ltp"])
                        except Exception:
                            pass

                    if old_raw is None or new_raw is None:
                        print("[WARN] F1 rollover pending quotes for both contracts")
                        return

                    lot_sz = int(cur_pos.get("lot_size", config.LOT_SIZE))
                    n_lots = int(cur_pos.get("lots", config.FUTURES_LOTS))
                    slip = config.FUTURES_SLIPPAGE_PTS
                    closed = _build_closed_trade_record(
                        cur_pos, old_raw, ist_now, "Monthly Expiry Rollover (Exit)", lot_sz, n_lots, slip
                    )
                    try:
                        closed["exit_alert_accepted"] = send_futures_exit_alert(
                            strategy=config.F1_STRATEGY_NAME,
                            symbol=str(cur_pos.get("symbol", "")),
                            direction=str(closed["direction"]),
                            entry_p=float(closed["entry_p"]),
                            exit_p=float(closed["exit_p"]),
                            exit_reason=closed["exit_reason"],
                            gross_pnl=float(closed["gross_pnl"]),
                            charges=float(closed["charges"]),
                            net_pnl=float(closed["net_pnl"]),
                            entry_date=str(closed["entry_date"]),
                            entry_time=str(closed["entry_time"]),
                            exit_date=str(closed["exit_date"]),
                            time_str=str(closed["exit_time"]),
                        )
                    except Exception as e:
                        print(f"[WARN] Failed to send F1 rollover exit alert: {e}")
                    self.on_futures_exit(closed)

                    basis_diff = new_raw - old_raw
                    direction = str(closed["direction"]).upper()
                    new_entry = round((new_raw + slip) if direction == "LONG" else (new_raw - slip), 2)
                    new_sl = round(float(cur_pos.get("sl_p", 0.0)) + basis_diff, 2)
                    new_lot_size = int(next_c.get("lotsize") or lot_sz)
                    new_pos = {
                        "signal_time": ist_now.isoformat(),
                        "entry_time": ist_now,
                        "entry_date": str(today_date),
                        "spot_entry": round(new_raw, 2),
                        "contract": next_c,
                        "opt_type": direction,
                        "direction": direction,
                        "instrument_type": "FUTURES",
                        "strike": next_c["symbol"],
                        "symbol": next_c["symbol"],
                        "entry_p": new_entry,
                        "cost": round(config.FUTURES_MARGIN_PER_LOT * n_lots, 2),
                        "target_p": 0.0,
                        "sl_p": new_sl,
                        "atr_entry": cur_pos.get("atr_entry", 0.0),
                        "rsi_entry": cur_pos.get("rsi_entry", 50.0),
                        "high_p": new_entry,
                        "low_p": new_entry,
                        "lots": n_lots,
                        "lot_size": new_lot_size,
                        "overnight": True,
                        "data_feed": f"Angel One Real Futures ({next_c['symbol']} Rollover)",
                    }
                    try:
                        new_pos["entry_alert_accepted"] = send_futures_entry_alert(
                            strategy=config.F1_STRATEGY_NAME,
                            symbol=next_c["symbol"],
                            direction=direction,
                            entry_p=new_entry,
                            sl_p=new_sl,
                            rsi_val=float(new_pos.get("rsi_entry", 50.0)),
                            atr_val=float(new_pos.get("atr_entry", 0.0)),
                            lots=n_lots,
                            qty=new_lot_size * n_lots,
                            margin_cost=new_pos["cost"],
                            pool_capital=config.FUTURES_INITIAL_CAPITAL,
                            time_str=ist_now.strftime("%H:%M:%S"),
                            date_str=str(today_date),
                        )
                    except Exception as e:
                        print(f"[WARN] Failed to send F1 rollover entry alert: {e}")
                    self.on_futures_entry(new_pos)

                    sync_futures_candles(self.smart_api, today_date, exclude_expiry_today=True)
                    return

        if cur_pos and contract and cur_pos.get("symbol") and contract.get("symbol") != cur_pos["symbol"]:
            print("[WARN] F1 waiting for candles from the held contract")
            return

        # 2. Fetch live LTP for Futures SL & bar-close accuracy
        live_ltp = None
        if self.smart_api and contract and contract.get("token"):
            try:
                ltp_res = self.smart_api.ltpData(contract.get("exch_seg", "NFO"), contract["symbol"], str(contract["token"]))
                if ltp_res and ltp_res.get("status") and ltp_res.get("data") and float(ltp_res["data"].get("ltp", 0)) > 0:
                    live_ltp = round(float(ltp_res["data"]["ltp"]), 2)
            except Exception:
                pass

        last_1m_ts = datetime.fromisoformat(f_state["last_1m_bar"]) if f_state.get("last_1m_bar") else None
        last_15m_ts = datetime.fromisoformat(f_state["last_15m_bar"]) if f_state.get("last_15m_bar") else None

        new_pos, opened_events, closed_events, new_1m_ts, new_15m_ts = step_futures_bars(
            df_fut_1m=df_fut_1m,
            active_pos=cur_pos,
            last_1m_ts=last_1m_ts,
            last_15m_ts=last_15m_ts,
            now_dt=ist_now,
            contract=contract,
            live_ltp=live_ltp,
        )

        def record_entry(entry):
            e_dt = entry["entry_time"]
            try:
                entry["entry_alert_accepted"] = send_futures_entry_alert(
                    strategy=config.F1_STRATEGY_NAME,
                    symbol=str(entry.get("symbol", "NIFTYFUT")),
                    direction=str(entry.get("direction", "LONG")),
                    entry_p=float(entry.get("entry_p", 0.0)),
                    sl_p=float(entry.get("sl_p", 0.0)),
                    rsi_val=float(entry.get("rsi_entry", 50.0)),
                    atr_val=float(entry.get("atr_entry", 0.0)),
                    lots=int(entry.get("lots", config.FUTURES_LOTS)),
                    qty=int(entry.get("lot_size", config.LOT_SIZE)),
                    margin_cost=float(entry.get("cost", config.FUTURES_MARGIN_PER_LOT)),
                    pool_capital=config.FUTURES_INITIAL_CAPITAL,
                    time_str=e_dt.strftime("%H:%M:%S") if hasattr(e_dt, "strftime") else str(e_dt),
                    date_str=e_dt.strftime("%Y-%m-%d") if hasattr(e_dt, "strftime") else str(today_date),
                )
            except Exception as e:
                print(f"[WARN] Failed to send F1 entry alert: {e}")
            self.on_futures_entry(entry)
        pending_entries = iter(opened_events)
        entry = next(pending_entries, None)
        for tr_close in closed_events:
            if entry and entry["signal_time"] == tr_close.get("signal_time"):
                record_entry(entry)
                entry = next(pending_entries, None)
            try:
                tr_close["exit_alert_accepted"] = send_futures_exit_alert(
                    strategy=config.F1_STRATEGY_NAME,
                    symbol=str(tr_close.get("symbol", "")),
                    direction=str(tr_close.get("direction", "LONG")),
                    entry_p=float(tr_close.get("entry_p", 0.0)),
                    exit_p=float(tr_close.get("exit_p", 0.0)),
                    exit_reason=str(tr_close.get("exit_reason", "")),
                    gross_pnl=float(tr_close.get("gross_pnl", 0.0)),
                    charges=float(tr_close.get("charges", 0.0)),
                    net_pnl=float(tr_close.get("net_pnl", 0.0)),
                    entry_date=str(tr_close.get("entry_date", "")),
                    entry_time=str(tr_close.get("entry_time", "")),
                    exit_date=str(tr_close.get("exit_date", "")),
                    time_str=str(tr_close.get("exit_time", "")),
                )
            except Exception as e:
                print(f"[WARN] Failed to send F1 exit alert: {e}")
            self.on_futures_exit(tr_close)

        if entry is not None and new_pos is not None:
            record_entry(new_pos)
        elif new_pos is not None and not opened_events:
            self.active_positions["f1"] = new_pos
            if cur_pos is None or (cur_pos.get("high_p") != new_pos.get("high_p") or cur_pos.get("low_p") != new_pos.get("low_p")):
                self.save_active_positions()

        state_changed = False
        if new_1m_ts is not None and new_1m_ts.isoformat() != f_state.get("last_1m_bar"):
            f_state["last_1m_bar"] = new_1m_ts.isoformat()
            state_changed = True
        if new_15m_ts is not None and new_15m_ts.isoformat() != f_state.get("last_15m_bar"):
            f_state["last_15m_bar"] = new_15m_ts.isoformat()
            state_changed = True
        if contract and contract.get("symbol") != f_state.get("active_symbol"):
            f_state["active_symbol"] = contract["symbol"]
            f_state["active_token"] = str(contract["token"])
            f_state["expiry_date"] = str(contract["expiry_date"])
            state_changed = True
        if state_changed:
            save_futures_state(f_state)

    def run_live_loop(self):
        """Continuously monitors Options S1-S3 + NIFTY Futures F1 during market hours."""
        print("\n" + "=" * 85)
        print("   MULTI-INDEX OPTIONS + FUTURES LIVE TRADING ENGINE ACTIVE")
        print("   Options: S1 (Nifty 15M), S2 (BankNifty 15M), S3 (Nifty 1M Scalper · Paper Only)")
        print("   Futures: F1 (Nifty 15M SMA 10/30 Trend · Overnight ON · ₹3,50,000 Pool)")
        print("=" * 85)

        ist_now = get_ist_now()
        today_date = ist_now.date()
        try:
            from src.utils.git_sync import git_sync_pull
            git_sync_pull()
        except Exception:
            pass
        self.init_today_state(today_date)

        f1_open = self.active_positions.get("f1")
        f1_wake_line = (
            f"   🌙 *Recovered Overnight Position:* `{f1_open.get('direction')} {f1_open.get('symbol')}` "
            f"@ ₹{float(f1_open.get('entry_p', 0)):,.2f} (SL ₹{float(f1_open.get('sl_p', 0)):,.2f})\n"
            if f1_open else "   ⚪ *Overnight Position:* Flat (Watching next 15m cross)\n"
        )

        send_telegram_alert(
            f"🚀 *Trading Bot Woke Up (Options S1-S3 + Futures F1 Active)*\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"⏰ *Session Time:* {ist_now.strftime('%I:%M:%S %p')} IST\n"
            f"📅 *Date:* {ist_now.strftime('%A, %d-%b-%Y')}\n\n"
            f"📊 *Options Core (₹{config.INITIAL_CAPITAL:,.0f} Pool · 3 Slots <= ₹{config.MAX_CAPITAL_PER_TRADE:,.0f}):*\n"
            f"• Strategy 1: Nifty 15M Breakout (ATM, SL -{int(config.S1_SL_PCT*100)}%, TP +{int(config.S1_TARGET_PCT*100)}%, Cutoff {config.S1_ENTRY_CUTOFF})\n"
            f"• Strategy 2: BankNIFTY 15M Breakout (Dynamic Strike, SL -{int(config.S2_SL_PCT*100)}%, TP +{int(config.S2_TARGET_PCT*100)}%, Cutoff {config.S2_ENTRY_CUTOFF})\n"
            f"• Strategy 3: Nifty 1M Pullback Scalper *(Paper Trade Only, SL -{config.S3_SL_PCT*100:.1f}%, TP +{int(config.S3_TARGET_PCT*100)}%, 1-Loss Stop)*\n\n"
            f"⚡ *Futures Trend F1 (Dedicated ₹{config.FUTURES_INITIAL_CAPITAL:,.0f} Pool · Overnight ON):*\n"
            f"• 15m NIFTY FUT `SMA 10/30` | `2.0x ATR SL` | `RSI 50/50` | Opposite-Cross Reversal\n"
            f"{f1_wake_line}\n"
            f"🔔 Instant alerts fire on every entry & exit!\n"
            f"💡 Commands: /status, /today, /pnl, /summary, /journal",
            alert_key=f"WAKEUP:{today_date}",
            force=False
        )

        next_retry = time.monotonic() + 300
        while get_ist_now().time() < dtime(15, 5):
            ist_now = get_ist_now()
            today_date = ist_now.date()

            if time.monotonic() >= next_retry:
                retry_pending_alerts()
                next_retry = time.monotonic() + 300

            # 1. Sync live candles from Angel One SmartAPI
            try:
                if self.smart_api:
                    df_all = sync_and_update_candles(self.smart_api, CANDLE_FILE, "99926000")
                else:
                    df_all = pd.read_csv(CANDLE_FILE) if os.path.exists(CANDLE_FILE) else pd.DataFrame()
            except Exception as e:
                print(f"[WARN] Nifty candle sync error: {e}")
                df_all = pd.read_csv(CANDLE_FILE) if os.path.exists(CANDLE_FILE) else pd.DataFrame()

            time.sleep(2.0)  # Enforce SmartAPI rate limit pause between instruments

            try:
                if self.smart_api:
                    df_bn = sync_and_update_candles(self.smart_api, BANKNIFTY_CANDLE_FILE, "99926009")
                else:
                    df_bn = pd.read_csv(BANKNIFTY_CANDLE_FILE) if os.path.exists(BANKNIFTY_CANDLE_FILE) else pd.DataFrame()
            except Exception as e:
                print(f"[WARN] BankNifty candle sync error: {e}")
                df_bn = pd.read_csv(BANKNIFTY_CANDLE_FILE) if os.path.exists(BANKNIFTY_CANDLE_FILE) else pd.DataFrame()

            df_fut = pd.DataFrame()
            fut_contract = None
            if config.F1_ENABLED and self.target_strategy in ["all", "futures", "f1"]:
                time.sleep(1.5)
                try:
                    df_fut, fut_contract = sync_futures_candles(self.smart_api, today_date)
                except Exception as e:
                    print(f"[WARN] Nifty Futures candle sync error: {e}")
                    df_fut = pd.DataFrame()

            if df_all.empty and df_bn.empty and df_fut.empty:
                time.sleep(30)
                continue

            if not df_all.empty:
                df_all["timestamp"] = pd.to_datetime(df_all["timestamp"]).dt.tz_localize(None)
                df_all = df_all[df_all["timestamp"] < pd.Timestamp(ist_now).floor("min")]
                day_candles = df_all[df_all["timestamp"].dt.date == today_date]
                spot = float(day_candles["close"].iloc[-1]) if not day_candles.empty else self.get_nifty_spot_price()
            else:
                spot = self.get_nifty_spot_price()

            if not df_bn.empty:
                df_bn["timestamp"] = pd.to_datetime(df_bn["timestamp"]).dt.tz_localize(None)
                df_bn = df_bn[df_bn["timestamp"] < pd.Timestamp(ist_now).floor("min")]
                day_bn_candles = df_bn[df_bn["timestamp"].dt.date == today_date]
                bn_spot = float(day_bn_candles["close"].iloc[-1]) if not day_bn_candles.empty else self.get_banknifty_spot_price()
            else:
                bn_spot = self.get_banknifty_spot_price()

            # Execute real-time tracking across Options Core + Futures F1
            if config.S1_ENABLED and self.target_strategy in ["all", "options", "s1", "directional"] and not df_all.empty:
                try:
                    self.process_live_strategy_1(df_all, today_date, ist_now, spot)
                except Exception as e:
                    print(f"[WARN] Strategy 1 live error: {e}")

            if config.S2_ENABLED and self.target_strategy in ["all", "options", "s2", "directional"] and not df_bn.empty:
                try:
                    self.process_live_strategy_2(df_bn, today_date, ist_now, bn_spot)
                except Exception as e:
                    print(f"[WARN] Strategy 2 live error: {e}")

            if config.S3_ENABLED and self.target_strategy in ["all", "options", "s3", "scalper"] and not df_all.empty:
                try:
                    self.process_live_strategy_3(df_all, today_date, ist_now, spot)
                except Exception as e:
                    print(f"[WARN] Strategy 3 (Paper Only) live error: {e}")

            if config.F1_ENABLED and self.target_strategy in ["all", "futures", "f1"] and not df_fut.empty:
                try:
                    self.process_live_futures_f1(df_fut, today_date, ist_now, contract=fut_contract)
                except Exception as e:
                    print(f"[WARN] Futures F1 live error: {e}")

            time.sleep(60)

        # Market Close Procedure at 15:05 IST
        print("[MARKET CLOSE] Squareoff time reached (15:05 IST). Closing Options & auditing EOD...")
        self.run_eod_accounting()

    def run_eod_accounting(self):
        """Runs end-of-day audit: closes intraday Options (S1-S3), updates Futures (without EOD force-close), and notifies Telegram."""
        df_fut = pd.DataFrame()
        fut_contract = None
        if self.smart_api:
            try:
                print("[EOD] Syncing final candles from Angel One before audit...")
                sync_and_update_candles(self.smart_api, CANDLE_FILE, "99926000")
                time.sleep(1.5)
                sync_and_update_candles(self.smart_api, BANKNIFTY_CANDLE_FILE, "99926009")
                if config.F1_ENABLED:
                    time.sleep(1.5)
                    df_fut, fut_contract = sync_futures_candles(self.smart_api)
            except Exception as e:
                print(f"[WARN] EOD candle sync error: {e}")
        else:
            df_fut, fut_contract = sync_futures_candles(None)

        df_all = pd.read_csv(CANDLE_FILE) if os.path.exists(CANDLE_FILE) else pd.DataFrame()
        df_bn = pd.read_csv(BANKNIFTY_CANDLE_FILE) if os.path.exists(BANKNIFTY_CANDLE_FILE) else pd.DataFrame()
        today = get_ist_now().date()
        spot = self.get_nifty_spot_price()
        bn_spot = self.get_banknifty_spot_price()

        # Close ONLY intraday Options positions (S1, S2, S3); never force-close Overnight Futures F1
        close_time = get_ist_now()
        for key, process, candles, underlying in (
            ("s1", self.process_live_strategy_1, df_all, spot),
            ("s2", self.process_live_strategy_2, df_bn, bn_spot),
            ("s3", self.process_live_strategy_3, df_all, spot),
        ):
            if self.active_positions.get(key):
                process(candles, today, close_time, underlying)

        if config.F1_ENABLED and not df_fut.empty:
            try:
                self.process_live_futures_f1(df_fut, today, close_time, contract=fut_contract)
            except Exception as e:
                print(f"[WARN] EOD Futures reconciliation error: {e}")

        # Sync latest remote journal if running in duplicate or split runner setup
        try:
            from src.utils.git_sync import git_sync_pull
            git_sync_pull()
        except Exception:
            pass

        # If summary alert was already sent for today, avoid duplicate post-market simulation/alerts
        summary_key = f"SUMMARY:{today}"
        if is_alert_already_sent(summary_key):
            print(f"[EOD] Session audit and summary for {today} was already delivered. Skipping duplicate audit.")
            return

        daily_net = 0.0
        trades_today = 0
        has_live_trades_today = False
        if os.path.exists("data/trade_journal.csv"):
            try:
                df_j = pd.read_csv("data/trade_journal.csv")
                if not df_j.empty and "date" in df_j.columns and "net_pnl" in df_j.columns:
                    today_j = df_j[df_j["date"].astype(str).str[:10] == str(today)[:10]]
                    if not today_j.empty:
                        has_live_trades_today = True
                        trades_today = len(today_j)
                        daily_net = round(float(today_j["net_pnl"].sum()), 2)
            except Exception:
                pass

        if not has_live_trades_today:
            active_evals = []
            if not df_all.empty:
                df_all["timestamp"] = pd.to_datetime(df_all["timestamp"]).dt.tz_localize(None)
                if config.S1_ENABLED:
                    s1_res = evaluate_strategy_1(df_all, today, api=self.smart_api)
                    active_evals.append(("Strategy 1: Nifty 15M Directional Breakout", s1_res))
                if config.S3_ENABLED:
                    s3_res = evaluate_strategy_3(df_all, today, api=self.smart_api)
                    active_evals.append(("Strategy 3: Nifty 1M Pullback Scalper", s3_res))

            if not df_bn.empty:
                df_bn["timestamp"] = pd.to_datetime(df_bn["timestamp"]).dt.tz_localize(None)
                if config.S2_ENABLED:
                    s2_res = evaluate_strategy_2(df_bn, today, api=self.smart_api)
                    active_evals.append(("Strategy 2: BankNIFTY 15M Directional Breakout", s2_res))

            for s_name, s_res in active_evals:
                if s_res.get("trade_occurred", False) and not s_res.get("is_open"):
                    trades_today += s_res.get("num_trades_day", 1)
                    daily_net += s_res.get("net_pnl", 0.0)
                    trades_to_notify = s_res["all_trades"] if ("all_trades" in s_res and len(s_res["all_trades"]) > 1) else [s_res]
                    for sub_tr in trades_to_notify:
                        log_trade_to_journal(today, s_name, sub_tr)

        # Read cumulative Options PnL
        total_pnl = 0.0
        if os.path.exists("data/trade_journal.csv"):
            try:
                df_j = pd.read_csv("data/trade_journal.csv")
                if not df_j.empty and "net_pnl" in df_j.columns:
                    total_pnl = round(float(df_j["net_pnl"].sum()), 2)
            except Exception:
                total_pnl = daily_net
        else:
            total_pnl = daily_net

        current_balance = round(config.INITIAL_CAPITAL + total_pnl, 2)

        # Read dedicated Futures F1 metrics & open overnight position status
        f_trades_today = 0
        f_daily_net = 0.0
        f_total_pnl = 0.0
        fut_csv = get_futures_journal_path()
        if os.path.exists(fut_csv):
            try:
                df_f = pd.read_csv(fut_csv)
                if not df_f.empty and "net_pnl" in df_f.columns:
                    f_total_pnl = round(float(df_f["net_pnl"].sum()), 2)
                    t_f = df_f[df_f["date"].astype(str).str[:10] == str(today)[:10]]
                    f_trades_today = len(t_f)
                    f_daily_net = round(float(t_f["net_pnl"].sum()), 2)
            except Exception:
                pass
        f_balance = round(config.FUTURES_INITIAL_CAPITAL + f_total_pnl, 2)
        f_open = self.active_positions.get("f1")
        f_open_note = ""
        if f_open:
            cur_f_px = float(df_fut["close"].iloc[-1]) if not df_fut.empty else float(f_open.get("entry_p", 0.0))
            dir_u = str(f_open.get("direction", f_open.get("opt_type", "LONG"))).upper()
            qty_f = int(f_open.get("lot_size", config.LOT_SIZE)) * int(f_open.get("lots", config.FUTURES_LOTS))
            unr = round(((cur_f_px - float(f_open["entry_p"])) if dir_u == "LONG" else (float(f_open["entry_p"]) - cur_f_px)) * qty_f, 2)
            f_open_note = f"{dir_u} {f_open.get('symbol')} @ ₹{float(f_open['entry_p']):,.2f} (MTM {unr:+,.2f} | SL ₹{float(f_open['sl_p']):,.2f})"

        summary_key = f"SUMMARY:{today}"
        if not is_alert_already_sent(summary_key):
            send_daily_summary_alert(
                date_str=today.strftime("%d-%b-%Y"),
                trades_count=trades_today,
                daily_pnl=daily_net,
                total_pnl=total_pnl,
                current_balance=current_balance,
                futures_trades_count=f_trades_today,
                futures_daily_pnl=f_daily_net,
                futures_total_pnl=f_total_pnl,
                futures_balance=f_balance,
                futures_open_note=f_open_note,
            )
        else:
            print(f"[EOD] Daily summary for {today} was already sent. Skipping duplicate.")
        mark_day_as_audited(str(today))

    def run_replay_demonstration(self):
        """Simulates active strategies on the latest market session for offline testing."""
        print("=" * 85)
        print("   OPTIONS (S1-S3) & FUTURES (F1) REPLAY DEMONSTRATION")
        print("=" * 85)
        df_n = pd.read_csv("data/nifty_1min_real.csv") if os.path.exists("data/nifty_1min_real.csv") else pd.DataFrame()
        df_b = pd.read_csv("data/banknifty_1min_real.csv") if os.path.exists("data/banknifty_1min_real.csv") else pd.DataFrame()

        if not df_n.empty:
            df_n["timestamp"] = pd.to_datetime(df_n["timestamp"]).dt.tz_localize(None)
            last_date = df_n["timestamp"].dt.date.max()
        elif not df_b.empty:
            df_b["timestamp"] = pd.to_datetime(df_b["timestamp"]).dt.tz_localize(None)
            last_date = df_b["timestamp"].dt.date.max()
        else:
            print("[ERROR] No candle data for demonstration.")
            return

        if not df_b.empty:
            df_b["timestamp"] = pd.to_datetime(df_b["timestamp"]).dt.tz_localize(None)

        print(f"Testing latest recorded market session: {last_date}")
        s1 = evaluate_strategy_1(df_n, last_date, api=self.smart_api) if not df_n.empty else {}
        s2 = evaluate_strategy_2(df_b, last_date, api=self.smart_api) if not df_b.empty else {}
        s3 = evaluate_strategy_3(df_n, last_date, api=self.smart_api) if not df_n.empty else {}

        print(f"\n[EVALUATION RESULTS FOR {last_date}]")
        print(f"Strategy 1 (Nifty 15M Directional Breakout)           : {s1.get('status')} | Trade: {s1.get('trade_occurred')}")
        print(f"Strategy 2 (BankNIFTY 15M Directional Breakout)       : {s2.get('status')} | Trade: {s2.get('trade_occurred')}")
        print(f"Strategy 3 (Nifty 1M Pullback Scalper - Paper Only)   : {s3.get('status')} | Trade: {s3.get('trade_occurred')}")


    def process_live_strategy_3(self, df_all: pd.DataFrame, today_date, ist_now, spot: float):
        """
        Real-time live position tracking and entry engine for Strategy 3 (Paper Trade Only):
        Nifty 1M Pullback Option Scalper (formerly Strategy 4).
        - Morning Bias at 09:20-09:30 AM (VWAP + EMA 9/21 alignment)
        - Entry on EMA 21 Pullback bounce with confirmation
        - Target: +10.0%, SL: -11.5%
        - Single-Loss Kill Switch: exactly 1 loss stops S3 for the day
        - Max 4 wins per day, 10-minute cooldown
        """
        pos = self.active_positions.get("s3")

        if pos is not None:
            c_opt = pos.get("contract")
            cur_p = pos["entry_p"]
            high_p = pos.get("high_p", cur_p)
            low_p = pos.get("low_p", cur_p)

            # Check instant live LTP from Angel One SmartAPI
            live_p_found = False
            if self.smart_api and c_opt and c_opt.get("token"):
                try:
                    ltp_res = self.smart_api.ltpData(c_opt.get("exch_seg", "NFO"), c_opt["symbol"], str(c_opt["token"]))
                    if ltp_res and ltp_res.get("status") and ltp_res.get("data") and float(ltp_res["data"].get("ltp", 0)) > 0:
                        cur_p = round(float(ltp_res["data"]["ltp"]), 2)
                        high_p = max(high_p, cur_p)
                        low_p = min(low_p, cur_p)
                        pos["high_p"] = high_p
                        pos["low_p"] = low_p
                        live_p_found = True
                except Exception:
                    pass

            exit_triggered = False
            exit_p = cur_p
            exit_reason = ""

            # Check candle sequence first (strict conservative risk-first order)
            if self.smart_api and c_opt:
                df_opt = fetch_real_option_candles(self.smart_api, c_opt, pos["entry_time"], ist_now)
                if not df_opt.empty:
                    df_opt = df_opt[(df_opt.index > pos["entry_time"]) & (df_opt.index < pd.Timestamp(ist_now).floor("min"))]
                    for _, c_row in df_opt.iterrows():
                        if float(c_row["low"]) <= pos["sl_p"]:
                            exit_triggered = True
                            exit_p = round(pos["sl_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                            exit_reason = f"SL Hit (-{config.S3_SL_PCT * 100:.1f}%)"
                            break
                        elif float(c_row["high"]) >= pos["target_p"]:
                            exit_triggered = True
                            exit_p = round(pos["target_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                            exit_reason = f"Target Hit (+{int(config.S3_TARGET_PCT * 100)}%)"
                            break
                    if not exit_triggered and not live_p_found and not df_opt.empty:
                        cur_p = float(df_opt.iloc[-1]["close"])
                        live_p_found = True

            # If no candle triggered, check latest real-time tick (LTP) or BSM fallback
            if not exit_triggered:
                if not live_p_found:
                    t_exp_years = max(1e-4, compute_calendar_dte(ist_now) / 365.0)
                    cur_p = black_scholes_price(spot, pos["strike"], t_exp_years, config.RISK_FREE_RATE, 0.14, pos["opt_type"])

                if cur_p <= pos["sl_p"]:
                    exit_triggered = True
                    exit_p = round(pos["sl_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                    exit_reason = f"SL Hit (-{config.S3_SL_PCT * 100:.1f}%)"
                elif cur_p >= pos["target_p"]:
                    exit_triggered = True
                    exit_p = round(pos["target_p"] * (1.0 - config.SLIPPAGE_PCT), 2)
                    exit_reason = f"Target Hit (+{int(config.S3_TARGET_PCT * 100)}%)"
                elif ist_now.time() >= dtime(15, 5):
                    exit_triggered = True
                    exit_p = round(cur_p * (1.0 - config.SLIPPAGE_PCT), 2)
                    exit_reason = "EOD Squareoff (15:05)"

            if exit_triggered:
                gross = (exit_p - pos["entry_p"]) * self.lot_size
                charges = option_charges(pos["entry_p"] * self.lot_size, exit_p * self.lot_size, today_date)
                net = round(gross - charges, 2)

                tr_log = {
                    "date": str(today_date),
                    "strategy": "Strategy 3: Nifty 1M Pullback Scalper",
                    "leg": pos["opt_type"],
                    "strike": pos["symbol"],
                    "entry_time": pos["entry_time"].strftime("%H:%M:%S") if hasattr(pos["entry_time"], "strftime") else str(pos["entry_time"]),
                    "exit_time": ist_now.strftime("%H:%M:%S"),
                    "entry_p": pos["entry_p"],
                    "exit_p": exit_p,
                    "cost": pos["cost"],
                    "capital_used": pos["cost"],
                    "gross_pnl": round(gross, 2),
                    "charges": charges,
                    "net_pnl": net,
                    "exit_reason": exit_reason,
                    "data_feed": pos.get("data_feed", "Angel One Real Traded")
                }

                if net <= 0:
                    self.daily_loss_count["s3"] += 1

                try:
                    tr_log["exit_alert_accepted"] = send_trade_exit_alert(
                        strategy="Strategy 3: Nifty 1M Pullback Scalper",
                        exit_reason=exit_reason,
                        gross_pnl=round(gross, 2),
                        charges=charges,
                        net_pnl=net,
                        details=f"{pos['symbol']} (Paper Only) | Entry: ₹{pos['entry_p']:.2f} -> Exit: ₹{exit_p:.2f}",
                        time_str=ist_now.strftime("%H:%M:%S"),
                        date_str=str(today_date),
                        entry_time=str(tr_log["entry_time"]),
                        strike=str(pos["symbol"])
                    )
                except Exception as e:
                    print(f"[WARN] Failed to send S3 exit alert: {e}")

                self.on_trade_exit("s3", "Strategy 3: Nifty 1M Pullback Scalper", tr_log)
                self.cooldown_until["s3"] = ist_now + timedelta(minutes=config.S3_COOLDOWN_MINS)
                return

        else:
            if not config.S3_ENABLED:
                return
            if config.S3_SKIP_TUESDAY and today_date.weekday() == 1:
                return
            if self.daily_loss_count.get("s3", 0) >= config.S3_MAX_LOSSES:
                return
            if self.daily_trade_count.get("s3", 0) >= config.S3_MAX_WINS:
                return
            if self.cooldown_until.get("s3") and ist_now < self.cooldown_until["s3"]:
                return
            if self._active_option_count() >= config.MAX_CONCURRENT_POSITIONS:
                return

            s3_start_h, s3_start_m = map(int, config.S3_START_TIME.split(":"))
            s3_cut_h, s3_cut_m = map(int, config.S3_ENTRY_CUTOFF.split(":"))

            if ist_now.time() < dtime(s3_start_h, s3_start_m) or ist_now.time() > dtime(s3_cut_h, s3_cut_m):
                return
            if df_all.empty:
                return

            from src.strategies.nifty_1m_scalper import compute_indicators, determine_morning_bias, check_pullback_trigger

            # Warm up indicators across continuous recent candles (last 1500 1-min bars)
            warmup_bars = df_all.tail(1500).copy()
            df_ind = compute_indicators(warmup_bars)
            day_bars = df_ind[df_ind["timestamp"].dt.date == today_date].copy().sort_values("timestamp").reset_index(drop=True)
            if len(day_bars) < 5:
                return

            curr_row = day_bars.iloc[-1]
            prev_row = day_bars.iloc[-2] if len(day_bars) >= 2 else curr_row

            bias = determine_morning_bias(day_bars)
            if bias == 0:
                return

            if not check_pullback_trigger(curr_row, prev_row, bias):
                return

            opt_type = "CE" if bias == 1 else "PE"
            entry_spot = float(curr_row["close"])
            candle_ts = pd.to_datetime(curr_row["timestamp"]).to_pydatetime()

            if ist_now - candle_ts > timedelta(minutes=2):
                return
            strike, df_opt, sym, feed_label, opt_entry_p, opt_cost = select_dynamic_affordable_strike(
                self.smart_api, today_date, entry_spot, opt_type, "NIFTY", day_bars, entry_ts=candle_ts, max_budget=config.S3_MAX_BUDGET
            )

            if df_opt.empty:
                return

            chosen_c_opt = get_active_option_contract(today_date, strike, opt_type, underlying="NIFTY") if self.smart_api else None
            entry_p = opt_entry_p if opt_entry_p > 0 else round(float(df_opt.iloc[-1]["close"]) * (1.0 + config.SLIPPAGE_PCT), 2)
            cost = opt_cost if opt_cost > 0 else round(entry_p * self.lot_size, 2)

            if cost > config.S3_MAX_BUDGET:
                return

            total_deployed = self._deployed_option_capital()
            if (total_deployed + cost) > config.INITIAL_CAPITAL:
                return

            target_p = round(entry_p * (1.0 + config.S3_TARGET_PCT), 2)
            sl_p = round(entry_p * (1.0 - config.S3_SL_PCT), 2)

            sym_str = chosen_c_opt["symbol"] if chosen_c_opt else (sym if sym else f"NIFTY{strike}{opt_type}")

            decision_time = get_ist_now()
            pos_data = {
                "signal_time": candle_ts.isoformat(),
                "entry_time": decision_time,
                "spot_entry": entry_spot,
                "strike": strike,
                "opt_type": opt_type,
                "symbol": sym_str,
                "entry_p": entry_p,
                "cost": cost,
                "target_p": target_p,
                "sl_p": sl_p,
                "contract": chosen_c_opt,
                "high_p": entry_p,
                "low_p": entry_p,
                "data_feed": feed_label,
                "paper_only": True,
            }

            print(f"[S3 PAPER ENTRY] Pullback bounce triggered at {candle_ts.strftime('%H:%M:%S')}! BUY {sym_str} @ Rs {entry_p:.2f}")

            try:
                pos_data["entry_alert_accepted"] = send_trade_entry_alert(
                    strategy="Strategy 3: Nifty 1M Pullback Scalper",
                    spot=entry_spot,
                    opt_type=opt_type,
                    strike=str(sym_str),
                    entry_p=entry_p,
                    ce_str=sym_str if opt_type == "CE" else "",
                    pe_str=sym_str if opt_type == "PE" else "",
                    ce_p=entry_p if opt_type == "CE" else 0.0,
                    pe_p=entry_p if opt_type == "PE" else 0.0,
                    tot_cost=cost,
                    win_target_pct=config.S3_TARGET_PCT,
                    lose_stop_pct=config.S3_SL_PCT,
                    max_hold_mins=25,
                    time_str=decision_time.strftime("%H:%M:%S"),
                    qty=self.lot_size,
                    date_str=str(today_date)
                )
            except Exception as e:
                print(f"[WARN] Failed to send S3 entry alert: {e}")

            self.on_trade_entry("s3", "Strategy 3: Nifty 1M Pullback Scalper", pos_data)

    # Backwards-compatible method alias
    process_live_strategy_4 = process_live_strategy_3

    def run(self):
        """Master execution entry point."""
        now = get_ist_now()

        # Offline / Replay test
        if hasattr(self, "replay_mode") and self.replay_mode:
            print("[MODE] Running offline demonstration / replay test...")
            self.run_replay_demonstration()
            return

        print(f"\n[STARTUP] Option Trading Engine Initialized at {now.strftime('%Y-%m-%d %H:%M:%S')} IST.")
        self.connect_angel_one()
        retry_pending_alerts()

        # Start interactive Telegram listener daemon in background
        try:
            self.tg_thread, self.tg_stop = start_interactive_bot_daemon(api=self.smart_api)
            print("[SUCCESS] Interactive Telegram bot listener daemon started.")
        except Exception as e:
            print(f"[WARN] Could not start interactive Telegram bot daemon: {e}")

        from src.utils.market_calendar import get_nse_holiday_name, get_next_trading_day
        holiday_name = get_nse_holiday_name(now.date())
        if holiday_name:
            print(f"[NSE HOLIDAY] Today ({now.strftime('%d-%b-%Y')}) is an official NSE Trading Holiday: {holiday_name}. Markets are closed.")
            next_day = get_next_trading_day(now.date())
            mark_day_as_audited(str(now.date()))
            send_telegram_alert(
                f"🏛️ *NSE TRADING HOLIDAY NOTICE*\n"
                f"━━━━━━━━━━━━━━━━━━━━━━\n"
                f"📅 *Date:* {now.strftime('%d-%b-%Y')}\n"
                f"🎉 *Occasion:* {holiday_name}\n"
                f"🛡️ *Bot Status:* Sleeping. No trades will be taken today.\n"
                f"⏰ *Next Session:* Resumes {next_day.strftime('%A, %d-%b-%Y')} at 09:15 AM IST.\n"
                f"━━━━━━━━━━━━━━━━━━━━━━",
                alert_key=f"HOLIDAY:{now.strftime('%Y-%m-%d')}"
            )
            return

        if self.is_market_open_now():
            print("[MARKET STATUS] Live NSE market is OPEN right now.")
            self.run_live_loop()
        else:
            if now.weekday() in [5, 6]:
                print(f"[MARKET CLOSED] Today is {now.strftime('%A')} (NSE Weekend). Markets are closed.")
                print("Running demonstration replay on the latest available market session...")
                self.run_replay_demonstration()
            elif now.time() < dtime(9, 15):
                print(f"[PRE-MARKET] Current time is {now.strftime('%H:%M:%S')} IST. Market opens at 09:15:00 AM IST.")
                waited = self.wait_for_market_open()
                if waited:
                    self.run_live_loop()
                else:
                    print("Early standby window exceeded. Replay test:")
                    self.run_replay_demonstration()
            else:
                print(f"[POST-MARKET] Current time is {now.strftime('%H:%M:%S')} IST (after 15:25 IST market close).")
                print("Performing end-of-day session audit and reconciliation...")
                self.init_today_state(now.date())
                self.run_eod_accounting()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Index Options (S1-S3) + Futures (F1) Live Paper Trading Bot")
    parser.add_argument(
        "--strategy",
        type=str,
        default="all",
        choices=["all", "options", "futures", "s1", "s2", "s3", "f1"],
        help="Strategy to trade (default: all)",
    )
    parser.add_argument("--replay", action="store_true", help="Run offline replay on latest recorded day instead of live loop")
    args = parser.parse_args()

    trader = LiveTriPaperTrader(target_strategy=args.strategy)
    if args.replay:
        trader.replay_mode = True
    trader.run()


# Backwards-compatible class alias
LiveQuadPaperTrader = LiveTriPaperTrader
