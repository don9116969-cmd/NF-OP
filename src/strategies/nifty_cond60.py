"""S2 paper-only NIFTY swing. All times are exchange-local minute starts."""
from datetime import datetime, time
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from config import config, option_charges
from src.data.real_option_feed import ensure_scrip_master, fetch_real_option_candles
from src.strategies.nifty_futures_trend import tv_rma

NAME = "Strategy 2: NIFTY 30m SMA 10/30 Cond60"
VERSION = "cond60-v1"
MIN = pd.Timedelta(minutes=1)
LOCKS = ((.25, .05), (.32, .15), (.40, .22))
TRAIL = ((.45, .60), (1., .75), (2.5, .85))


def signals(frame, now):
    """Map completed clock-bar last minute to (direction, spot close)."""
    if frame.empty:
        return {}
    df = frame[["timestamp", "close"]].copy()
    df.index = pd.to_datetime(df.pop("timestamp")).dt.tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index().between_time("09:15", "15:29")
    df = df[df.index < now.floor("min")]
    blocks = df.close.groupby(df.index.floor("30min")).agg(["last", "count"])
    end = blocks.index + pd.Timedelta(minutes=30)
    blocks = blocks[(end <= now) & (blocks["count"] == np.where(blocks.index.hour * 60 + blocks.index.minute == 540, 15, 30))]
    if len(blocks) < 31:
        return {}
    c = blocks["last"]
    change = c.diff().to_numpy()
    up = tv_rma(np.maximum(change, 0), 14)
    down = tv_rma(np.maximum(-change, 0), 14)
    rsi = 100 * up / np.maximum(up + down, 1e-12)
    spread = c.rolling(10).mean() - c.rolling(30).mean()
    bull = (spread.shift() <= 0) & (spread > 0) & (rsi > 50) & (c > c.ewm(span=50, adjust=False).mean())
    bear = (spread.shift() >= 0) & (spread < 0) & (rsi < 40)
    return {ts + 29 * MIN: ("CE" if bull[ts] else "PE", float(c[ts]))
            for ts in c.index[bull | bear]}


def contracts(day, side, spot):
    by_expiry = {}
    for row in ensure_scrip_master(max_age_hours=20, name="NIFTY"):
        if not row["symbol"].endswith(side):
            continue
        expiry = datetime.strptime(row["expiry"], "%d%b%Y").date()
        if expiry >= day:
            strike = round(float(row["strike"]) / 100)
            by_expiry.setdefault(expiry, []).append(dict(
                symbol=row["symbol"], token=str(row["token"]), exch_seg="NFO",
                expiry=expiry.isoformat(), strike=strike, lotsize=int(row["lotsize"])))
    dates = sorted(by_expiry)
    if len(dates) < 2 or not 5 <= (dates[1] - day).days <= 21:
        return []
    atm = round(spot / 50) * 50
    return sorted(by_expiry[dates[1]], key=lambda c: (abs(c["strike"] - atm), c["strike"]))


def quotes(api, contract, start, end):
    q = fetch_real_option_candles(api, contract, start, end, force_api=True)
    if q.empty:
        return q
    q = q.loc[start:end].sort_index().between_time("09:15", "15:29")
    q = q[~q.index.duplicated(keep=False)]
    x = q[["open", "high", "low", "close"]].to_numpy(float)
    good = (np.isfinite(x).all(axis=1) & (x > 0).all(axis=1)
            & (x[:, 1] == x.max(axis=1)) & (x[:, 2] == x.min(axis=1))
            & (np.abs(x*20 - np.round(x*20)) < .001).all(axis=1))
    return q[good & np.isfinite(q.volume) & (q.volume > 0)]


def select(api, signal, side, spot):
    """Select from the signal minute alone. Never switch on an expensive fill."""
    atm = round(spot / 50) * 50
    for _, group in groupby(contracts(signal.date(), side, spot), key=lambda c: abs(c["strike"] - atm)):
        options = []
        for c in group:
            q = quotes(api, c, signal, signal + MIN)
            if signal not in q.index:
                continue
            bar = q.loc[signal]
            if bar.close >= 20 and bar.close * 1.005 * c["lotsize"] <= config.S2_MAX_BUDGET:
                options.append((float(bar.volume), c, q))
        if options:
            _, c, q = max(options, key=lambda item: item[0])
            return c, q
    return None, None


def limits(day, journal=Path("data/trade_journal.csv")):
    """Rebuild M-1L by exit date and daily entry use by original signal date."""
    if not journal.exists() or not journal.stat().st_size:
        return False, False
    df = pd.read_csv(journal)
    df = df[(df.strategy == NAME) & (df.date.astype(str).str[:7] == str(day)[:7])]
    armed = paused = entered = False
    total = 0.
    for r in df.sort_values(["date", "exit_time"]).itertuples():
        if str(r.date) > str(day):
            continue
        entered |= str(r.signal_time)[:10] == str(day)
        net = float(r.net_pnl)
        if not np.isfinite(net):
            raise ValueError("Invalid S2 paper journal P&L")
        paused |= armed and net <= 0
        total += net
        armed |= total >= 4000
    return paused, entered


def enter(api, ts, side, spot, available):
    contract, q = select(api, ts, side, spot)
    fill = ts + MIN
    if contract is None or fill not in q.index:
        return None
    ep = float(q.at[fill, "open"]) * 1.005
    qty = contract["lotsize"]
    if qty <= 0 or ep * qty > min(config.S2_MAX_BUDGET, available):
        return None
    return dict(version=VERSION, contract=contract, symbol=contract["symbol"], strike=contract["symbol"],
                signal_time=ts.isoformat(), entry_time=fill.to_pydatetime(), spot_entry=spot,
                entry_p=ep, cost=ep*qty, qty=qty, opt_type=side, sl_p=ep*.70, peak=0.,
                bars=0, last_bar=ts.isoformat(), pending="", stop_kind="SL",
                data_feed="Angel One traded minute bars · paper")


def advance(pos, bars, events, now):
    """Apply completed bars once. Only previously queued orders can use a forming open."""
    ep = pos["entry_p"]
    expiry = pos["contract"]["expiry"]
    opposite = min((t for t, (side, _) in events.items()
                    if t >= pd.Timestamp(pos["entry_time"]) and side != pos["opt_type"]), default=None)
    for b in bars.sort_index().itertuples():
        ts = b.Index
        if ts <= pd.Timestamp(pos["last_bar"]) or ts > now.floor("min"):
            continue
        if str(ts.date()) > expiry:
            raise RuntimeError("S2 expired without a verified exit. Reconcile the contract.")
        if pos["pending"]:
            return close(pos, ts, b.open, pos["pending"])
        # The spot crossover can occur during a gap in option trades.
        if opposite is not None and opposite < ts:
            return close(pos, ts, b.open, "OPP_SIG")
        if ts >= now.floor("min"):
            break
        pos["last_bar"] = ts.isoformat()
        pos["bars"] += 1
        if b.low <= pos["sl_p"]:
            return close(pos, ts, min(b.open, pos["sl_p"]), pos["stop_kind"])
        peak = pos["peak"] = max(pos["peak"], (b.high-ep)/ep)
        for level, floor in LOCKS:
            if peak >= level:
                pos["sl_p"] = max(pos["sl_p"], ep*(1+floor))
                pos["stop_kind"] = "LOCK"
        for level, fraction in TRAIL:
            if peak >= level:
                pos["sl_p"] = max(pos["sl_p"], ep*(1+peak*fraction))
                pos["stop_kind"] = "TRAIL"
        n = pos["bars"]
        ret = (b.close*.995-ep)/ep
        if n >= 60 and peak < .08 and (b.close-ep)/ep <= -.20:
            pos["pending"] = "COND60_CUT"
        elif peak < .05 and ((n >= 120 and ret <= -.08) or (n >= 180 and ret <= 0)):
            pos["pending"] = "EARLY_CUT"
        elif ts in events and events[ts][0] != pos["opt_type"]:
            pos["pending"] = "OPP_SIG"
        elif str(ts.date()) == expiry and ts.time() >= time(15, 15):
            return close(pos, ts, b.close, "EXPIRY")
    return None


def close(pos, ts, raw, reason):
    ep, qty = pos["entry_p"], pos["qty"]
    xp = raw * .995
    gross = (xp-ep)*qty
    fees = option_charges(ep*qty, xp*qty, ts.date())
    return dict(date=str(ts.date()), strategy=NAME, leg=pos["opt_type"], strike=pos["symbol"],
                entry_time=pos["entry_time"].strftime("%H:%M:%S"), exit_time=ts.strftime("%H:%M:%S"),
                entry_p=ep, exit_p=xp, cost=pos["cost"], capital_used=pos["cost"],
                gross_pnl=round(gross, 2), charges=fees, net_pnl=round(gross-fees, 2),
                exit_reason=reason, data_feed=pos["data_feed"])


def evaluate_strategy_2(df_full, target_date, api=None):
    """No single-day reconstruction of a multi-session paper account."""
    paused, used = limits(target_date)
    reason = ("Monthly loss breaker active" if paused else "Entry already recorded" if used
              else "No recorded S2 fill. Overnight trades require continuous paper state.")
    return dict(strategy=NAME, status="NO_SETUP", trade_occurred=False, reason=reason)
