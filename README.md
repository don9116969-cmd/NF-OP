# NF-OP Unified Paper

The scheduled bot runs NIFTY Cond60, BankNIFTY BN-1, E4 Recovery and Buffer on a shared ₹75,000 options account. F1 keeps its separate ₹3,50,000 starting pool and its existing journal. See [the operating guide](GROWTH.md) for scheduling, Telegram and recovery.

## Archived implementation notes

The older launch instructions and sizing below describe the previous configuration. Use the operating guide above for the current runner.

Production algorithmic paper-trading and execution system for NSE derivatives. Built for SmartAPI real-time feeds, automated GitHub Actions scheduling, deterministic Telegram notifications, and strict Options vs Futures capital isolation.

---

## 📊 Production Portfolio Architecture

The system operates across **two isolated capital pools**:

```
   ┌──────────────────────────────────────────┐        ┌──────────────────────────────────────────┐
   │      OPTIONS CORE (INR 38,000 Pool)      │        │    FUTURES TREND F1 (INR 3,50,000 Pool)  │
   │        (<= INR 9,500 Cap / Trade)        │        │          (1 Lot NIFTY FUT · ON)          │
   └───────────┬───────────────┬──────────────┘        └────────────────────┬─────────────────────┘
               │               │                                            │
       ┌───────┴───┐   ┌───────┴───┐                                        ▼
       │ STRATEGY 1│   │ STRATEGY 2│                                ┌───────────────┐
       │BankNifty15│   │ Nifty 1M  │                                │  FUTURES F1   │
       │ Breakout  │   │  Cond60   │                                │ Nifty 15M SMA │
       └─────┬─────┘   │(PaperOnly)│                                │ 10/30 + ATR   │
             │         └─────┬─────┘                                └───────┬───────┘
       OTM Call/Put          │                                              │
       SL: -25.0%      ATM Call/Put                                  LONG / SHORT FUT
       TP: +80.0%      SL: -11.5% / TP: +10%                        2.0x ATR SL · Reversal
       Cutoff 13:00    Single-Loss Kill Switch                      Overnight: ON
```

### 1. Strategy 1: BankNIFTY 15M Directional Breakout *(Options Pool; formerly Strategy 2)*
* **Underlying**: BankNIFTY Index (`99926009`)
* **Filter Rules**: +40-pt breakout buffer + 20-EMA confirmation; Dynamic 100-pt+ OTM strike $\le$ ₹9,500.
* **Risk Management**: Stop Loss **-25.0%**, Profit Target **+80.0%**, +50% → +10% floor lock, Cutoff `13:00` IST.

### 2. Strategy 2 — NIFTY 30m Cond60 (paper only)

- Use completed clock-aligned NIFTY spot bars starting with 09:15–09:29 IST. SMA 10/30 up-cross requires Wilder RSI14 > 50 and close > EMA50. Down-cross requires RSI14 < 40.
- Buy at most one lot per day through 14:00. Select the second listed expiry (5–21 calendar days) and nearest eligible ATM strike using the signal minute. Minimum premium ₹20, maximum debit ₹6,500. Skip missing or unaffordable next opens. Paper prices include 0.5% adverse slippage per side.
- Hold overnight including weekends. Initial stop −30%. Lock +5%, +15%, +22% at +25%, +32%, +40%. Trail 60%, 75%, 85% of peak profit from +45%, +100%, +250%. A stop through a gap fills at the worse open.
- After 60 observed bars, cut a loss of at least 20% if peak gain stayed below 8%. At 120/180 bars with peak below 5%, exit at a slipped return ≤ −8%/0%. These decisions and opposite signals exit on the next traded open. Expiry liquidation starts at the 15:15 bar.
- Once monthly closed net reaches ₹4,000 the next nonpositive close blocks entries for that month. Entry limits use the original signal date. Stops and pending orders persist in active_positions.json. A second scheduled run after 15:30 reconciles remaining S2 bars. Locally use `python live_paper_trader.py --strategy s2 --settle-s2` after market close. EOD summaries are journal-based and do not invent missed overnight trades.

### F1. Futures F1: Nifty 15M SMA 10/30 Trend *(Dedicated ₹3,50,000 Pool · Overnight ON)*
* **Contract**: Active front-month `NFO FUTIDX NIFTY` (auto-resolved from Angel One Scrip Master + auto-rollover on expiry day).
* **Hybrid 165 paper strategy.** Completed 15-minute NIFTY spot SMA 10/30 crossovers require Wilder RSI(14) above 50 for longs or below 40 for shorts. Opposite qualifying signals reverse the position.
* **Spot risk.** The initial stop sits two Wilder ATR(14) from the signal close. Measure peak movement from the next spot open plus one point for longs or minus one for shorts. At each 15-minute close, lock 15 points at 2R, 50 points at 165 and 60% of peak from 350 (nearest 0.05). Keep the tightest level.
* **Paper fills.** Check the previous stop against completed 5-minute spot ranges. Fill on the next actual futures open with one point of slippage per side and existing charges. Missing required candles block replay until repaired. Alerts may arrive later than simulated fills, especially during catch-up after the scheduled loop ends at 15:05 IST.
* **Uncapped sizing.** One lot per full ₹3,50,000 of F1 equity, minimum one. Use booked forward-paper net results plus open P&L at the signal close on reversals. Options capital stays separate. Rolls retain the lot count, spot reference, peak and stop across changes in futures basis. Positions opened before migration keep the old exit rules until flat.

---

## 🛡️ Institutional Risk & Execution Standards

* **Conservative Capital Cap**: ₹38,000 paper portfolio, with four independent ₹9,500 strategy slots.
* **NSE Lot Sizes**: Official standard exchange lot sizes:
  * **Nifty 50**: 65 Qty
  * **BankNIFTY**: 30 Qty
* **Slippage Modeling**: 0.5% conservative slippage applied to both entry and exit prices.
* **Indian Statutory Charges & Taxes Included**:
  * Brokerage: Flat ₹40 per round-trip trade (₹20 entry + ₹20 exit)
  * STT (Securities Transaction Tax): 0.15% on option sell turnover from April 2026
  * Exchange Turnover Fees: 0.0355299%
  * GST: 18% on (Brokerage + Exchange Fees)
  * Stamp Duty: 0.003% on buy turnover
* **Zero Lookahead Bias**: Live and backtest engines evaluate 1-minute candles strictly chronologically without peeking into future bars. Stop losses are always evaluated prior to profit targets within every candle.

---

## ⏰ Automated Cloud Operation (GitHub Actions)

The repository runs completely autonomously on GitHub Actions:
* **Workflow**: `.github/workflows/trading_bot.yml`
* **Cron Schedule**: `'44 3 * * 1-5'` (03:44 UTC = **09:14 AM IST**). Runner boots 1 minute prior to the 09:15 AM opening bell.
* **Continuous Session**: Full trading day monitoring (09:15 AM to 15:05 IST).
* **Concurrency Protection**: `cancel-in-progress: false` ensures that running sessions are never aborted prematurely.
* **Holiday Protection**: Built-in NSE market calendar (`src/utils/market_calendar.py`) detects all trading holidays (including Diwali sessions), posts an official notification to Telegram, and sleeps safely.
* **Daily Auto-Commit**: At 15:05 IST market close, the runner audits the session, squareoffs any active trades, updates `data/trade_journal.csv` and `data/trade_journal.md`, and commits the results to GitHub automatically.

---

## 📱 Telegram Alert & Interactive Command Center

The bot is directly linked to Telegram for instant real-time oversight:

| Alert / Feature | Timing | Description |
|:---|:---|:---|
| **🚨 Trade Entry Siren** | Instant (Live Tick) | Contract symbol, entry price, profit target, stop loss, capital used. |
| **🎯 / 🛑 Trade Exit Alert** | Instant (Live Tick) | Exit reason, gross PnL, statutory charges, net PnL, duration. |
| **📜 Daily Performance Summary** | 15:05 IST (Market Close) | Daily win/loss record, day net PnL, total portfolio cumulative balance. |
| **🏛️ NSE Holiday Notice** | 09:15 AM IST (Holidays) | Confirms market holiday status and lists next trading session date. |

### Interactive Bot Commands
You can message your Telegram bot at any time:
* `/status` — Displays live in-flight open positions, entry prices, live unrealized PnL, and current spot prices.
* `/today` — Summarizes today's closed trades, win rate, and realized net PnL.
* `/pnl` — Full cumulative portfolio balance, total percentage return, and historical win rate.

---

## 💻 Local CLI Usage

### 1. Run Live Market Paper Trading
```powershell
python live_paper_trader.py --strategy all
```
*Options for `--strategy`: `all`, `options`, `futures`, `s1`, `s2`, `f1`.*

### 2. Run Multi-Strategy Offline Replay
```powershell
python live_paper_trader.py --replay
```
*Replays the latest recorded market day from local exchange candles to verify strategy execution.*

### 3. Run Daily Result Checker & Auditor
```powershell
python daily_result_checker.py --date 2026-11-04
```
*Evaluates active Options (`S1–S2`) and Futures (`F1`), reconciles unrecorded trades, updates `trade_journal.md`, and prints both portfolio summaries.*

### 4. Run Interactive Telegram Controller Bot
```powershell
python telegram_interactive_bot.py
```
*Listens for user commands (`/status`, `/today`, `/pnl`, `/summary`, `/journal`) and sends instant responses.*

### 5. Run Historical Portfolio Backtest
```powershell
python tools/backtest_portfolio.py --start 2026-08-01 --end 2026-11-04
```
*Backtests all 4 strategies across the continuous datasets and displays institutional performance metrics.*

---

## 📂 Project Directory Structure

```
NF-OP/
├── .github/workflows/
│   └── trading_bot.yml           # Automated GitHub Actions cloud execution workflow
├── data/
│   ├── nifty_1min_real.csv       # Continuous 1-minute real Nifty spot candles (auto-synced)
│   ├── banknifty_1min_real.csv   # Continuous 1-minute real BankNifty spot candles (auto-synced)
│   ├── nifty_fut_1min_real.csv   # Active front-month 1m NIFTY Futures candles (auto-synced)
│   ├── trade_journal.csv         # Canonical Options trade ledger (S1, S2 Paper-Only)
│   ├── futures_journal.csv       # Canonical Futures F1 trade ledger (Overnight ON)
│   ├── futures_state.json        # Futures F1 bar cursor & active contract metadata
│   ├── trade_journal.md          # Formatted live Markdown performance journal
│   ├── active_positions.json     # Real-time state persistence (intraday Options + overnight Futures)
│   ├── sent_alerts.json          # Deterministic deduplication record for Telegram
│   ├── audited_days.json         # Reconciled daily audit records
│   ├── live_paper_trades.csv     # Paper execution transaction history log
│   └── README.md                 # Complete documentation of data feeds & records
├── src/
│   ├── banknifty/
│   │   └── banknifty_das.py      # Strategy 1: BankNIFTY 15M Directional Breakout
│   ├── data/
│   │   ├── angel_connector.py    # Angel One SmartAPI connector & session manager
│   │   └── real_option_feed.py   # Angel One SmartAPI live candle and LTP fetcher
│   ├── decoupled_strangle/       # (Archived) Legacy DAS Strangle module (inactive)
│   │   ├── das_engine.py
│   │   └── das_signals.py
│   ├── features/
│   │   ├── greeks.py             # Black-Scholes pricing & calendar DTE calculator
│   │   └── indicators.py         # ATR, EMA, Supertrend, and technical indicators
│   ├── notifications/
│   │   ├── notifier.py           # Telegram notification formatters and deduplication
│   │   └── telegram_interactive_bot.py # Interactive /status, /today, /pnl listener
│   ├── strategies/
│   │   ├── nifty_cond60.py       # Strategy 2: NIFTY 30m Cond60 (Paper Only)
│   │   └── nifty_futures_trend.py # Futures F1: Nifty 15M SMA 10/30 Trend engine
│   └── utils/
│       ├── git_sync.py           # Git synchronization and commit utility
│       ├── journal_manager.py    # Automated trade ledger and Markdown journal writer
│       └── market_calendar.py    # NSE official holiday schedule & verification
├── tools/
│   ├── backtest_portfolio.py     # Historical Portfolio Backtester
│   ├── plot_equity.py            # Equity Curves & Drawdown Visualization Generator
│   └── README.md                 # Guide to running backtests and generating charts
├── config.py                     # Centralized configuration dataclass & risk rules
├── daily_result_checker.py       # EOD reconciliation, audit, and dashboard utility
├── live_paper_trader.py          # Master live market execution engine
├── telegram_interactive_bot.py   # Standalone interactive Telegram bot launcher
├── requirements.txt              # Production Python package dependencies
├── .gitignore                    # Production git exclusion rules
└── README.md                     # Complete institutional system documentation
```

---

## 🔒 Environment Variables (`.env` & GitHub Secrets)

```ini
ANGEL_API_KEY=your_smartapi_key
ANGEL_CLIENT_CODE=your_client_code
ANGEL_PASSWORD=your_trading_pin
ANGEL_TOTP_SECRET=your_authenticator_qr_secret
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
TELEGRAM_CHAT_ID=your_telegram_chat_id
```

---

*Institutional Rigor. Zero Lookahead Bias. Systematic Execution.*

