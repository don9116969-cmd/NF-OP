# NF-OP unified paper runner

One scheduled workflow runs F1 and all four Portfolio B Growth V1.0 options strategies. The reusable session file has no independent trigger. Each shift has one Angel login, one depth stream, one history limiter and one Telegram command listener. No broker orders are submitted.

## Capital and migration

| Pool | Starting balance | Rules |
| --- | ---: | --- |
| Options | ₹75,000 | NIFTY Cond60, BN-1, E4 Recovery and Buffer share realized equity, reservations and premium capacity |
| F1 | ₹3,50,000 | Rebuild from the existing forward paper futures journal. Continue the held contract, cursor, stops and rollover rules |

The combined display adds closed balances only. Neither pool funds the other. NIFTY adds one lot per ₹1,25,000 of options profit up to three. Each BankNIFTY strategy adds its second lot at ₹1,70,000 of options equity and another every ₹65,000 up to five. Friday entries are limited to two lots. Liquidity, cash and the shared premium ceiling still apply.

The options ledger keeps its original version and growth key for compatibility. The unified mode runs the Growth book only. The comparison book cannot initiate positions. E4, BN-1 and Buffer evaluate the 14:54, 15:09 and 15:14 IST candles respectively. Each can enter only during the next minute. All four options strategies compete for the same entry premium ceiling (20% of realized equity, minimum ₹16,000 and maximum ₹85,000). Any pre-existing positions are managed to their normal exits. Existing journal balances remain intact. Do not seed the paper accounts with historical backtest profits.

## Schedule and recovery

Use trading_bot.yml on main. Weekdays at 08:50 IST and the existing external dispatch use the same concurrency group. Select verify_only for offline checks. Automatic scheduling can start late. The morning job checkpoints at 11:40. The afternoon job checks out main again and runs through the last options minute. The handoff has a monitoring gap. Completed bars are reviewed on recovery but brief price moves can be missed. No late options fills are invented. Missing handoff suspends new options trades. STOP_PAPER=1 pauses new options entries at shift startup. It does not disable F1.

Hybrid F1 uses five-minute opens, refreshes recent history and performs its last decision at 15:05 with the existing paper rules. Delayed historical fills do not establish live execution prices. The options stream uses fresh depth. History throttling can still cause a skipped signal.

One publisher commits the options ledger, F1 position and cursor, futures journal and candles together. It never force-pushes. If a checkpoint fails, inspect the recovery artifact and compare with main before restarting. Avoid concurrent changes to main during market hours. The holiday list needs review before 2027.

## Dashboard

Use /status, /positions, /portfolio, /today, /weekly, /monthly, /strategies, /trades, /stats, /risk, /equity, /futures and /help. Commands are available during active shifts. F1 P&L is realized from forward paper exits. Options open MTM is gross at the last observed bid. Dashboard drawdown is based on closed equity. A Telegram API acknowledgement does not establish that a user read the reply.

## Research

Run python tools/compare_pair.py from the original workspace with DuckDB and the local historical extracts. It writes outputs/pair_vs_growth. The program replays real candidate paths with shared capital and compares the four-strategy book against the archived Growth benchmark. It reconstructs NIFTY spot signals and uses the archived qualified strike picks. Bank signals and strikes are recomputed. Only the common 2 January 2023 to 30 June 2026 research window is included. The 2026 segment has previously informed research.

Cost 1 applies 0.5% slippage per side and fees per lot. Cost 2 applies 1% and twice fees. Trimming deducts the largest ceil(n/20) net trades within each group without resizing. Monthly numbers use exit dates. Minute MTM uses observed option closes less estimated selling costs with the last mark carried across missing minutes. Charts use session closes. Sharpe and Sortino use daily returns, zero hurdle and 252 sessions per year. Overnight exposure uses the last observed close. Two boundary readings are delayed. Peak participation reached the full reported minute volume. Real fills may differ substantially.
