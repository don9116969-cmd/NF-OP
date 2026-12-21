# Portfolio B Growth V1.0

Paper monitoring only. The options workflow is growth.yml on main. It uses real SmartAPI candles and depth. It never submits orders. Futures remain in trading_bot.yml with independent state and capital. The original offline options implementation and its journals remain available for comparison.

## Books

Growth starts flat with ₹75,000 shared across NIFTY Cond60, BN1 earlier trail, E4 Recovery and Buffer. The comparison book uses the slower limited sizing plan with its own ₹75,000. It never reduces Growth buying power. History starts at activation and excludes the backtest. Check data/growth.json for both histories, open positions, pending exits and the latest decision log. No reserve beyond the shared capital. An entry premium ceiling can be exceeded by subsequent appreciation. A stop is a trigger and overnight gaps can exceed it.

## Operations

The F1 workflow request on main also triggers Growth independently. Concurrency serializes it with the scheduled 08:50 IST run, subject to runner availability. The morning session saves a dated handoff at 11:40. The afternoon job checks out main again and monitors through the 15:29 candle. The fresh job creates a monitoring gap. During startup it reviews remaining historical candles for held contracts and can only exit against a fresh tradable bid. Brief quote touches may be missed. An absent morning marker suspends afternoon entries. A manual first start requires an explicit matching IST date and a completely pristine ledger. Each job reads the STOP_PAPER repository variable at startup. Set it to 1 to pause new entries while still managing exits. Manual dispatch defaults to offline checks.

WebSocket Snap Quote uses depth quantities in units. REST FULL is the fallback. Historical Angel NFO volume is converted from lots. Signals use completed history. Decisions expire after the intended entry minute. Buys and sells require sufficient visible quantity for the whole paper order, an uncrossed book no older than two seconds and exchange timestamps at least 200 ms beyond the decision. Growth can reduce new whole lots for liquidity. Stops use observed bids and completed candles. The first minute uses post-fill observations only. No retrospective fills or expiry prices are manufactured. Missing data and unresolved expiry require review. Run time, login/session coexistence with F1, feed availability and order queue effects remain forward-test risks.

GitHub writes only data/growth.json via an optimistic SHA check. A failed sync retries with new entries suspended. If a job fails, compare its recovery artifact with the latest ledger before restarting. Never overwrite a newer ledger with a stale artifact. Check the exchange calendar before the new year. The bundled holiday list covers 2026.

## Telegram

During Growth sessions the configured chat can use /status /portfolio /positions /today /weekly /monthly /strategies /equity /risk /trades /stats /shadow /futures and /help. F1 journal totals are from checkout. Open MTM uses the latest observed bid before fees. Drawdown in chat is realized. Entry, exit, stop changes and day-end coverage are automatic. Period summaries use exit dates. Review missing decision minutes, stale depth, restart gaps, duplicate messages and cost drift in the first live paper sessions.

## Acceptance

Run python -m unittest discover -s tests. Local historical acceptance additionally needs DuckDB and the original private research extracts under scratch and outputs. Run python tools/growth_parity.py without optimization. The checks compare 2023 through June 2026 with archived candidate IDs, lot counts and net results, using the original five-minute liquidity inputs and historical fees and slip. NIFTY signals are recomputed against archived strike picks. Bank signals and contracts are recomputed. This is a regression against the selected research universe. Skipped NIFTY contracts, future execution quality and out-of-sample profitability are outside this check.

| Book | Costs | Trades | Net INR |
| --- | --- | ---: | ---: |
| Growth | standard | 294 | 589458.83 |
| Growth | double | 296 | 519271.47 |
| Shadow | standard | 296 | 422161.77 |
| Shadow | double | 297 | 375183.79 |

## Market data health

Hybrid F1 checks each five-minute decision at about nine seconds past the boundary. It reads NIFTY spot and futures in batches, refreshing 15 minutes of overlap and retaining the last processed boundary until the strategy advances. Failed reads are reported as stale. Late F1 catch-up uses historical open prices under its existing paper rules. These prices are not evidence that a late alert could have traded at the earlier open.

Each job paces its history calls separately and backs off on throttling. This does not reserve account-wide capacity. Growth gives entry scans the original one-minute deadline, reuses confirmed option windows, and records missed windows instead of creating fills. Check /status for Growth history counters and the last scan. The ledger records API-accepted dashboard command names and times without message text or chat IDs. These are delivery acknowledgments, not read receipts.
