"""
Configuration module for Nifty & BankNifty Options + Nifty Futures Portfolio Engine.
Architecture:
Options Core (INR 38,000 pool, 3 slots <= INR 9,500/trade):
1. Strategy 1: Nifty 15M Directional Breakout (Trend Aligned ATM, SL -14%, TP +60%)
2. Strategy 2: BankNIFTY 15M Directional Breakout (Trend Aligned 100-pt OTM, SL -25%, TP +80%)
3. Strategy 3: Nifty 1M Pullback Option Scalper (Paper Only - Target +10%, SL -11.5%, 1-Loss Kill Switch)

Futures Core (Dedicated INR 3,50,000 pool, Overnight ON):
F1. Futures F1: Nifty 15M SMA 10/30 Trend (2.0x ATR SL, RSI 50/50, Opposite-Cross Reversal)
"""
from dataclasses import dataclass, field
from typing import List

@dataclass
class TradingConfig:
    # Asset settings
    INDEX_NAME: str = "NIFTY"
    LOT_SIZE: int = 65  # Official NSE Nifty standard lot size
    BANKNIFTY_LOT_SIZE: int = 30  # Official NSE BankNifty standard lot size
    STRIKE_STEP: int = 50  # Nifty strike intervals
    BANKNIFTY_STRIKE_STEP: int = 100  # BankNifty strike intervals
    
    # Capital and risk controls (Options Core)
    INITIAL_CAPITAL: float = 38000.0  # Options portfolio starting capital (shared historical baseline)
    MAX_CAPITAL_PER_TRADE: float = 9500.0  # Safe cap per option trade to preserve buffer
    MAX_CONCURRENT_POSITIONS: int = 3  # Maximum concurrent active option positions (S1, S2, S3)
    DYNAMIC_STRIKE_ENABLED: bool = True  # Dynamically pick cheaper OTM strike if premium exceeds budget
    DYNAMIC_MIN_PREMIUM: float = 25.0  # Ensure candidate strike has sufficient delta & liquidity
    
    # Execution & Charges (Indian Stock Market)
    BROKERAGE_PER_ORDER: float = 20.0  # Angel One flat brokerage (INR 20 per order)
    STT_PCT_ON_SELL: float = 0.0015  # STT 0.15% on option sell turnover
    EXCHANGE_TURNOVER_PCT: float = 0.000355299  # 0.0355299% NSE exchange charge
    GST_PCT: float = 0.18  # 18% GST on (Brokerage + Exchange turnover)
    SEBI_CHARGES_PCT: float = 0.000001  # INR 10 per crore
    STAMP_DUTY_PCT_BUY: float = 0.00003  # 0.003% on buy value
    SLIPPAGE_PCT: float = 0.005  # 0.5% realistic execution slippage
    
    # Greeks & Market Parameters
    RISK_FREE_RATE: float = 0.07  # RBI repo / risk-free rate ~7%
    DEFAULT_IV: float = 0.15  # Benchmark IV 15%
    
    # Timing (IST)
    MARKET_START_TIME: str = "09:15"
    TRADE_START_TIME: str = "09:30"
    SQUARE_OFF_TIME: str = "15:15"

    # =========================================================================
    # CORE STRATEGY PARAMETERS
    # =========================================================================

    # STRATEGY 1: NIFTY 15M DIRECTIONAL BREAKOUT
    S1_ENABLED: bool = True
    S1_BOX_START: str = "09:15"
    S1_BOX_END: str = "09:30"
    S1_BUFFER_PTS: float = 8.0  # 8.0 pt breakout buffer
    S1_MAX_BOX_PCT: float = 0.30  # Filter out boxes wider than 0.30% to avoid chop
    S1_USE_EMA_TREND: bool = True  # Confirm Spot > 20-EMA for CE, Spot < 20-EMA for PE
    S1_SL_PCT: float = 0.14  # -14% tight stop loss
    S1_TARGET_PCT: float = 0.60  # +60% profit target
    S1_ENTRY_CUTOFF: str = "13:00"  # Avoid low-conviction afternoon chop
    S1_MAX_BUDGET: float = 9500.0

    # STRATEGY 2: BANKNIFTY 15M DIRECTIONAL BREAKOUT
    S2_ENABLED: bool = True
    S2_BOX_START: str = "09:15"
    S2_BOX_END: str = "09:30"
    S2_BUFFER_PTS: float = 40.0  # 40.0 pt breakout buffer
    S2_MAX_BOX_PCT: float = 1.20  # Filter out boxes wider than 1.20%
    S2_USE_EMA_TREND: bool = True  # Confirm Spot > 20-EMA for CE, Spot < 20-EMA for PE
    S2_OTM_OFFSET: int = 100  # 100-pt OTM option
    S2_SL_PCT: float = 0.25  # -25% stop loss
    S2_TARGET_PCT: float = 0.80  # +80% profit target
    S2_TRAIL_TRIGGER_PCT: float = 0.50  # Profit trigger (+50%) to lock return floor
    S2_TRAIL_FLOOR_PCT: float = 0.10  # Guaranteed return floor (+10%) once trigger reached
    S2_ENTRY_CUTOFF: str = "13:00"  # Avoid low-conviction afternoon chop
    S2_MAX_BUDGET: float = 9500.0

    # STRATEGY 3: NIFTY 1M PULLBACK OPTION SCALPER (PAPER TRADE ONLY; FORMERLY STRATEGY 4)
    S3_ENABLED: bool = True
    S3_PAPER_ONLY: bool = True
    S3_FAST_EMA: int = 9
    S3_SLOW_EMA: int = 21
    S3_TREND_EMA: int = 50
    S3_TARGET_PCT: float = 0.10  # +10% target on ATM option premium
    S3_SL_PCT: float = 0.115     # -11.5% stop loss on ATM option premium
    S3_MAX_WINS: int = 4         # Max 4 wins per day
    S3_MAX_LOSSES: int = 1       # Single-loss kill switch: 1 loss terminates trading for the day
    S3_START_TIME: str = "09:20" # Avoid opening 09:15 wicks
    S3_ENTRY_CUTOFF: str = "14:30" # Avoid late-day decay
    S3_COOLDOWN_MINS: int = 10   # 10-minute cooldown between trades
    S3_SKIP_TUESDAY: bool = False # False = All days active, True = Skip Tuesday expiry
    S3_MAX_BUDGET: float = 9500.0

    # =========================================================================
    # FUTURES TREND ENGINE (DEDICATED CAPITAL POOL & OVERNIGHT PERSISTENCE)
    # =========================================================================
    F1_ENABLED: bool = True
    F1_PAPER_ONLY: bool = True
    F1_STRATEGY_NAME: str = "Futures F1: Nifty 15M SMA 10/30 Trend"
    FUTURES_INITIAL_CAPITAL: float = 350000.0  # Recommended 1-lot pool (margin + drawdown cushion)
    FUTURES_MARGIN_PER_LOT: float = 165000.0   # Approximate NSE span + exposure margin per lot
    FUTURES_LOTS: int = 1
    FUTURES_SLIPPAGE_PTS: float = 1.0          # 1.0 index point slippage per side
    F1_TIMEFRAME_MINS: int = 15
    F1_FAST_SMA: int = 10
    F1_SLOW_SMA: int = 30
    F1_ATR_LEN: int = 14
    F1_ATR_SL_MULT: float = 2.0                # SL = signal close +/- 2.0 * ATR(14)
    F1_RSI_LEN: int = 14
    F1_RSI_BULL: float = 50.0                  # Long filter: RSI > 50
    F1_RSI_BEAR: float = 50.0                  # Short filter: RSI < 50
    F1_OVERNIGHT: bool = True                  # Hold multi-day overnight swings
    F1_EXIT_MODE: str = "reversal"             # Exit on SL hit or opposite SMA 10/30 crossover
    F1_ROLLOVER_TIME: str = "15:00"            # Expiry-day rollover window (while CI loop active)

    # Risk Controls
    MAX_DAILY_LOSS: float = 2500.0  # Max option account daily loss limit
    MAX_TRADES_PER_DAY: int = 4  # Max trades across option portfolio per day

    ACTIVE_STRATEGIES: List[str] = field(default_factory=lambda: [
        "Strategy 1: Nifty 15M Directional Breakout",
        "Strategy 2: BankNIFTY 15M Directional Breakout",
        "Strategy 3: Nifty 1M Pullback Scalper",
    ])
    FUTURES_STRATEGIES: List[str] = field(default_factory=lambda: [
        "Futures F1: Nifty 15M SMA 10/30 Trend",
    ])

config = TradingConfig()


def option_charges(buy_value, sell_value, trade_date, legs=1):
    """Estimated round-trip charges for purchased options, in rupees."""
    date_key = str(trade_date)[:10]
    stt_rate = config.STT_PCT_ON_SELL if date_key >= "2026-04-01" else 0.001
    if date_key < "2024-10-01":
        stt_rate = 0.000625
    turnover = buy_value + sell_value
    brokerage = 2 * legs * config.BROKERAGE_PER_ORDER
    exchange_rate = config.EXCHANGE_TURNOVER_PCT if date_key >= "2026-03-01" else 0.0003503
    ipft_rate = 0.000000001 if date_key >= "2026-03-01" else 0.000005
    exchange = turnover * (exchange_rate + ipft_rate)
    sebi = turnover * config.SEBI_CHARGES_PCT
    gst = (brokerage + exchange + sebi) * config.GST_PCT
    return round(brokerage + exchange + sebi + gst + sell_value * stt_rate
                 + buy_value * config.STAMP_DUTY_PCT_BUY, 2)


def futures_charges(buy_value, sell_value, trade_date, lots=1):
    """Estimated round-trip NSE F&O statutory charges & brokerage for NIFTY Futures, in rupees."""
    date_key = str(trade_date)[:10]
    if date_key >= "2026-04-01":
        stt_rate = 0.0005
    elif date_key >= "2024-10-01":
        stt_rate = 0.0002
    elif date_key >= "2023-04-01":
        stt_rate = 0.000125
    else:
        stt_rate = 0.0001
    turnover = float(buy_value) + float(sell_value)
    brokerage = 2 * lots * config.BROKERAGE_PER_ORDER
    exchange = turnover * 0.000019
    sebi = turnover * config.SEBI_CHARGES_PCT
    gst = (brokerage + exchange + sebi) * config.GST_PCT
    stt = float(sell_value) * stt_rate
    stamp = float(buy_value) * 0.00002
    return round(brokerage + exchange + sebi + gst + stt + stamp, 2)
