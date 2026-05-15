"""
data/clean.py

Validates and cleans individual second-resolution OHLCV bars in the critical
path between ingestion and buffering. Exports clean_bar(), which is called by
handle_msg() in ingest.py on every incoming bar before it enters the buffer.
Bad bars are dropped by returning None rather than raising exceptions, keeping
the pipeline non-blocking. Also exports detect_halt(), which runs on a
separate cadence outside the critical path to flag tickers exhibiting
abnormal gaps consistent with a trading halt.
"""

import logging
from typing import Optional, List
from datetime import datetime, timezone, timedelta

# Parameters
from config.settings import (
    MAX_PRICE_DEVIATION,
    MIN_VOLUME,
    MAX_BAR_AGE_SECONDS,
    HALT_GAP_THRESHOLD_SECONDS,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# clean_bar()
# ---------------------------------------------------------------------------

def clean_bar(bar: dict) -> Optional[dict]:
    """Validate and clean a single second-resolution OHLCV bar.

    Called by handle_msg() in ingest.py on every incoming bar before it
    is appended to the buffer. Returns the bar unchanged if valid, or None
    if it fails any check. Returning None signals handle_msg() to drop the
    bar silently. Never raises exceptions — all failures are logged and
    swallowed to keep the pipeline non-blocking.

    Checks performed in order:
        1. OHLC internal consistency (high >= low, high >= open/close, etc.)
        2. Non-positive prices or volume
        3. Minimum volume threshold
        4. Close price deviation from VWAP (bad tick detection)
        5. Bar age relative to current UTC time (stale bar detection)

    Args:
        bar: Parsed bar dict as produced by handle_msg() in ingest.py.
             Expected keys: ticker, open, high, low, close, volume, vwap,
             start, end (UTC datetime).

    Returns:
        The original bar dict if all checks pass, or None if dropped.
    """
    ticker = bar["ticker"]

    # --- 1. OHLC consistency ---
    # These relationships must hold by definition. Any violation means
    # the bar was corrupted in transit or is a data provider error.
    o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]

    if not (h >= o and h >= c and h >= l):
        logger.warning(f"{ticker} | dropped: high {h} inconsistent with OHLC")
        return None

    if not (l <= o and l <= c and l <= h):
        logger.warning(f"{ticker} | dropped: low {l} inconsistent with OHLC")
        return None

    # --- 2. Non-positive prices ---
    # Zero or negative values in any price field are unambiguous data errors.
    # Volume of zero is handled separately below for a more specific message.
    if any(bar[field] <= 0 for field in ("open", "high", "low", "close")):
        logger.warning(f"{ticker} | dropped: non-positive price in OHLC")
        return None

    # --- 3. Minimum volume ---
    # Zero-volume bars occasionally appear near open and close. They carry
    # no real price information and can distort VWAP-based calculations.
    if bar["volume"] < MIN_VOLUME:
        logger.warning(f"{ticker} | dropped: volume {bar['volume']} below minimum")
        return None

    # --- 4. Close deviation from VWAP ---
    # VWAP is the volume-weighted average price across all trades in the bar.
    # A close price far outside this range indicates an erroneous print —
    # a trade that occurred at an anomalous price and should not be trusted.
    # We use VWAP rather than the previous close because VWAP is internal
    # to the bar and does not require state from prior bars.
    if bar["vwap"] > 0:
        deviation = abs(bar["close"] - bar["vwap"]) / bar["vwap"]
        if deviation > MAX_PRICE_DEVIATION:
            logger.warning(
                f"{ticker} | dropped: close {c} deviates {deviation:.2%} from "
                f"VWAP {bar['vwap']} (max {MAX_PRICE_DEVIATION:.2%})"
            )
            return None

    # --- 5. Bar age ---
    # Bar end timestamp should be close to current UTC time on the delayed
    # feed. A bar more than MAX_BAR_AGE_SECONDS old beyond the expected
    # 15-minute delay suggests out-of-order delivery or a feed anomaly.

    # We account for the 15-minute delay offset on the Starter tier.
    # Bar end is in real UTC time. On delayed feed, bars arrive ~15 min late,
    # so we allow for the delay plus MAX_BAR_AGE_SECONDS of additional tolerance.
    now_utc = datetime.now(tz=timezone.utc)
    bar_age = (now_utc - bar["end"]).total_seconds()
    max_age = (15 * 60) + MAX_BAR_AGE_SECONDS

    if bar_age > max_age:
        logger.warning(
            f"{ticker} | dropped: bar age {bar_age:.1f}s exceeds "
            f"max {max_age}s"
        )
        return None

    return bar

# ---------------------------------------------------------------------------
# detect_halt()
# ---------------------------------------------------------------------------

def detect_halt(tickers: List[str], bar_buffer: dict) -> List[str]:
    """Detect tickers that may be experiencing a trading halt by checking
    for abnormal gaps between the most recent buffered bar and current time.

    Runs on a separate cadence outside the critical path — not called on
    every bar. A normal illiquid gap is 1-3 missing seconds. A gap beyond
    HALT_GAP_THRESHOLD_SECONDS suggests something unusual: a halt, a feed
    outage, or the market being closed.

    Does not modify the buffer or drop any bars. Returns a list of
    suspected halted tickers so the caller (execution layer) can decide
    how to handle open positions — typically by suspending new signals
    for affected tickers until bars resume.

    Args:
        tickers:    List of ticker symbols to check.
        bar_buffer: The module-level bar buffer from ingest.py.

    Returns:
        List of ticker symbols suspected to be halted. Empty list if none.
    """
    halted = []
    # Account for the 15-minute feed delay when computing gap
    now_utc = datetime.now(tz=timezone.utc) - timedelta(minutes=15)

    for ticker in tickers:
        buf = bar_buffer.get(ticker)

        # Skip tickers with empty buffers — not enough data to judge yet
        if not buf:
            continue

        most_recent_bar_time = buf[-1]["end"]
        gap_seconds = (now_utc - most_recent_bar_time).total_seconds()

        if gap_seconds > HALT_GAP_THRESHOLD_SECONDS:
            logger.warning(
                f"{ticker} | possible halt detected | "
                f"last bar {gap_seconds:.0f}s ago"
            )
            halted.append(ticker)

    return halted
