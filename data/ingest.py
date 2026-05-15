"""
data/ingest.py

Establishes and maintains a persistent WebSocket connection to the Massive
(*delayed*) data feed, streams second-resolution OHLCV bars for a
defined universe of tickers, and buffers the most recent bars per ticker
in a rolling deque for downstream consumption by the feature engineering
layer. Handles authentication, subscription, and reconnection automatically
via the Massive Python client.
"""

import logging, os
from collections import deque
from datetime import datetime, timezone
from typing import List

from dotenv import load_dotenv
from massive import WebSocketClient
from massive.websocket.models import WebSocketMessage
from data.clean import clean_bar

# Parameters
from config.settings import (
    BUFFER_SIZE,
    FEED,
    EV_MINUTE,
    EV_SECOND
)

# ---------------------------------------------------------------------------
# Environment and logging setup
# ---------------------------------------------------------------------------

# Load API key from config/.env
load_dotenv(dotenv_path="config/.env")
API_KEY = os.getenv("MASSIVE_API_KEY")

# Module-level logger - inherits config from config/logger.py when run
# as part of the full system, falls back to basic config in __main__
logger=logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Bar buffer
# ---------------------------------------------------------------------------

# Module-level buffer storing recent second bars per ticker.
# Structured as {ticker: deque([bar_dict, bar_dict, ...])} where each
# bar_dict contains the parsed fields from a Massive "A" event.
#
# deque with maxlen=BUFFER_SIZE automatically evicts the oldest bar when
# a new one is appended and the buffer is full — no manual cleanup needed.
#
# This is module-level (not passed around) because the Massive message
# handler has a fixed signature and needs buffer access without arguments.
#
# Downstream code (features/) reads from this buffer and converts to
# numpy arrays or DataFrames for vectorized computation. That conversion
# happens at the data/feature boundary, never here.
bar_buffer: dict[str, deque] = {}


def init_buffer(tickers: List[str]) -> None:
    """Initialize the bar buffer with an empty deque for each ticker.

    Must be called before the WebSocket connection is opened so that
    the message handler has a pre-allocated deque to append into for
    every ticker in the universe. Tickers that arrive in messages but
    are not in the buffer are dropped with a warning.

    Args:
        tickers: List of ticker symbols in the trading universe.
                 Should match exactly what is passed to build_subscriptions().
    """
    global bar_buffer
    bar_buffer = {ticker: deque(maxlen=BUFFER_SIZE) for ticker in tickers}
    logger.info(f"Buffer initialized for {len(tickers)} tickers")


# ---------------------------------------------------------------------------
# Message handler
# ---------------------------------------------------------------------------

def handle_msg(msgs: List[WebSocketMessage]) -> None:
    """Process a batch of incoming WebSocket messages from Massive.

    Massive pushes messages as a JSON array. During high-volume periods
    multiple bar events may be bundled into a single delivery. This handler
    iterates over every message in the batch, filters for second bar events
    only ("A"), parses the relevant fields, converts timestamps from Unix
    milliseconds to UTC datetimes, and appends the resulting bar dict to
    the buffer for that ticker.

    Messages for tickers not in the buffer (i.e. not in the universe) are
    silently dropped. Non-"A" event types (e.g. status messages sent by
    the server on connect and auth) are also dropped.

    Args:
        msgs: List of WebSocketMessage objects delivered by the Massive
              client. Always a list even if only one message arrived.
    """
    for msg in msgs:
        # Drop anything that is not a second bar event.
        # The server also sends status/auth confirmation messages with
        # ev="status" — these are not bars and should be ignored.
        if msg.event_type != EV_SECOND:
            continue

        ticker = msg.symbol

        # Drop bars for tickers outside our universe. This can happen if
        # a wildcard subscription is used, or if the universe changes
        # mid-session without restarting the connection.
        if ticker not in bar_buffer:
            logger.warning(f"Received bar for unknown ticker {ticker} — dropping")
            continue

        # Parse the bar fields into a flat dict. Timestamps arrive as
        # Unix milliseconds and are converted to UTC datetime objects
        # so downstream code never has to deal with raw epoch integers.
        bar = {
            "ticker":     ticker,
            "open":       msg.open,
            "high":       msg.high,
            "low":        msg.low,
            "close":      msg.close,
            "volume":     msg.volume,
            "vwap":       msg.vwap,
            "start":      datetime.fromtimestamp(msg.start_timestamp / 1000, tz=timezone.utc),
            "end":        datetime.fromtimestamp(msg.end_timestamp / 1000, tz=timezone.utc),
        }

        # Clean the bar before bufferin, drop if any check fails
        bar = clean_bar(bar)
        if bar is None:
            continue

        # Append to the rolling buffer, oldest bar drops off automatically
        # once BUFFER_SIZE is reached.
        bar_buffer[ticker].append(bar)

        logger.debug(f"{ticker} bar appended | close={bar['close']} | end={bar['end']}")

# ---------------------------------------------------------------------------
# Subscription builder
# ---------------------------------------------------------------------------

def build_subscriptions(tickers: List[str], event_type: str = EV_SECOND) -> List[str]:
    """Build a list of Massive WebSocket subscription strings for a given
    universe of tickers and event type.

    Massive subscription strings follow the format "{event_type}.{ticker}".
    For example, second bar subscriptions for AAPL and MSFT would be
    ["A.AAPL", "A.MSFT"]. This function constructs that list from a plain
    ticker list so the rest of the system never has to know the formatting
    convention.

    Args:
        tickers:    List of ticker symbols in the trading universe.
        event_type: Massive event type prefix. Defaults to EV_SECOND ("A").
                    Pass EV_MINUTE ("AM") for minute bars if needed later.

    Returns:
        List of subscription strings ready to pass directly to WebSocketClient.

    Example:
        >>> build_subscriptions(["AAPL", "MSFT"])
        ['A.AAPL', 'A.MSFT']
    """
    return [f"{event_type}.{ticker}" for ticker in tickers]

# ---------------------------------------------------------------------------
# Connection manager
# ---------------------------------------------------------------------------

def start_stream(tickers: List[str], feed: str = FEED) -> None:
    """Initialize the bar buffer and start the Massive WebSocket stream.

    This is the primary entry point for the data pipeline. It handles the
    full startup sequence: buffer initialization, subscription construction,
    and WebSocket connection. The Massive client handles authentication,
    reconnection on network drops, and keepalive PING/PONG automatically.

    The stream runs indefinitely until the process is interrupted (Ctrl+C)
    or an unrecoverable error occurs. All incoming bars are passed to
    handle_msg, which appends parsed bars to bar_buffer.

    Note: feed defaults to the delayed endpoint for the Starter tier.
    Switch to "socket.massive.com" for real-time data on the Advanced tier.

    Args:
        tickers: List of ticker symbols to subscribe to. Must be non-empty.
        feed:    Massive WebSocket host. Defaults to 15-minute delayed feed.

    Raises:
        ValueError: If tickers list is empty.
        RuntimeError: If API key is not found in environment.
    """
    if not tickers:
        raise ValueError("Ticker list is empty — cannot start stream")

    if not API_KEY:
        raise RuntimeError("MASSIVE_API_KEY not found — check config/.env")

    # Initialize buffer before opening connection so handle_msg has a
    # pre-allocated deque ready for every ticker from the first bar
    init_buffer(tickers)

    subscriptions = build_subscriptions(tickers)
    logger.info(f"Starting stream for {len(tickers)} tickers via {feed}")

    ws = WebSocketClient(
        api_key=API_KEY,
        subscriptions=subscriptions,
        feed=feed,
    )

    # ws.run() blocks indefinitely — it only returns on unrecoverable error
    # or KeyboardInterrupt. The client handles reconnection internally.
    ws.run(handle_msg=handle_msg)

# ---------------------------------------------------------------------------
# Snapshot of deque
# ---------------------------------------------------------------------------

def log_buffer_snapshot(tickers: List[str], n: int = 3) -> None:
    """Print the most recent n bars from each ticker's buffer.

    Args:
        tickers: Tickers to snapshot.
        n:       Number of most recent bars to show per ticker.
    """
    for ticker in tickers:
        buf = bar_buffer.get(ticker)
        if not buf:
            logger.info(f"{ticker}: buffer empty")
            continue
        logger.info(f"{ticker} | {len(buf)} bars buffered | last {n}:")
        for bar in list(buf)[-n:]:
            logger.info(f"  {bar}")

# ---------------------------------------------------------------------------
# __main__ block - Mock test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    import time
    import threading
    from unittest.mock import MagicMock
    from datetime import timedelta
    from data.clean import detect_halt
    from typing import Optional, List

    TEST_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]

    # -----------------------------------------------------------------------
    # Mock test 1: bar ingestion and cleaning
    # -----------------------------------------------------------------------
    logger.info("--- Running mock bar ingestion test ---")
    init_buffer(TEST_TICKERS)

    mock_msg = MagicMock()
    mock_msg.event_type = EV_SECOND
    mock_msg.symbol     = "AAPL"
    mock_msg.open       = 210.00
    mock_msg.high       = 210.50
    mock_msg.low        = 209.80
    mock_msg.close      = 210.25
    mock_msg.volume     = 1500
    mock_msg.vwap       = 210.20

    # Simulate a valid delayed bar using current time minus 15-minute offset
    now_ms   = int(time.time() * 1000)
    delay_ms = 15 * 60 * 1000
    mock_msg.start_timestamp = now_ms - delay_ms - 1000
    mock_msg.end_timestamp   = now_ms - delay_ms

    handle_msg([mock_msg])

    assert len(bar_buffer["AAPL"]) == 1, "Buffer should have exactly 1 bar"
    assert bar_buffer["AAPL"][0]["close"] == 210.25, "Close price mismatch"
    logger.info(f"Mock bar: {bar_buffer['AAPL'][0]}")
    logger.info("--- Mock bar ingestion test passed ---")

    # -----------------------------------------------------------------------
    # Mock test 2: halt detection
    # -----------------------------------------------------------------------
    logger.info("--- Running halt detection test ---")

    # Inject a stale bar for MSFT backdated well beyond the halt threshold
    bar_buffer["MSFT"].append({
        "ticker": "MSFT",
        "open":   420.00,
        "high":   421.00,
        "low":    419.00,
        "close":  420.50,
        "volume": 1000,
        "vwap":   420.30,
        "start":  datetime.now(tz=timezone.utc) - timedelta(minutes=17),
        "end":    datetime.now(tz=timezone.utc) - timedelta(minutes=17),
    })

    halted = detect_halt(TEST_TICKERS, bar_buffer)
    assert "MSFT" in halted,   "MSFT should be flagged as halted"
    assert "AAPL" not in halted, "AAPL should not be flagged"
    logger.info(f"Halted tickers: {halted}")
    logger.info("--- Halt detection test passed ---")

    # -----------------------------------------------------------------------
    # Live stream with periodic buffer snapshot
    # -----------------------------------------------------------------------
    # Reset buffer before live stream so mock bars don't pollute real data
    init_buffer(TEST_TICKERS)

    t = threading.Thread(target=start_stream, args=(TEST_TICKERS,), daemon=True)
    t.start()

    while True:
        time.sleep(10)
        log_buffer_snapshot(TEST_TICKERS)
        halted = detect_halt(TEST_TICKERS, bar_buffer)
        if halted:
            logger.warning(f"Halted tickers detected: {halted}")
