"""
data/universe.py

Builds the daily trading universe by querying the Massive REST API each
morning before market open. Pulls all active US equities, filters by price,
volume, type, and SIC-based sector classification, and returns a clean list
of tickers ready for WebSocket subscription. The universe is stable within
a session — built once at startup and not updated intraday.
"""

import logging
from typing import Optional
from datetime import date

from massive import RESTClient
from dotenv import load_dotenv
import os

from config.settings import (
    MIN_AVG_DAILY_VOLUME,
    MIN_PRICE,
    MAX_PRICE,
    EXCLUDE_OTC,
    EXCLUDE_ETFS,
    INCLUDED_SECTORS,
    SIC_SECTOR_MAP,
    API_KEY_ENV_VAR,
)

load_dotenv(dotenv_path="config/.env")
API_KEY = os.getenv("MASSIVE_API_KEY")

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SIC helpers
# ---------------------------------------------------------------------------

def sic_to_sector(sic_code: Optional[str]) -> Optional[str]:
    """Map a SIC code string to a GICS sector name using SIC_SECTOR_MAP.

    Iterates through the sector map in order. The overrides at the end of
    SIC_SECTOR_MAP take precedence because we check all ranges and return
    the last match, allowing specific overrides to supersede broad ranges.

    Args:
        sic_code: SIC code as a string (e.g. "7372"), or None if unavailable.

    Returns:
        GICS sector name string, or None if no mapping found.
    """
    if sic_code is None:
        return None

    try:
        code = int(sic_code)
    except ValueError:
        logger.warning(f"Invalid SIC code: {sic_code}")
        return None

    result = None
    for (low, high), sector in SIC_SECTOR_MAP:
        if low <= code <= high:
            # Don't break — allow later entries to override earlier ones
            # so specific overrides at the end of the map take precedence
            result = sector

    return result


# ---------------------------------------------------------------------------
# Snapshot filtering
# ---------------------------------------------------------------------------

def fetch_snapshot_volume_price(client: RESTClient) -> dict[str, dict]:
    """Fetch the full market snapshot and extract volume and price per ticker.

    Uses the full market snapshot endpoint which returns all tickers in a
    single request, avoiding per-ticker API calls for volume/price filtering.
    Returns a dict keyed by ticker with prev day volume and close price.

    Args:
        client: Authenticated Massive RESTClient instance.

    Returns:
        Dict mapping ticker -> {"volume": float, "close": float}
    """
    logger.info("Fetching full market snapshot for volume/price filtering")
    snapshot_data = {}

    try:
        snapshots = client.get_snapshot_all("stocks")
        for snap in snapshots:  # iterate directly, no .tickers
            ticker = snap.ticker
            vol   = getattr(snap.day,      "volume", None)
            close = getattr(snap.prev_day, "close",  None)
            if vol is not None and close is not None:
                snapshot_data[ticker] = {"volume": vol, "close": close}
    except Exception as e:
        logger.error(f"Failed to fetch market snapshot: {e}")

    logger.info(f"Snapshot fetched for {len(snapshot_data)} tickers")
    return snapshot_data


# ---------------------------------------------------------------------------
# Universe builder
# ---------------------------------------------------------------------------

def build_universe(max_tickers: Optional[int] = None) -> list[str]:
    """Build the daily trading universe from Massive REST API data.

    Called once each morning before market open. Queries all active US
    equities, applies price, volume, type, and sector filters, and returns
    a list of tickers ready to pass to data/ingest.py start_stream().

    Filter steps in order:
        1. Active US stocks only (no crypto, forex, indices)
        2. Exclude OTC if configured
        3. Exclude ETFs if configured
        4. Price range filter (MIN_PRICE to MAX_PRICE) via snapshot
        5. Minimum average daily volume filter via snapshot
        6. Sector filter via SIC code mapping

    Args:
        max_tickers: Optional cap on universe size. Useful during development
                     to limit WebSocket subscriptions and compute load.
                     None means no cap — use full filtered universe.

    Returns:
        List of ticker symbols passing all filters, sorted alphabetically.
        Returns empty list if API calls fail entirely.
    """
    if not API_KEY:
        raise RuntimeError("MASSIVE_API_KEY not found — check config/.env")

    client = RESTClient(api_key=API_KEY)
    logger.info("Building trading universe")

    # --- Step 1: Fetch all active US stock tickers ---
    # Filter to market=stocks and locale=us at the API level to reduce
    # the volume of results we need to process locally.
    all_tickers = []
    try:
        for ticker in client.list_tickers(
            market="stocks",
            active=True,
            limit=1000,       # max per page — client paginates automatically
        ):
            all_tickers.append(ticker)
    except Exception as e:
        logger.error(f"Failed to fetch ticker list: {e}")
        return []

    logger.info(f"Fetched {len(all_tickers)} active US stock tickers")

    # --- Step 2: Exclude OTC ---
    if EXCLUDE_OTC:
        all_tickers = [t for t in all_tickers if t.market != "otc"]
        logger.info(f"{len(all_tickers)} tickers after OTC filter")

    # --- Step 3: Exclude ETFs ---
    # Massive uses type="ETF" for exchange-traded funds
    if EXCLUDE_ETFS:
        all_tickers = [t for t in all_tickers if t.type != "ETF"]
        logger.info(f"{len(all_tickers)} tickers after ETF filter")

    # --- Step 4 & 5: Price and volume filter via snapshot ---
    snapshot = fetch_snapshot_volume_price(client)

    price_vol_filtered = []
    for t in all_tickers:
        data = snapshot.get(t.ticker)
        if data is None:
            # No snapshot data — ticker likely hasn't traded recently, skip
            continue
        if not (MIN_PRICE <= data["close"] <= MAX_PRICE):
            continue
        if data["volume"] < MIN_AVG_DAILY_VOLUME:
            continue
        price_vol_filtered.append(t)

    logger.info(f"{len(price_vol_filtered)} tickers after price/volume filter")

    # --- Step 5: Sector filter via SIC code ---
    # Fetch SIC code for each ticker via ticker overview endpoint.
    # This requires one API call per ticker — run only on the price/volume
    # filtered set to minimize API calls.
    universe = []
    for t in price_vol_filtered:
        try:
            detail = client.get_ticker_details(t.ticker, date=str(date.today()))
            sic    = getattr(detail, "sic_code", None)
            sector = sic_to_sector(sic)

            if sector is None:
                # No SIC mapping — include by default rather than exclude,
                # to avoid dropping legitimate tickers with missing metadata
                logger.debug(f"{t.ticker} has no SIC mapping — including by default")
                universe.append(t.ticker)
                continue

            if sector in INCLUDED_SECTORS:
                universe.append(t.ticker)

        except Exception as e:
            logger.warning(f"Failed to fetch details for {t.ticker}: {e} — skipping")
            continue

    logger.info(f"{len(universe)} tickers after sector filter")

    universe = sorted(universe)

    if max_tickers is not None:
        universe = universe[:max_tickers]
        logger.info(f"Universe capped at {max_tickers} tickers")

    logger.info(f"Final universe: {len(universe)} tickers")
    return universe



if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    # --- Unit test: SIC to sector mapping ---
    logger.info("--- Testing SIC to sector mapping ---")

    assert sic_to_sector("7372") == "Technology",  "7372 should map to Technology"
    assert sic_to_sector("6020") == "Financials",  "6020 should map to Financials"
    assert sic_to_sector("8000") == "Healthcare",  "8000 should map to Healthcare"
    assert sic_to_sector("4911") == "Utilities",   "4911 should map to Utilities"
    assert sic_to_sector(None)   is None,          "None SIC should return None"
    assert sic_to_sector("9999") is None,          "Unmapped SIC should return None"

    logger.info("--- SIC mapping test passed ---")

    # --- Live API test: build universe with small cap ---
    logger.info("--- Building universe (capped at 20 for dev) ---")
    universe = build_universe(max_tickers=20)
    logger.info(f"Universe sample: {universe}")
    assert len(universe) > 0, "Universe should not be empty"
    logger.info("--- Universe build test passed ---")