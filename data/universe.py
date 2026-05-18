"""
data/universe.py

Builds the daily trading universe by querying the Massive REST API each
morning before market open. Pulls all active US equities, filters by price,
volume, type, and SIC-based sector classification, and returns a clean list
of tickers ready for WebSocket subscription. SIC sector lookups are cached
locally in data/outputs/sic_cache.csv after the first run to avoid repeated
per-ticker API calls. The universe is stable within a session — built once
at startup and not updated intraday.
"""

import csv
import logging
import os
from datetime import date
from typing import Optional

from dotenv import load_dotenv
from massive import RESTClient

from config.settings import (
    EXCLUDE_ETFS,
    EXCLUDE_OTC,
    INCLUDED_SECTORS,
    MAX_PRICE,
    MIN_AVG_DAILY_VOLUME,
    MIN_PRICE,
    SIC_SECTOR_MAP,
)

load_dotenv(dotenv_path="config/.env")
API_KEY = os.getenv("MASSIVE_API_KEY")

logger = logging.getLogger(__name__)

SIC_CACHE_PATH = "data/outputs/sic_cache.csv"


# ---------------------------------------------------------------------------
# SIC helpers
# ---------------------------------------------------------------------------

def sic_to_sector(sic_code: Optional[str]) -> Optional[str]:
    """Map a SIC code string to a GICS sector name using SIC_SECTOR_MAP.

    Iterates through the entire sector map rather than stopping at the first
    match, so specific overrides at the end of SIC_SECTOR_MAP take precedence
    over broad range entries earlier in the list.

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
            result = sector

    return result


# ---------------------------------------------------------------------------
# SIC cache
# ---------------------------------------------------------------------------

def load_sic_cache() -> dict[str, Optional[str]]:
    """Load the local SIC sector cache from disk.

    The cache maps ticker symbols to their resolved GICS sector string.
    Avoids repeated per-ticker API calls on subsequent universe builds.
    Returns an empty dict if the cache file does not exist yet.

    Returns:
        Dict mapping ticker -> sector string, or ticker -> None if the
        ticker had no resolvable SIC mapping when last fetched.
    """
    if not os.path.exists(SIC_CACHE_PATH):
        logger.info("No SIC cache found — will build from API on first run")
        return {}

    cache = {}
    with open(SIC_CACHE_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cache[row["ticker"]] = row["sector"] if row["sector"] else None

    logger.info(f"Loaded SIC cache for {len(cache)} tickers")
    return cache


def save_sic_cache(cache: dict[str, Optional[str]]) -> None:
    """Persist the SIC sector cache to disk at SIC_CACHE_PATH.

    Written as a CSV with columns: ticker, sector. Sector is empty string
    for tickers with no resolvable SIC mapping. Called automatically after
    any new tickers are fetched from the API.

    Args:
        cache: Dict mapping ticker -> sector string or None.
    """
    os.makedirs("data/outputs", exist_ok=True)
    with open(SIC_CACHE_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ticker", "sector"])
        writer.writeheader()
        for ticker, sector in sorted(cache.items()):
            writer.writerow({"ticker": ticker, "sector": sector or ""})

    logger.info(f"SIC cache saved for {len(cache)} tickers")


def fetch_sic_for_tickers(
    client: RESTClient,
    tickers: list[str],
    cache: dict[str, Optional[str]],
) -> dict[str, Optional[str]]:
    """Fetch SIC-derived sector for tickers not already in the cache.

    Only hits the ticker overview API endpoint for tickers missing from
    the local cache. Appends results to the cache dict in place and saves
    to disk when done. On subsequent runs with a warm cache this function
    returns immediately without any API calls.

    Args:
        client:  Authenticated Massive RESTClient instance.
        tickers: List of ticker symbols to resolve.
        cache:   Existing cache dict — updated in place.

    Returns:
        Updated cache dict with all requested tickers resolved.
    """
    missing = [t for t in tickers if t not in cache]

    if not missing:
        logger.info("All tickers in SIC cache — no API calls needed")
        return cache

    logger.info(f"Fetching SIC data for {len(missing)} uncached tickers")

    for ticker in missing:
        try:
            detail = client.get_ticker_details(ticker, date=str(date.today()))
            sic    = getattr(detail, "sic_code", None)
            cache[ticker] = sic_to_sector(sic)
        except Exception as e:
            logger.warning(f"Failed to fetch SIC for {ticker}: {e} — caching as None")
            cache[ticker] = None

    save_sic_cache(cache)
    return cache


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

def fetch_snapshot_volume_price(client: RESTClient) -> dict[str, dict]:
    """Fetch the full market snapshot and extract prev-day volume and close
    price per ticker in a single API call.

    Uses prev_day fields rather than day fields because this function runs
    before market open when the current session has not yet started and
    day fields are zero.

    Args:
        client: Authenticated Massive RESTClient instance.

    Returns:
        Dict mapping ticker -> {"volume": float, "close": float}.
        Tickers with missing prev_day data are excluded.
    """
    logger.info("Fetching full market snapshot for volume/price filtering")
    snapshot_data = {}

    try:
        snapshots = client.get_snapshot_all("stocks")
        for snap in snapshots:
            vol   = getattr(snap.prev_day, "volume", None)
            close = getattr(snap.prev_day, "close",  None)
            if vol is not None and close is not None:
                snapshot_data[snap.ticker] = {"volume": vol, "close": close}
    except Exception as e:
        logger.error(f"Failed to fetch market snapshot: {e}")

    logger.info(f"Snapshot fetched for {len(snapshot_data)} tickers")
    return snapshot_data


# ---------------------------------------------------------------------------
# Universe builder
# ---------------------------------------------------------------------------

def build_universe(max_tickers: Optional[int] = None) -> list[str]:
    """Build the daily trading universe from Massive REST API data.

    Called once each morning before market open. Applies filters in order:
        1. Active US stocks only
        2. Exclude OTC if configured
        3. Exclude ETFs if configured
        4. Price range filter via prev_day snapshot
        5. Minimum average daily volume filter via prev_day snapshot
        6. Sector filter via cached SIC code mapping

    SIC sector data is loaded from local cache on all runs after the first.
    Only tickers missing from the cache trigger API calls, keeping subsequent
    runs fast regardless of universe size.

    Args:
        max_tickers: Optional cap on universe size for development. None
                     means no cap — use the full filtered universe.

    Returns:
        Sorted list of ticker symbols passing all filters.
        Returns empty list if the ticker list API call fails entirely.

    Raises:
        RuntimeError: If MASSIVE_API_KEY is not set in environment.
    """
    if not API_KEY:
        raise RuntimeError("MASSIVE_API_KEY not found — check config/.env")

    client = RESTClient(api_key=API_KEY)
    logger.info("Building trading universe")

    # --- Step 1: Fetch all active US stock tickers ---
    all_tickers = []
    try:
        for ticker in client.list_tickers(
            market="stocks",
            active=True,
            limit=1000,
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
    if EXCLUDE_ETFS:
        all_tickers = [t for t in all_tickers if t.type != "ETF"]
        logger.info(f"{len(all_tickers)} tickers after ETF filter")

    # --- Steps 4 & 5: Price and volume filter via snapshot ---
    snapshot = fetch_snapshot_volume_price(client)

    price_vol_filtered = []
    for t in all_tickers:
        data = snapshot.get(t.ticker)
        if data is None:
            continue
        if not (MIN_PRICE <= data["close"] <= MAX_PRICE):
            continue
        if data["volume"] < MIN_AVG_DAILY_VOLUME:
            continue
        price_vol_filtered.append(t)

    logger.info(f"{len(price_vol_filtered)} tickers after price/volume filter")

    # --- Step 6: Sector filter via cached SIC mapping ---
    # Load cache, fetch only missing tickers from API, then filter.
    # On first run this takes ~60s for 1500 tickers. All subsequent runs
    # return immediately from cache with no API calls.
    cache = load_sic_cache()
    tickers_to_resolve = [t.ticker for t in price_vol_filtered]
    cache = fetch_sic_for_tickers(client, tickers_to_resolve, cache)

    universe = []
    for t in price_vol_filtered:
        sector = cache.get(t.ticker)
        if sector is None:
            # No SIC mapping — include by default rather than silently drop
            logger.debug(f"{t.ticker} has no SIC mapping — including by default")
            universe.append(t.ticker)
            continue
        if sector in INCLUDED_SECTORS:
            universe.append(t.ticker)

    logger.info(f"{len(universe)} tickers after sector filter")

    universe = sorted(universe)

    if max_tickers is not None:
        universe = universe[:max_tickers]
        logger.info(f"Universe capped at {max_tickers} tickers")

    logger.info(f"Final universe: {len(universe)} tickers")
    return universe


# ---------------------------------------------------------------------------
# __main__ — tests
# ---------------------------------------------------------------------------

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
    # First run: slow — fetches SIC data from API and builds cache
    # Subsequent runs: fast — loads from data/outputs/sic_cache.csv
    logger.info("--- Building universe (capped at 20 for dev) ---")
    universe = build_universe(max_tickers=20)
    logger.info(f"Universe sample: {universe}")
    assert len(universe) > 0, "Universe should not be empty"
    logger.info("--- Universe build test passed ---")