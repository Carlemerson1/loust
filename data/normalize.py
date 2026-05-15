"""
data/normalize.py

Cross-sectional normalization of the most recent close prices across the
trading universe. Called at each rebalance interval to produce a comparable
return signal across all instruments before feature engineering. Operates
on a snapshot of the bar buffer rather than modifying it in place.
"""

import logging
import numpy as np
from typing import Optional
from collections import deque

# Parameters
from config.settings import (
    MIN_UNIVERSE_FOR_NORM
)

logger = logging.getLogger(__name__)

# Minimum number of tickers with valid prices required to compute a
# meaningful cross-sectional z-score. Below this threshold the snapshot
# is considered too sparse and None is returned.
from config.settings import MIN_UNIVERSE_FOR_NORM


def get_cross_sectional_snapshot(
    bar_buffer: dict[str, deque]
) -> Optional[dict[str, float]]:
    """Extract the most recent close price per ticker from the bar buffer.

    Takes the last bar from each ticker's deque. Tickers with empty buffers
    are skipped and excluded from the snapshot rather than raising an error,
    since missing bars at any given second are normal for illiquid names.

    Args:
        bar_buffer: Module-level bar buffer from ingest.py.

    Returns:
        Dict mapping ticker to most recent close price, or None if fewer
        than MIN_UNIVERSE_FOR_NORM tickers have valid data.
    """
    snapshot = {}
    for ticker, buf in bar_buffer.items():
        if not buf:
            continue
        snapshot[ticker] = buf[-1]["close"]

    if len(snapshot) < MIN_UNIVERSE_FOR_NORM:
        logger.warning(
            f"Snapshot too sparse: {len(snapshot)} tickers with data, "
            f"need at least {MIN_UNIVERSE_FOR_NORM}"
        )
        return None

    return snapshot


def cross_sectional_zscore(
    snapshot: dict[str, float]
) -> Optional[dict[str, float]]:
    """Compute cross-sectional z-scores from a price snapshot.

    Z-scores each ticker's close price relative to the cross-sectional
    mean and standard deviation of the snapshot. A positive z-score means
    the ticker is expensive relative to the universe at this moment; a
    negative z-score means it is cheap. This relative ranking is the
    primary input to the mean-reversion signal.

    Returns None if cross-sectional standard deviation is zero or near-zero,
    which would produce undefined or numerically unstable z-scores. This
    can happen if all tickers have identical prices, which should never
    occur in practice but is guarded against defensively.

    Args:
        snapshot: Dict mapping ticker to most recent close price, as
                  returned by get_cross_sectional_snapshot().

    Returns:
        Dict mapping ticker to z-score, or None if std is near-zero.
    """
    tickers = list(snapshot.keys())
    prices  = np.array([snapshot[t] for t in tickers], dtype=float)

    mean = prices.mean()
    std  = prices.std()

    if std < 1e-8:
        logger.warning("Cross-sectional std near zero — skipping normalization")
        return None

    zscores = (prices - mean) / std

    return {ticker: float(z) for ticker, z in zip(tickers, zscores)}


def normalize_snapshot(
    bar_buffer: dict[str, deque]
) -> Optional[dict[str, float]]:
    """End-to-end normalization: extract snapshot and z-score in one call.

    This is the primary entry point called by the feature layer at each
    rebalance interval. Combines get_cross_sectional_snapshot() and
    cross_sectional_zscore() into a single call for convenience.

    Args:
        bar_buffer: Module-level bar buffer from ingest.py.

    Returns:
        Dict mapping ticker to z-score, or None if snapshot is too sparse
        or std is near-zero.
    """
    snapshot = get_cross_sectional_snapshot(bar_buffer)
    if snapshot is None:
        return None

    return cross_sectional_zscore(snapshot)