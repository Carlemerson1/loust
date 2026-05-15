"""
config/settings.py

Central configuration for all system parameters. Organized by pipeline layer
so it is clear which module each parameter belongs to. All tunable values
live here — no magic numbers anywhere else in the codebase.
"""

# ---------------------------------------------------------------------------
# data/ingest.py
# ---------------------------------------------------------------------------

# Massive WebSocket feed endpoint. Switch to "socket.massive.com" for
# real-time data on the Advanced tier.
FEED = "delayed.massive.com"

# Number of bars to retain per ticker in the rolling buffer.
# Downstream model code reads from this buffer — size should be at least
# as large as the longest lookback window used in feature engineering.
BUFFER_SIZE = 512

# Event type identifiers as defined by the Massive WebSocket API.
# "A" = aggregate per second, "AM" = aggregate per minute.
# These are used in the message handler to filter out irrelevant event types
# (e.g. status messages the server sends on connect/auth).
EV_SECOND = "A"
EV_MINUTE = "AM"

# ---------------------------------------------------------------------------
# data/clean.py
# ---------------------------------------------------------------------------

# Maximum allowable deviation from VWAP before a bar is flagged as a
# bad tick. VWAP is a volume-weighted average across all trades in the
# bar — a close price far outside this range suggests an erroneous print.
MAX_PRICE_DEVIATION = 0.05

# Minimum volume for a bar to be considered valid. Zero-volume bars
# occasionally appear near open/close and carry no real price information.
MIN_VOLUME = 1

# Maximum age of a bar relative to current time before it is considered
# stale. At second frequency, a bar more than 30 seconds old on arrival
# is likely out of order or severely delayed.
MAX_BAR_AGE_SECONDS = 30

# Number of consecutive missing seconds before a ticker is flagged
# as potentially halted. A normal illiquid gap is 1-3 seconds.
# Beyond this threshold something unusual is likely happening.
HALT_GAP_THRESHOLD_SECONDS = 60

# ---------------------------------------------------------------------------
# data/normalize.py
# ---------------------------------------------------------------------------

# Minimum number of tickers with valid close prices required to compute
# a meaningful cross-sectional z-score. Below this the snapshot is skipped.
MIN_UNIVERSE_FOR_NORM = 5

# ---------------------------------------------------------------------------
# data/universe.py
# ---------------------------------------------------------------------------

# Placeholder — universe parameters defined here when universe.py is written.

# ---------------------------------------------------------------------------
# features/matrix_factor.py
# ---------------------------------------------------------------------------

# Number of latent factors to extract from the return matrix.
# Higher = more granular factor structure, more compute, more overfit risk.
N_FACTORS = 5

# ---------------------------------------------------------------------------
# features/covariance.py
# ---------------------------------------------------------------------------

# Ledoit-Wolf shrinkage is computed automatically — no manual parameter.

# ---------------------------------------------------------------------------
# model/levy_ou.py
# ---------------------------------------------------------------------------

# Placeholder — OU and Levy parameters defined here when model is written.

# ---------------------------------------------------------------------------
# model/regime.py
# ---------------------------------------------------------------------------

# Placeholder — regime detector parameters defined here when model is written.

# ---------------------------------------------------------------------------
# signal/vol_target.py
# ---------------------------------------------------------------------------

# Annualized volatility target for position sizing.
VOL_TARGET = 0.15

# EWMA decay factor for realized volatility estimation.
# Higher = slower decay, more weight on older observations.
EWMA_LAMBDA = 0.94

# ---------------------------------------------------------------------------
# signal/sizing.py
# ---------------------------------------------------------------------------

# Degrees of freedom for Student-t position sizing distribution.
# Lower = fatter tails, more conservative sizing. Fixed at 5 for now;
# can be estimated via MLE later.
T_DOF = 5

# ---------------------------------------------------------------------------
# execution/risk.py
# ---------------------------------------------------------------------------

# Maximum portfolio drawdown before all positions are closed.
MAX_DRAWDOWN = 0.10

# Maximum gross exposure as a fraction of portfolio value.
MAX_GROSS_EXPOSURE = 1.5

# ---------------------------------------------------------------------------
# backtest/engine.py
# ---------------------------------------------------------------------------

# Round-trip transaction cost as a fraction of trade value.
# Covers spread, slippage, and commission. Conservative estimate for
# liquid equities at second frequency.
TRANSACTION_COST = 0.001