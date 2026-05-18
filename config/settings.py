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

# Minimum average daily volume for a ticker to be included in the universe.
# Filters out illiquid names where signal is noise-dominated and spreads wide.
MIN_AVG_DAILY_VOLUME = 1_000_000

# Minimum and maximum price filters. Eliminates penny stocks and instruments
# like BRK.A where single-share price movements dominate.
MIN_PRICE = 2.00
MAX_PRICE = 10_000.00

# Exclude OTC-traded securities — unreliable data and poor execution quality.
EXCLUDE_OTC = True

# Exclude ETFs — their basket structure produces different intraday
# mean-reversion dynamics from single equities. Revisit later.
EXCLUDE_ETFS = True

# Sectors to include in the universe. All GICS sectors included by default.
# Remove sectors here to exclude them without changing universe.py logic.
INCLUDED_SECTORS = [
    "Technology",
    "Healthcare",
    "Financials",
    "Consumer Discretionary",
    "Consumer Staples",
    "Industrials",
    "Energy",
    "Materials",
    "Real Estate",
    "Utilities",
    "Communication Services",
]

# ---------------------------------------------------------------------------
# SIC code to GICS sector mapping — data/universe.py
# ---------------------------------------------------------------------------

# SIC code ranges map to GICS sectors. Ranges are inclusive on both ends.
# Source: SEC SIC code list mapped to GICS classifications.
# These are permanent classifications — no refresh needed.
SIC_SECTOR_MAP = [
    ((100,   999),  "Materials"),           # Mining, oil/gas extraction
    ((1000,  1499), "Materials"),           # Metal mining, coal
    ((1500,  1799), "Industrials"),         # Construction
    ((2000,  2199), "Consumer Staples"),    # Food and kindred products
    ((2200,  2399), "Consumer Discretionary"), # Textile, apparel
    ((2400,  2799), "Materials"),           # Lumber, paper, chemicals
    ((2800,  2899), "Materials"),           # Chemicals
    ((2900,  2999), "Energy"),              # Petroleum refining
    ((3000,  3299), "Materials"),           # Rubber, stone, glass
    ((3300,  3499), "Materials"),           # Primary metals
    ((3500,  3599), "Industrials"),         # Industrial machinery
    ((3600,  3699), "Technology"),          # Electronic equipment
    ((3700,  3799), "Consumer Discretionary"), # Transportation equipment
    ((3800,  3899), "Technology"),          # Instruments
    ((3900,  3999), "Consumer Discretionary"), # Miscellaneous manufacturing
    ((4000,  4499), "Industrials"),         # Transportation
    ((4500,  4599), "Industrials"),         # Air transportation
    ((4600,  4799), "Energy"),              # Pipelines, communications
    ((4800,  4899), "Communication Services"), # Telephone, broadcasting
    ((4900,  4999), "Utilities"),           # Electric, gas, sanitary
    ((5000,  5199), "Industrials"),         # Wholesale durable goods
    ((5200,  5999), "Consumer Discretionary"), # Retail
    ((6000,  6099), "Financials"),          # Banks
    ((6100,  6199), "Financials"),          # Credit institutions
    ((6200,  6299), "Financials"),          # Security brokers
    ((6300,  6399), "Financials"),          # Insurance
    ((6400,  6499), "Financials"),          # Insurance agents
    ((6500,  6599), "Real Estate"),         # Real estate
    ((6600,  6799), "Financials"),          # Holding companies
    ((7000,  7299), "Consumer Discretionary"), # Hotels, personal services
    ((7300,  7399), "Industrials"),         # Business services
    ((7400,  7499), "Industrials"),         # Computer programming
    ((7500,  7599), "Consumer Discretionary"), # Auto repair, services
    ((7600,  7699), "Consumer Discretionary"), # Miscellaneous repair
    ((7800,  7999), "Consumer Discretionary"), # Amusement, recreation
    ((8000,  8099), "Healthcare"),          # Health services
    ((8100,  8299), "Consumer Discretionary"), # Legal, education
    ((8300,  8399), "Consumer Discretionary"), # Social services
    ((8400,  8499), "Consumer Discretionary"), # Museums, botanical
    ((8600,  8699), "Industrials"),         # Membership organizations
    ((8700,  8799), "Industrials"),         # Engineering, management
    ((8900,  8999), "Industrials"),         # Miscellaneous services
    ((7372,  7372), "Technology"),          # Prepackaged software (override)
    ((7371,  7371), "Technology"),          # Computer programming (override)
    ((7374,  7374), "Technology"),          # Computer processing (override)
    ((2830,  2836), "Healthcare"),      # Pharmaceutical manufacturing
    ((3841,  3845), "Healthcare"),      # Medical instruments and devices
    ((8000,  8099), "Healthcare"),      # Health services
    ((8090,  8099), "Healthcare"),      # Health services misc
]

# Environment variable name for the Massive API key
API_KEY_ENV_VAR = "MASSIVE_API_KEY"

# Optional cap on universe size — set to None for full universe.
# Use a small number during development to limit compute load.
MAX_UNIVERSE_SIZE = 50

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