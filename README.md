# Loust

Intraday mean-reversion trading system using Lévy-driven Ornstein-Uhlenbeck
processes with optimal entry and exit bands derived from transaction-cost-adjusted
stopping theory.

## Overview

Loust models short-term price deviations from equilibrium as tradeable signals
at intraday frequency. The system strips common latent factors from a large
equity universe via matrix factorization, models each instrument's residual
return as a Lévy-driven OU process to account for intraday jumps, and derives
optimal entry and exit thresholds directly from the estimated process parameters
and known transaction costs. Position sizing operates under a Student-t
distributional assumption with dynamic volatility targeting. A gradient boosting
regime detector scales exposure continuously based on market conditions.

Market data is streamed via the Massive (Polygon) WebSocket API at second and
minute resolution. Trades are executed through the Alpaca Markets API.
Computationally intensive estimation routines are implemented in C++ and exposed
to Python via pybind11. Bayesian parameter estimation and visualization are
handled in R using Stan.

## Strategy

- **Signal**: cross-sectional mean reversion on OU residuals after factor extraction
- **Entry/exit**: analytically derived from OU parameters and transaction costs via optimal stopping theory
- **Noise model**: Lévy-driven OU to capture intraday jump structure
- **Position sizing**: Student-t likelihood with EWMA dynamic volatility targeting
- **Regime gating**: gradient boosting classifier outputting continuous probability

## Stack

| Layer | Technology |
|---|---|
| Market data | Massive (Polygon) WebSocket API |
| Execution | Alpaca Markets API |
| Core modeling | Python 3.11+, C++ 17 |
| Python/C++ bridge | pybind11 |
| Bayesian estimation | R, Stan |
| Visualization | R, ggplot2 |

## Repository Structure

loust/
├── data/          # Ingest, clean, normalize, universe
├── features/      # Matrix factorization, covariance estimation
├── model/         # Lévy-OU, Kalman filter, regime detector, optimal stopping
│   └── cpp/       # C++ hot paths, pybind11 bindings
├── signal/        # Entry/exit bands, position sizing, vol targeting
├── execution/     # Rebalance logic, order construction, risk checks, broker interface
├── backtest/      # Event-driven engine, metrics, walk-forward, permutation tests
├── analysis/      # Statistical validation, CSV exports
├── R/             # Visualization, backtest plots, Stan models
├── config/        # Settings, logging, API keys (gitignored)
├── tests/         # Unit tests
└── notebooks/     # Exploration only

## Building C++ Extensions

```bash
mkdir build && cd build
cmake .. -DPYTHON_EXECUTABLE=$(which python)
make -j4
```

## Status

In active development. Paper trading via Alpaca Markets. Not financial advice.