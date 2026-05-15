# CLAUDE.md — Loust

## Project Overview

Loust is an intraday mean-reversion trading system built around Lévy-driven
Ornstein-Uhlenbeck (OU) processes. The core idea is that short-term price
deviations from equilibrium are predictable and tradeable, and that standard
Gaussian noise assumptions are inadequate at intraday frequency where jumps
are empirically present. The system models each instrument's residual return
(after stripping common latent factors via matrix factorization) as a
Lévy-driven OU process, estimates the parameters of that process in real time
via a Kalman filter, derives optimal entry and exit thresholds analytically
from those parameters and known transaction costs using optimal stopping
theory, and sizes positions under a Student-t distributional assumption with
dynamic volatility targeting. A gradient boosting regime detector outputs a
continuous probability that gates and scales position sizes, replacing the
binary on/off switch used in prior work. The system ingests second/minute
bars from the Massive (Polygon) WebSocket API, executes trades via the Alpaca
Markets API on paper first, and writes backtest and diagnostic outputs to CSV
for visualization and MCMC-based parameter estimation in R/Stan. Hot path
estimation routines are implemented in C++ and exposed to Python via
pybind11.

## Architecture Summary

Data flows strictly top to bottom through these layers:

1. data/ — ingest from Massive WebSocket, clean, normalize cross-sectionally
2. features/ — matrix factorization to extract latent factors, compute residuals, estimate covariance
3. model/ — Lévy-OU parameter estimation (Python wrapper over C++ core), Kalman filter online updates, regime detector
4. signal/ — derive optimal bands from OU parameters and transaction costs, size positions under T-distribution, apply EWMA vol target
5. execution/ — rebalance threshold gating, order construction, pre-trade risk checks, Alpaca broker interface
6. backtest/ — event-driven backtesting engine, metrics, walk-forward validation, permutation testing
7. analysis/ — statistical validation, CSV exports to data/outputs/ for R
8. R/ — visualization, backtest plots, Bayesian parameter estimation via Stan

Nothing imports from notebooks/. notebooks/ is dead-end exploration only.
analysis/exports.py is the sole writer to data/outputs/. R reads only from
data/outputs/. This handoff is the only interface between Python and R.

## Repository Structure

loust/
├── CLAUDE.md
├── PROMPT.md
├── README.md
├── requirements.txt
├── CMakeLists.txt
├── .gitignore
├── data/
│   ├── ingest.py
│   ├── clean.py
│   ├── normalize.py
│   ├── universe.py
│   └── outputs/
├── features/
│   ├── matrix_factor.py
│   └── covariance.py
├── model/
│   ├── levy_ou.py
│   ├── kalman.py
│   ├── regime.py
│   ├── stopping.py
│   └── cpp/
│       ├── CMakeLists.txt
│       ├── levy_ou_core.h
│       ├── levy_ou_core.cpp
│       ├── kalman_core.cpp
│       └── bindings.cpp
├── signal/
│   ├── bands.py
│   ├── sizing.py
│   └── vol_target.py
├── execution/
│   ├── rebalance.py
│   ├── orders.py
│   ├── risk.py
│   └── broker.py
├── backtest/
│   ├── engine.py
│   ├── metrics.py
│   ├── walk_forward.py
│   └── permutation.py
├── analysis/
│   ├── validation.py
│   └── exports.py
├── R/
│   ├── loust.Rproj
│   ├── viz.R
│   ├── backtest_plots.R
│   ├── mcmc_levy.R
│   └── stan/
│       ├── levy_ou.stan
│       └── ou_gaussian.stan
├── config/
│   ├── .env
│   ├── settings.py
│   └── logging.py
├── tests/
│   ├── test_levy_ou.py
│   ├── test_bands.py
│   ├── test_kalman.py
│   └── test_execution.py
└── notebooks/

## Language and Runtime

- Python 3.11+
- C++ 17 (model/cpp/ hot paths only)
- R 4.x with rstan, ggplot2, tidyverse (R/ directory)
- pybind11 bridges C++ and Python

## Building C++ Extensions

```bash
mkdir build && cd build
cmake .. -DPYTHON_EXECUTABLE=$(which python)
make -j4
```

The compiled extension is imported in model/levy_ou.py and model/kalman.py.
Always rebuild after editing any file in model/cpp/.

## Data Sources and Execution

- **Market data**: Massive (Polygon) WebSocket API — second and minute bars
- **Execution**: Alpaca Markets API — paper trading first, always
- **API keys**: stored in config/.env, loaded via python-dotenv, never hardcoded
- **Bar frequency**: 10-second rebalance target
- **Universe**: large US equities universe, defined in data/universe.py

## Key Conventions

- Prefer targeted edits over full file rewrites
- Every model file has a __main__ sanity test block
- No em-dashes in any generated text or docstrings
- data/outputs/ is the only directory R reads from
- analysis/exports.py is the only file that writes to data/outputs/
- config/.env is gitignored and never committed under any circumstances
- notebooks/ is never imported by any module
- Return on deployed capital is tracked separately from total portfolio return
- Block bootstrap (not IID) for all permutation tests — block size shorter than signal lookback
- Regime detector outputs a float probability, never a hard binary classification

## Current Status

System is in early development. Pipeline not yet implemented. No live or
paper trading active. See PROMPT.md for current task focus.