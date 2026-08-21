# Loust

Intraday mean-reversion trading system using Lévy-driven Ornstein-Uhlenbeck processes with optimal entry/exit bands derived from transaction-cost-adjusted stopping theory.

More projects and write-ups: [carlemerson.com](https://carlemerson.com)

## Overview

Loust models each instrument's residual return, after stripping common latent factors via matrix factorization, as a Lévy-driven OU process. Parameters are estimated in real time with a Kalman filter, and entry/exit thresholds are derived analytically via optimal stopping theory given those parameters and known transaction costs. Position sizing uses a Student-t distributional assumption with dynamic volatility targeting. A gradient boosting regime detector outputs a continuous probability that scales position size rather than a binary on/off gate.

Data comes from the Massive (Polygon) WebSocket API at second/minute bar frequency. Execution runs through the Alpaca Markets API, paper trading first. Hot-path estimation routines are written in C++ and exposed to Python via pybind11. R/Stan is used separately for MCMC parameter estimation and visualization, not for backtesting or live logic.

This is a completely separate system from EBayesTrader and shares no code with it.

## File Structure

```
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
│   ├── universe.py
│   ├── normalize.py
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
│   ├── .env             # gitignored, not committed
│   ├── settings.py
│   └── logging.py
├── tests/
│   ├── test_levy_ou.py
│   ├── test_bands.py
│   ├── test_kalman.py
│   └── test_execution.py
└── notebooks/
```

## Setup

```bash
git clone https://github.com/Carlemerson1/loust.git
cd loust
pip install -r requirements.txt
```

Build the C++ extensions:

```bash
mkdir build && cd build
cmake ..
make
```

R dependencies (from `R/`):

```r
install.packages(c("rstan", "ggplot2"))
```

You'll need Massive/Polygon and Alpaca API keys in `config/.env`.

## Running

```bash
python backtest/engine.py
python backtest/walk_forward.py
python backtest/permutation.py
```

## Status

Early stage — architecture and file structure are set, model and execution logic under active development.

## Links

- Project write-ups: [carlemerson.com](https://carlemerson.com)
