# Loust

Intraday mean-reversion trading system using Lévy-driven Ornstein-Uhlenbeck processes with optimal entry/exit bands derived from transaction-cost-adjusted stopping theory.

More projects and write-ups: [carlemerson.com](https://carlemerson.com)

## Overview

Loust models each instrument's residual return, after stripping common latent factors via matrix factorization, as a Lévy-driven OU process. Parameters are estimated in real time with a Kalman filter, and entry/exit thresholds are derived analytically via optimal stopping theory given those parameters and known transaction costs. Position sizing uses a Student-t distributional assumption with dynamic volatility targeting. A gradient boosting regime detector outputs a continuous probability that scales position size rather than a binary on/off gate.
