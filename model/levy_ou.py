"""
model/levy_ou.py

Implements parameter estimation for the Lévy-driven Ornstein-Uhlenbeck process,
the core statistical model underlying the loust trading signal.

--- Why Lévy-OU over standard OU ---

The standard OU process assumes Gaussian noise, which works well at daily
frequency but breaks down at second resolution. Intraday price series exhibit
jump behavior — sudden discontinuous moves caused by large order flow, news
prints, liquidity gaps, or market microstructure effects. Modeling these as
Gaussian tails severely underestimates their frequency and magnitude, leading
to mispriced entry/exit bands and incorrect position sizes.

The Lévy-driven OU process adds a compound Poisson jump component to the
standard Gaussian diffusion. Each second, a jump arrives with probability
lambda * dt. When a jump occurs, its size is drawn from a zero-mean Gaussian
with standard deviation sigma_J. This mixture — continuous diffusion plus
discrete jumps — fits intraday residual series substantially better than
pure Gaussian OU and produces more conservative, realistic band estimates.

--- The model ---

In continuous time:
    dX_t = theta * (mu - X_t) * dt + sigma * dW_t + dJ_t

Where:
    W_t  = standard Brownian motion (continuous diffusion)
    J_t  = compound Poisson process with arrival rate lambda and
           Gaussian jump sizes N(0, sigma_J^2)

In discrete time at interval Delta_t = 1 second:
    X_{t+1} = alpha + beta * X_t + epsilon_t + xi_t

Where:
    beta    = exp(-theta * Delta_t)     mean reversion factor
    alpha   = mu * (1 - beta)           intercept
    epsilon = N(0, sigma^2)             Gaussian diffusion noise
    xi      = 0 with prob (1 - lambda * Delta_t)
              N(0, sigma_J^2) with prob lambda * Delta_t

--- Parameters and their trading interpretation ---

theta   : Mean reversion speed. Higher = faster reversion to mu. Directly
          determines expected holding period: approximately 1/theta seconds.
          Typical intraday values: 0.01 to 0.5 per second.

mu      : Long-run equilibrium level of the residual series. Should be near
          zero for well-constructed idiosyncratic residuals. Persistent
          non-zero mu may indicate a factor model misspecification.

sigma   : Diffusion volatility. Controls the width of the Gaussian noise
          component and therefore the baseline uncertainty in each step.
          Used directly in optimal band computation.

lambda  : Jump arrival rate in jumps per second. lambda = 0.01 means roughly
          one jump every 100 seconds (about 1-2 per minute). Higher lambda
          widens the optimal entry/exit bands to compensate for jump risk.

sigma_J : Jump size volatility. Controls how large jumps are when they occur.
          Together with lambda, determines the total jump variance contribution:
          lambda * sigma_J^2 per unit time.

--- Estimation approach ---

Parameters are estimated via the Expectation-Maximization (EM) algorithm,
which handles the unobserved jump indicators as latent variables. EM is chosen
over MCMC for two reasons: (1) it converges in seconds rather than minutes,
making online re-estimation feasible; (2) it produces point estimates directly
usable by the optimal stopping solver in model/stopping.py. For Bayesian
posterior distributions over parameters (useful for uncertainty-aware band
estimation), see the Stan models in R/stan/levy_ou.stan.

Online updates use the previous parameter estimate as a warm start for EM,
reducing the number of iterations needed and keeping update latency low.
"""

import logging
import numpy as np
from dataclasses import dataclass
from typing import Optional

from config.settings import (
    LEVY_OU_MAX_ITER,
    LEVY_OU_TOL,
    LEVY_OU_MIN_THETA,
    LEVY_OU_MAX_THETA,
    LEVY_OU_LAMBDA_PRIOR,
    LEVY_OU_MIN_OBS,
)

logger = logging.getLogger(__name__)