"""
features/covariance.py

Estimates the covariance matrix of idiosyncratic residuals using a factor
covariance model derived directly from the IPCA decomposition in
features/matrix_factor.py. The full N x N covariance matrix is never
explicitly formed — instead the structure Sigma = B F Bᵀ + D is maintained
in factored form, enabling O(k²N) matrix-vector products via the Woodbury
identity rather than O(N²) dense operations. At k=5 and N=1800 this reduces
covariance operations from 2600ms to sub-millisecond.
"""

import logging
import numpy as np
from typing import Optional
from dataclasses import dataclass

from config.settings import (
    N_FACTORS,
    MIN_TICKERS_FOR_FACTORIZATION,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Factor covariance structure
# ---------------------------------------------------------------------------

@dataclass
class FactorCovariance:
    """Structured representation of the factor covariance model Sigma = B F Bᵀ + D.

    Never stores the full N x N matrix. Instead stores the components needed
    to compute matrix-vector products and the Woodbury inverse efficiently.

    Attributes:
        B:       Factor loading matrix of shape (N_tickers, k). Each row is
                 one ticker's exposure to the k latent factors.
        F:       Factor covariance matrix of shape (k, k). Estimated from
                 factor scores across the observation window.
        d:       Per-ticker idiosyncratic variance vector of shape (N_tickers,).
                 Diagonal of the idiosyncratic covariance matrix D.
        tickers: Ordered list of ticker symbols — one per row of B and d.
        alpha:   Shrinkage intensity applied to F. Small since k << N.
    """
    B:       np.ndarray
    F:       np.ndarray
    d:       np.ndarray
    tickers: list[str]
    alpha:   float


# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

# Most recent factor covariance estimate.
_last_factor_cov: Optional[FactorCovariance] = None


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

def estimate_covariance(
    E: np.ndarray,
    tickers: list[str],
    ipca_components: np.ndarray,
) -> Optional[FactorCovariance]:
    """Estimate the factor covariance model from residuals and IPCA components.

    Constructs Sigma = B F Bᵀ + D where:
        B = ipca_components.T  (N x k factor loadings)
        F = empirical covariance of factor scores (k x k)
        D = diagonal matrix of per-ticker residual variances

    F is estimated from the factor scores S = E.T @ B (shape T x k), which
    are the projections of each bar's cross-sectional returns onto the factor
    space. The empirical covariance of S gives F directly.

    Ledoit-Wolf shrinkage is applied to F rather than the full N x N matrix.
    Since F is only k x k (5 x 5), shrinkage is essentially free and always
    well-conditioned regardless of T vs N relationship.

    Args:
        E:               Residual matrix of shape (N_tickers, T_bars) from
                         features/matrix_factor.compute_residuals().
        tickers:         Ordered ticker list — one per row of E.
        ipca_components: IPCA component matrix of shape (k, N_tickers) from
                         _ipca.components_ in features/matrix_factor.py.

    Returns:
        FactorCovariance dataclass or None if inputs are invalid.
    """
    global _last_factor_cov

    N, T = E.shape
    k    = ipca_components.shape[0]

    if N < MIN_TICKERS_FOR_FACTORIZATION:
        logger.warning(f"Too few tickers: {N} — skipping covariance estimation")
        return None

    if T < k + 1:
        logger.warning(f"Too few bars: {T} — need at least {k+1}")
        return None

    # B: factor loading matrix (N x k)
    # ipca_components shape: (k, N) so transpose gives (N, k)
    B = ipca_components.T

    # Factor scores: project each bar's returns onto factor space
    # E.T shape: (T, N), B shape: (N, k) -> S shape: (T, k)
    S = E.T @ B

    # Empirical factor covariance (k x k) — well-conditioned since k=5
    # Apply Ledoit-Wolf shrinkage to F even though it's tiny — good practice
    F_sample = np.cov(S.T)                          # (k, k)
    mu        = np.trace(F_sample) / k
    alpha     = 0.1                                  # light shrinkage on k x k
    F         = (1 - alpha) * F_sample + alpha * mu * np.eye(k)

    # Per-ticker idiosyncratic variance — diagonal of D
    # Variance of each ticker's residual series across time
    d = E.var(axis=1)                               # (N,)

    # Guard against zero variance tickers — replace with small floor
    # to avoid division by zero in Woodbury inverse
    d = np.maximum(d, 1e-10)

    _last_factor_cov = FactorCovariance(
        B=B, F=F, d=d, tickers=tickers, alpha=alpha
    )

    logger.debug(
        f"Factor covariance estimated | B: {B.shape} | "
        f"F: {F.shape} | d mean: {d.mean():.6f} | "
        f"F condition: {np.linalg.cond(F):.2f}"
    )

    return _last_factor_cov


# ---------------------------------------------------------------------------
# Woodbury matrix-vector product
# ---------------------------------------------------------------------------

def woodbury_solve(fc: FactorCovariance, v: np.ndarray) -> np.ndarray:
    """Compute Sigma⁻¹ v using the Woodbury matrix identity.

    Avoids forming the full N x N matrix. Instead uses:

        Sigma⁻¹ = D⁻¹ - D⁻¹ B (F⁻¹ + Bᵀ D⁻¹ B)⁻¹ Bᵀ D⁻¹

    All inversions are either diagonal (O(N)) or k x k (O(k³) = O(125)).
    Total complexity is O(k²N) rather than O(N²) for dense inversion.

    Args:
        fc: FactorCovariance instance from estimate_covariance().
        v:  Vector of shape (N_tickers,) to multiply Sigma⁻¹ into.

    Returns:
        Vector of shape (N_tickers,) = Sigma⁻¹ v.
    """
    B, F, d = fc.B, fc.F, fc.d

    # D⁻¹ is trivial — just reciprocal of diagonal
    D_inv_v  = v / d                                # (N,)
    D_inv_B  = B / d[:, None]                       # (N, k)

    # Inner k x k system: (F⁻¹ + Bᵀ D⁻¹ B)
    inner    = np.linalg.inv(F) + B.T @ D_inv_B     # (k, k)
    inner_inv = np.linalg.inv(inner)                # (k, k)

    # Woodbury correction term
    correction = D_inv_B @ inner_inv @ (D_inv_B.T @ v)  # (N,)

    return D_inv_v - correction                     # (N,)


def mahal_distance(fc: FactorCovariance, x: np.ndarray) -> float:
    """Compute the Mahalanobis distance xᵀ Sigma⁻¹ x efficiently.

    Used in position sizing to scale positions by portfolio risk.

    Args:
        fc: FactorCovariance instance.
        x:  Signal vector of shape (N_tickers,).

    Returns:
        Scalar Mahalanobis distance.
    """
    return float(x @ woodbury_solve(fc, x))


# ---------------------------------------------------------------------------
# Accessor for downstream modules
# ---------------------------------------------------------------------------

def get_last_covariance() -> Optional[FactorCovariance]:
    """Return the most recently estimated FactorCovariance without recomputing.

    Used by signal/sizing.py on the fast loop to access the covariance
    structure computed on the previous bar.

    Returns:
        FactorCovariance instance or None if no estimate has been made yet.
    """
    return _last_factor_cov


# ---------------------------------------------------------------------------
# __main__ — benchmark and correctness tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time
    from sklearn.decomposition import IncrementalPCA

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    N, T, k = 1800, 127, N_FACTORS

    # Simulate IPCA components and residuals
    ipca = IncrementalPCA(n_components=k)
    R    = np.random.randn(N, T)
    ipca.partial_fit(R.T)

    factor_scores = R.T @ ipca.components_.T
    R_hat         = (factor_scores @ ipca.components_).T
    E             = R - R_hat

    tickers = [f"T{i:04d}" for i in range(N)]

    # --- Correctness test ---
    logger.info("--- Correctness test ---")

    fc = estimate_covariance(E, tickers, ipca.components_)
    assert fc is not None, "Should return FactorCovariance"
    assert fc.B.shape == (N, k),  f"B shape wrong: {fc.B.shape}"
    assert fc.F.shape == (k, k),  f"F shape wrong: {fc.F.shape}"
    assert fc.d.shape == (N,),    f"d shape wrong: {fc.d.shape}"
    assert np.all(fc.d > 0),      "Idiosyncratic variances must be positive"
    assert np.all(np.linalg.eigvalsh(fc.F) > 0), "F must be positive definite"

    logger.info(f"B: {fc.B.shape} | F: {fc.F.shape} | d mean: {fc.d.mean():.6f}")
    logger.info("--- Correctness test passed ---")

    # --- Woodbury correctness test ---
    logger.info("--- Woodbury correctness test ---")

    # Reconstruct full Sigma explicitly for small N to verify Woodbury
    N_small = 50
    fc_small = estimate_covariance(E[:N_small], tickers[:N_small], ipca.components_[:, :N_small])
    v = np.random.randn(N_small)

    # Full explicit Sigma
    Sigma_full = fc_small.B @ fc_small.F @ fc_small.B.T + np.diag(fc_small.d)
    woodbury_result = woodbury_solve(fc_small, v)
    direct_result   = np.linalg.solve(Sigma_full, v)

    assert np.allclose(woodbury_result, direct_result, atol=1e-6), \
        f"Woodbury result differs from direct solve: max diff {np.abs(woodbury_result - direct_result).max():.2e}"

    logger.info("Woodbury matches direct solve")
    logger.info("--- Woodbury correctness test passed ---")

    # --- Benchmark ---
    logger.info("--- Benchmark ---")

    # Suppress debug logs during benchmark iterations
    logging.getLogger().setLevel(logging.WARNING)
    
    start = time.perf_counter()
    for _ in range(1000):
        estimate_covariance(E, tickers, ipca.components_)
    elapsed = time.perf_counter() - start
    print(f"Factor covariance estimation (N={N}, T={T}, k={k}): {elapsed/1000*1000:.3f}ms per run")

    # restore
    logging.getLogger().setLevel(logging.INFO)

    start = time.perf_counter()
    for _ in range(1000):
        estimate_covariance(E, tickers, ipca.components_)
    elapsed = time.perf_counter() - start
    print(f"Factor covariance estimation (N={N}, T={T}, k={k}): {elapsed/1000*1000:.3f}ms per run")

    v_bench = np.random.randn(N)
    start = time.perf_counter()
    for _ in range(1000):
        woodbury_solve(fc, v_bench)
    elapsed = time.perf_counter() - start
    print(f"Woodbury solve (N={N}, k={k}): {elapsed/1000*1000:.3f}ms per solve")

    logger.info("--- Benchmark complete ---")