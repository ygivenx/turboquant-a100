"""
Codebook generation for TurboQuant.

After random rotation, each coordinate follows a Beta distribution:
  f(x) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - x^2)^((d-3)/2)

For high d, this converges to N(0, 1/d). We solve the continuous 1D k-means
(Lloyd-Max quantizer) on this distribution to get optimal centroids and boundaries.
"""

import torch
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from functools import lru_cache


def _gaussian_lloyd_max(n_levels: int, sigma: float, max_iter: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Solve Lloyd-Max quantizer for N(0, sigma^2).

    Returns (boundaries, centroids) where:
      - boundaries has n_levels+1 entries: [-inf, b1, ..., b_{n-1}, inf]
      - centroids has n_levels entries
    """
    # Initialize with uniform quantile spacing
    quantiles = np.linspace(0, 1, n_levels + 1)
    quantiles[0] = 1e-6
    quantiles[-1] = 1 - 1e-6
    boundaries = norm.ppf(quantiles, scale=sigma)
    boundaries[0] = -np.inf
    boundaries[-1] = np.inf

    centroids = np.zeros(n_levels)

    for _ in range(max_iter):
        # Update centroids: E[X | b_i <= X < b_{i+1}]
        for i in range(n_levels):
            lo, hi = boundaries[i], boundaries[i + 1]
            # Conditional expectation of truncated normal
            alpha = lo / sigma if np.isfinite(lo) else -30.0
            beta = hi / sigma if np.isfinite(hi) else 30.0
            phi_a = norm.pdf(alpha)
            phi_b = norm.pdf(beta)
            Phi_a = norm.cdf(alpha)
            Phi_b = norm.cdf(beta)
            denom = Phi_b - Phi_a
            if denom < 1e-12:
                centroids[i] = (lo + hi) / 2 if np.isfinite(lo) and np.isfinite(hi) else 0.0
            else:
                centroids[i] = sigma * (phi_a - phi_b) / denom

        # Update boundaries: midpoints of adjacent centroids
        for i in range(1, n_levels):
            boundaries[i] = (centroids[i - 1] + centroids[i]) / 2.0

    return boundaries, centroids


@lru_cache(maxsize=32)
def build_codebook(bits: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build quantization codebook for given bit-width and dimension.

    Args:
        bits: Number of bits per coordinate (1, 2, 3, 4, ...)
        dim: Vector dimension (used to compute sigma = 1/sqrt(d))

    Returns:
        (boundaries, centroids) as float32 tensors
    """
    n_levels = 1 << bits
    sigma = 1.0 / np.sqrt(dim)
    boundaries, centroids = _gaussian_lloyd_max(n_levels, sigma)
    return (
        torch.tensor(boundaries, dtype=torch.float32),
        torch.tensor(centroids, dtype=torch.float32),
    )


def quantize_scalar(x: torch.Tensor, boundaries: torch.Tensor, centroids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Coordinate-wise scalar quantization.

    Args:
        x: (..., d) tensor of rotated coordinates
        boundaries: (n_levels+1,) boundary values
        centroids: (n_levels,) centroid values

    Returns:
        (indices, reconstructed) where indices are integer codes and
        reconstructed are the dequantized values
    """
    # bucketize: find which bin each value falls into
    # boundaries[1:-1] are the finite interior boundaries
    interior = boundaries[1:-1]
    indices = torch.bucketize(x, interior)  # values in [0, n_levels-1]
    reconstructed = centroids[indices]
    return indices, reconstructed
