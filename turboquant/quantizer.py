"""
Core TurboQuant quantizers.

Algorithm 1: TurboQuantMSE — MSE-optimal via random rotation + scalar quantization
Algorithm 2: TurboQuantIP  — Inner-product optimal via MSE + 1-bit QJL correction
"""

import torch
import torch.nn as nn
from turboquant.codebook import build_codebook, quantize_scalar


class TurboQuantMSE(nn.Module):
    """MSE-optimal TurboQuant (Algorithm 1 from the paper).

    1. Generate random rotation matrix via QR decomposition
    2. Rotate input vectors
    3. Quantize each coordinate with precomputed codebook
    4. Dequantize by inverse rotation
    """

    def __init__(self, dim: int, bits: int = 3, seed: int = 42):
        super().__init__()
        self.dim = dim
        self.bits = bits

        # Random rotation via QR decomposition of Gaussian matrix
        gen = torch.Generator().manual_seed(seed)
        gaussian = torch.randn(dim, dim, generator=gen)
        Q, R = torch.linalg.qr(gaussian)
        # Ensure proper rotation (det = +1)
        Q = Q * torch.sign(torch.diag(R)).unsqueeze(0)
        self.register_buffer("rotation", Q)  # (d, d)

        # Build codebook
        boundaries, centroids = build_codebook(bits, dim)
        self.register_buffer("boundaries", boundaries)
        self.register_buffer("centroids", centroids)

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize vectors.

        Args:
            x: (..., d) input vectors

        Returns:
            (indices, norms) — indices are (..., d) integer codes,
            norms are (...,) original vector norms for rescaling
        """
        x = x.float()
        norms = x.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        x_normalized = x / norms

        # Rotate
        y = x_normalized @ self.rotation.T  # (..., d)

        # Scalar quantize each coordinate
        indices, _ = quantize_scalar(y, self.boundaries, self.centroids)

        return indices, norms.squeeze(-1)

    def dequantize(self, indices: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
        """Dequantize from indices back to vectors.

        Args:
            indices: (..., d) integer codes
            norms: (...,) original vector norms

        Returns:
            (..., d) reconstructed vectors
        """
        y_hat = self.centroids[indices]  # (..., d)

        # Inverse rotation
        x_hat = y_hat @ self.rotation  # (..., d)

        # Rescale
        x_hat = x_hat * norms.unsqueeze(-1)
        return x_hat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize and immediately dequantize (for testing distortion)."""
        indices, norms = self.quantize(x)
        return self.dequantize(indices, norms)


class TurboQuantIP(nn.Module):
    """Inner-product optimal TurboQuant (Algorithm 2 from the paper).

    Two-stage approach:
    1. MSE quantization at (bits-1) bits
    2. 1-bit QJL (Quantized Johnson-Lindenstrauss) on the residual
    """

    def __init__(self, dim: int, bits: int = 4, seed: int = 42):
        super().__init__()
        self.dim = dim
        self.bits = bits
        assert bits >= 2, "IP quantizer needs at least 2 bits (1 for MSE + 1 for QJL)"

        # Stage 1: MSE quantizer at (bits-1)
        self.mse_quant = TurboQuantMSE(dim, bits=bits - 1, seed=seed)

        # Stage 2: QJL random projection matrix
        gen = torch.Generator().manual_seed(seed + 1)
        # S is (dim, dim) with i.i.d. N(0, 1) entries
        S = torch.randn(dim, dim, generator=gen)
        self.register_buffer("S", S)

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize vectors with inner-product preservation.

        Returns:
            (mse_indices, norms, qjl_signs, residual_norms)
        """
        # Stage 1: MSE quantize (cast to float for numerical stability)
        x = x.float()
        mse_indices, norms = self.mse_quant.quantize(x)
        x_mse = self.mse_quant.dequantize(mse_indices, norms)

        # Residual
        residual = x - x_mse
        residual_norms = residual.norm(dim=-1)  # (...,)

        # Stage 2: QJL — sign(S @ r)
        # r is (..., d), S is (d, d)
        projected = residual @ self.S.T  # (..., d)
        qjl_signs = torch.sign(projected)  # (..., d) in {-1, 0, +1}
        qjl_signs[qjl_signs == 0] = 1.0  # break ties

        return mse_indices, norms, qjl_signs, residual_norms

    def dequantize(
        self,
        mse_indices: torch.Tensor,
        norms: torch.Tensor,
        qjl_signs: torch.Tensor,
        residual_norms: torch.Tensor,
    ) -> torch.Tensor:
        """Dequantize with inner-product correction.

        Returns:
            (..., d) reconstructed vectors
        """
        # Stage 1 reconstruction
        x_mse = self.mse_quant.dequantize(mse_indices, norms)

        # Stage 2 correction: x_qjl = sqrt(pi/2) / d * ||r|| * S^T @ signs
        d = self.dim
        scale = (torch.pi / 2) ** 0.5 / d
        correction = scale * residual_norms.unsqueeze(-1) * (qjl_signs @ self.S)  # (..., d)

        return x_mse + correction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize and immediately dequantize (for testing)."""
        mse_indices, norms, qjl_signs, residual_norms = self.quantize(x)
        return self.dequantize(mse_indices, norms, qjl_signs, residual_norms)
