"""
TurboQuant KV cache integration for HuggingFace Transformers.

Hooks into the model's attention layers to compress keys and values
on-the-fly during generation.

Supports hybrid architectures (Qwen3.5) where only some layers have KV caches.
"""

import torch
import torch.nn as nn
from transformers import DynamicCache
from turboquant.quantizer import TurboQuantMSE, TurboQuantIP


class TurboQuantKVCache(DynamicCache):
    """Drop-in replacement for HuggingFace DynamicCache with TurboQuant compression.

    Supports:
    - Standard transformers (all layers have KV cache)
    - Hybrid architectures like Qwen3.5 (only attention layers have KV cache)

    Usage:
        cache = TurboQuantKVCache(bits=3, mode="mse")
        outputs = model.generate(..., past_key_values=cache)

        # For hybrid models, skip compression on DeltaNet layers:
        cache = TurboQuantKVCache(bits=3, skip_layers={0,1,2, 4,5,6, ...})
    """

    def __init__(
        self,
        bits: int = 3,
        mode: str = "mse",
        seed: int = 42,
        skip_layers: set[int] | None = None,
    ):
        super().__init__()
        self.bits = bits
        self.mode = mode
        self.seed = seed
        self.skip_layers = skip_layers or set()
        self._quantizers: dict[tuple[int, str], nn.Module] = {}
        self._compressed_keys: list[dict | None] = []
        self._compressed_values: list[dict | None] = []

    def _get_quantizer(self, dim: int, device: torch.device) -> nn.Module:
        key = (dim, str(device))
        if key not in self._quantizers:
            if self.mode == "ip":
                q = TurboQuantIP(dim, bits=self.bits, seed=self.seed)
            else:
                q = TurboQuantMSE(dim, bits=self.bits, seed=self.seed)
            q = q.to(device)
            self._quantizers[key] = q
        return self._quantizers[key]

    def _compress(self, tensor: torch.Tensor) -> dict:
        """Compress a key or value tensor: (batch, heads, seq_len, head_dim)."""
        batch, heads, seq_len, head_dim = tensor.shape
        quantizer = self._get_quantizer(head_dim, tensor.device)
        flat = tensor.reshape(-1, head_dim)

        if self.mode == "ip":
            mse_idx, norms, qjl_signs, res_norms = quantizer.quantize(flat)
            return {
                "shape": tensor.shape,
                "mse_indices": mse_idx.to(torch.uint8 if self.bits <= 8 else torch.int16),
                "norms": norms.to(torch.float16),
                "qjl_signs": qjl_signs.to(torch.int8),
                "residual_norms": res_norms.to(torch.float16),
                "mode": "ip",
            }
        else:
            indices, norms = quantizer.quantize(flat)
            return {
                "shape": tensor.shape,
                "indices": indices.to(torch.uint8 if self.bits <= 8 else torch.int16),
                "norms": norms.to(torch.float16),
                "mode": "mse",
            }

    def _decompress(self, compressed: dict) -> torch.Tensor:
        """Decompress back to full tensor."""
        shape = compressed["shape"]
        head_dim = shape[-1]
        device = compressed["norms"].device
        quantizer = self._get_quantizer(head_dim, device)

        if compressed["mode"] == "ip":
            recon = quantizer.dequantize(
                compressed["mse_indices"].long(),
                compressed["norms"].float(),
                compressed["qjl_signs"].float(),
                compressed["residual_norms"].float(),
            )
        else:
            recon = quantizer.dequantize(
                compressed["indices"].long(),
                compressed["norms"].float(),
            )

        return recon.reshape(shape)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update cache with new key/value states.

        For layers in skip_layers (e.g. DeltaNet layers in Qwen3.5),
        stores uncompressed. For attention layers, applies TurboQuant.
        """
        # Extend storage lists
        while len(self._compressed_keys) <= layer_idx:
            self._compressed_keys.append(None)
            self._compressed_values.append(None)

        should_compress = layer_idx not in self.skip_layers

        if self._compressed_keys[layer_idx] is not None and should_compress:
            old_keys = self._decompress(self._compressed_keys[layer_idx])
            old_values = self._decompress(self._compressed_values[layer_idx])
            full_keys = torch.cat([old_keys, key_states], dim=2)
            full_values = torch.cat([old_values, value_states], dim=2)
        elif len(self.key_cache) > layer_idx and self.key_cache[layer_idx].numel() > 0:
            full_keys = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            full_values = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
        else:
            full_keys = key_states
            full_values = value_states

        # Compress attention layers, store DeltaNet layers as-is
        if should_compress:
            self._compressed_keys[layer_idx] = self._compress(full_keys)
            self._compressed_values[layer_idx] = self._compress(full_values)

        # Maintain parent class state for compatibility
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(full_keys)
            self.value_cache.append(full_values)
        else:
            self.key_cache[layer_idx] = full_keys
            self.value_cache[layer_idx] = full_values

        return full_keys, full_values

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx < len(self._compressed_keys) and self._compressed_keys[layer_idx] is not None:
            return self._compressed_keys[layer_idx]["shape"][2]
        if layer_idx < len(self.key_cache):
            return self.key_cache[layer_idx].shape[2]
        return 0

    def memory_usage_bytes(self) -> int:
        """Report actual memory usage (compressed + uncompressed layers)."""
        total = 0
        for comp in self._compressed_keys + self._compressed_values:
            if comp is None:
                continue
            for k, v in comp.items():
                if isinstance(v, torch.Tensor):
                    total += v.nelement() * v.element_size()
        # Uncompressed layers (DeltaNet etc.)
        for layer_idx in self.skip_layers:
            if layer_idx < len(self.key_cache):
                total += self.key_cache[layer_idx].nelement() * self.key_cache[layer_idx].element_size()
                total += self.value_cache[layer_idx].nelement() * self.value_cache[layer_idx].element_size()
        return total

    def memory_usage_mb(self) -> float:
        return self.memory_usage_bytes() / (1024 * 1024)


def make_cache_for_model(model_id: str, bits: int = 3, mode: str = "mse") -> TurboQuantKVCache:
    """Create a TurboQuantKVCache configured for a specific model.

    Automatically detects hybrid architectures and sets skip_layers.
    """
    from turboquant.model_configs import get_model_config

    config = get_model_config(model_id)

    skip_layers = set()
    if config.attention_layer_indices is not None:
        # Skip all layers that are NOT attention layers (e.g. DeltaNet)
        all_layers = set(range(config.num_layers))
        attn_layers = set(config.attention_layer_indices)
        skip_layers = all_layers - attn_layers

    return TurboQuantKVCache(bits=bits, mode=mode, skip_layers=skip_layers)
