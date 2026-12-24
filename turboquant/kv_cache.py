"""
TurboQuant KV cache integration for HuggingFace Transformers.

Two cache implementations:
  1. TurboQuantKVCache — for standard transformers (Llama, Mistral, Qwen2.5, etc.)
  2. make_qwen35_cache() — for Qwen3.5's hybrid DeltaNet + Attention architecture.
     Subclasses the actual Qwen3_5DynamicCache so isinstance checks pass.
"""

import torch
import torch.nn as nn
from turboquant.quantizer import TurboQuantMSE, TurboQuantIP


class _QuantizerMixin:
    """Shared quantizer management for both cache types."""

    def _init_quantizer_state(self, bits: int, mode: str, seed: int):
        self._tq_bits = bits
        self._tq_mode = mode
        self._tq_seed = seed
        self._quantizers: dict[tuple[int, str], nn.Module] = {}
        self._compressed_keys: dict[int, dict] = {}
        self._compressed_values: dict[int, dict] = {}

    def _get_quantizer(self, dim: int, device: torch.device) -> nn.Module:
        key = (dim, str(device))
        if key not in self._quantizers:
            if self._tq_mode == "ip":
                q = TurboQuantIP(dim, bits=self._tq_bits, seed=self._tq_seed)
            else:
                q = TurboQuantMSE(dim, bits=self._tq_bits, seed=self._tq_seed)
            q = q.to(device)
            self._quantizers[key] = q
        return self._quantizers[key]

    def _compress(self, tensor: torch.Tensor) -> dict:
        """Compress a key or value tensor: (batch, heads, seq_len, head_dim)."""
        batch, heads, seq_len, head_dim = tensor.shape
        quantizer = self._get_quantizer(head_dim, tensor.device)
        flat = tensor.reshape(-1, head_dim)

        if self._tq_mode == "ip":
            mse_idx, norms, qjl_signs, res_norms = quantizer.quantize(flat)
            return {
                "shape": tensor.shape,
                "mse_indices": mse_idx.to(torch.uint8 if self._tq_bits <= 8 else torch.int16),
                "norms": norms.to(torch.float16),
                "qjl_signs": qjl_signs.to(torch.int8),
                "residual_norms": res_norms.to(torch.float16),
                "mode": "ip",
            }
        else:
            indices, norms = quantizer.quantize(flat)
            return {
                "shape": tensor.shape,
                "indices": indices.to(torch.uint8 if self._tq_bits <= 8 else torch.int16),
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

    def memory_usage_bytes(self) -> int:
        total = 0
        for comp in list(self._compressed_keys.values()) + list(self._compressed_values.values()):
            for k, v in comp.items():
                if isinstance(v, torch.Tensor):
                    total += v.nelement() * v.element_size()
        return total

    def memory_usage_mb(self) -> float:
        return self.memory_usage_bytes() / (1024 * 1024)


class TurboQuantKVCache(_QuantizerMixin):
    """TurboQuant cache for standard transformers (Llama, Mistral, Qwen2.5, etc.).

    Usage:
        cache = TurboQuantKVCache(bits=3, mode="mse")
        outputs = model.generate(..., past_key_values=cache)
    """

    def __init__(self, bits: int = 3, mode: str = "mse", seed: int = 42):
        from transformers import DynamicCache
        self._inner = DynamicCache()
        self._init_quantizer_state(bits, mode, seed)

    def __getattr__(self, name):
        if name.startswith("_") or name in (
            "update", "get_seq_length", "memory_usage_bytes", "memory_usage_mb",
        ):
            raise AttributeError(name)
        return getattr(self._inner, name)

    @property
    def key_cache(self):
        return self._inner.key_cache

    @property
    def value_cache(self):
        return self._inner.value_cache

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full_keys, full_values = self._inner.update(key_states, value_states, layer_idx, cache_kwargs)
        self._compressed_keys[layer_idx] = self._compress(full_keys)
        self._compressed_values[layer_idx] = self._compress(full_values)
        return full_keys, full_values

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._inner.get_seq_length(layer_idx)


def make_qwen35_cache(config, bits: int = 3, mode: str = "mse", seed: int = 42):
    """Create a TurboQuant cache for Qwen3.5 by subclassing its native cache class.

    This dynamically subclasses Qwen3_5DynamicCache so that isinstance checks pass
    and the model's generate() method uses our cache properly.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

    # Create a proper subclass of the model's own cache
    class _TQQwen35Cache(_QuantizerMixin, Qwen3_5DynamicCache):
        def __init__(self, cfg, bits, mode, seed):
            Qwen3_5DynamicCache.__init__(self, cfg)
            self._init_quantizer_state(bits, mode, seed)

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            is_attention = layer_idx in self.transformer_layers
            orig_dtype = key_states.dtype

            if self.key_cache[layer_idx] is None:
                full_keys = key_states
                full_values = value_states
            else:
                if is_attention and layer_idx in self._compressed_keys:
                    old_keys = self._decompress(self._compressed_keys[layer_idx]).to(orig_dtype)
                    old_values = self._decompress(self._compressed_values[layer_idx]).to(orig_dtype)
                    full_keys = torch.cat([old_keys, key_states], dim=2)
                    full_values = torch.cat([old_values, value_states], dim=2)
                else:
                    full_keys = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
                    full_values = torch.cat([self.value_cache[layer_idx], value_states], dim=2)

            if is_attention:
                # Compress for storage
                self._compressed_keys[layer_idx] = self._compress(full_keys)
                self._compressed_values[layer_idx] = self._compress(full_values)
                # Keep uncompressed temporarily — model uses it for THIS step's attention.
                # It will be overwritten on the next update call.
                self.key_cache[layer_idx] = full_keys.to(orig_dtype)
                self.value_cache[layer_idx] = full_values.to(orig_dtype)
            else:
                self.key_cache[layer_idx] = full_keys
                self.value_cache[layer_idx] = full_values

            return self.key_cache[layer_idx], self.value_cache[layer_idx]

    return _TQQwen35Cache(config, bits, mode, seed)


def make_cache_for_model(model_id_or_config, bits: int = 3, mode: str = "mse"):
    """Create a TurboQuant cache configured for a specific model.

    Auto-detects Qwen3.5 hybrid architecture vs standard transformers.
    """
    from transformers import AutoConfig

    if isinstance(model_id_or_config, str):
        config = AutoConfig.from_pretrained(model_id_or_config, trust_remote_code=True)
    else:
        config = model_id_or_config

    if hasattr(config, "layer_types") and "linear_attention" in getattr(config, "layer_types", []):
        return make_qwen35_cache(config, bits=bits, mode=mode)

    return TurboQuantKVCache(bits=bits, mode=mode)
