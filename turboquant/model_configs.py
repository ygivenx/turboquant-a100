"""
Model-specific configurations for TurboQuant KV cache compression.

Qwen3.5 uses a hybrid architecture:
  - 3x Gated DeltaNet (linear attention, NO KV cache) + 1x Gated Attention (HAS KV cache)
  - Only attention layers produce KV caches, DeltaNet layers do not
  - This means ~25% of layers need compression

This module identifies which layers have KV caches and their dimensions.
"""

from dataclasses import dataclass, field
from transformers import AutoConfig


@dataclass
class ModelKVConfig:
    model_id: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    # Layer indices that have traditional attention (and thus KV caches)
    # None means ALL layers have KV caches (standard transformer)
    attention_layer_indices: list[int] | None = None
    is_hybrid: bool = False
    is_moe: bool = False
    total_params: str = ""
    active_params: str = ""
    max_context: int = 262144
    notes: str = ""

    @property
    def num_attention_layers(self) -> int:
        if self.attention_layer_indices is not None:
            return len(self.attention_layer_indices)
        return self.num_layers

    def kv_cache_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """Bytes per token for the full KV cache (all attention layers, K+V)."""
        return 2 * self.num_attention_layers * self.num_kv_heads * self.head_dim * dtype_bytes

    def kv_cache_mb(self, seq_len: int, batch_size: int = 1, dtype_bytes: int = 2) -> float:
        return self.kv_cache_bytes_per_token(dtype_bytes) * seq_len * batch_size / (1024 * 1024)

    def compressed_kv_cache_mb(self, seq_len: int, bits: int = 3, batch_size: int = 1) -> float:
        bytes_per_token = 2 * self.num_attention_layers * self.num_kv_heads * self.head_dim * bits / 8
        # Add norm overhead (~4 bytes per vector)
        norm_overhead = 2 * self.num_attention_layers * self.num_kv_heads * 4
        return (bytes_per_token + norm_overhead) * seq_len * batch_size / (1024 * 1024)


def _qwen35_attention_layers(num_layers: int) -> list[int]:
    """Qwen3.5 hybrid pattern: every 4th layer (index 3, 7, 11, ...) is attention."""
    return [i for i in range(num_layers) if i % 4 == 3]


# Pre-defined configs for models we care about
KNOWN_CONFIGS: dict[str, ModelKVConfig] = {
    # Qwen3.5 family — hybrid DeltaNet + Attention
    "Qwen/Qwen3.5-0.8B": ModelKVConfig(
        model_id="Qwen/Qwen3.5-0.8B",
        num_layers=24, num_kv_heads=2, head_dim=256,
        attention_layer_indices=_qwen35_attention_layers(24),
        is_hybrid=True, total_params="0.8B", active_params="0.8B",
        notes="Tiny model, good for quick validation",
    ),
    "Qwen/Qwen3.5-4B": ModelKVConfig(
        model_id="Qwen/Qwen3.5-4B",
        num_layers=32, num_kv_heads=4, head_dim=256,
        attention_layer_indices=_qwen35_attention_layers(32),
        is_hybrid=True, total_params="4B", active_params="4B",
        notes="Fits easily on 1x A100 40GB",
    ),
    "Qwen/Qwen3.5-9B-Base": ModelKVConfig(
        model_id="Qwen/Qwen3.5-9B-Base",
        num_layers=32, num_kv_heads=4, head_dim=256,
        attention_layer_indices=_qwen35_attention_layers(32),
        is_hybrid=True, total_params="9B", active_params="9B",
        notes="Primary benchmark target — 1x A100 40GB",
    ),
    "Qwen/Qwen3.5-35B-A3B-Base": ModelKVConfig(
        model_id="Qwen/Qwen3.5-35B-A3B-Base",
        num_layers=40, num_kv_heads=2, head_dim=256,
        attention_layer_indices=_qwen35_attention_layers(40),
        is_hybrid=True, is_moe=True,
        total_params="35B", active_params="3B",
        notes="MoE — 35B total, 3B active. Fits on 2x A100 40GB",
    ),
    # Qwen2.5 — standard transformer, instruct-tuned (good for needle test)
    "Qwen/Qwen2.5-7B-Instruct": ModelKVConfig(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        num_layers=28, num_kv_heads=4, head_dim=128,
        attention_layer_indices=None,
        total_params="7.6B", active_params="7.6B",
        max_context=131072,
        notes="Standard transformer, instruct-tuned. All 28 layers have KV cache.",
    ),
    # Llama 3.1 for comparison
    "meta-llama/Llama-3.1-8B-Instruct": ModelKVConfig(
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        num_layers=32, num_kv_heads=8, head_dim=128,
        attention_layer_indices=None,
        total_params="8B", active_params="8B",
        max_context=131072,
        notes="Standard transformer — ALL 32 layers have KV cache",
    ),
}


def get_model_config(model_id: str) -> ModelKVConfig:
    """Get KV config for a model. Falls back to auto-detection from HF config."""
    if model_id in KNOWN_CONFIGS:
        return KNOWN_CONFIGS[model_id]

    # Auto-detect from HuggingFace config
    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)

    num_layers = getattr(hf_config, "num_hidden_layers", 32)
    num_kv_heads = getattr(hf_config, "num_key_value_heads",
                           getattr(hf_config, "num_attention_heads", 32))
    head_dim = getattr(hf_config, "head_dim",
                       getattr(hf_config, "hidden_size", 4096) // getattr(hf_config, "num_attention_heads", 32))

    # Detect hybrid architecture
    is_hybrid = hasattr(hf_config, "interleave_pattern") or "deltanet" in str(type(hf_config)).lower()
    attn_layers = None
    if is_hybrid:
        # Qwen3.5 pattern: every 4th layer
        attn_layers = _qwen35_attention_layers(num_layers)

    return ModelKVConfig(
        model_id=model_id,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        attention_layer_indices=attn_layers,
        is_hybrid=is_hybrid,
    )


def print_model_summary(config: ModelKVConfig):
    """Print a summary of model KV cache characteristics."""
    print(f"Model: {config.model_id}")
    print(f"  Architecture: {'Hybrid (DeltaNet + Attention)' if config.is_hybrid else 'Standard Transformer'}")
    if config.is_moe:
        print(f"  MoE: {config.total_params} total, {config.active_params} active")
    print(f"  Layers: {config.num_layers} total, {config.num_attention_layers} with KV cache")
    print(f"  KV heads: {config.num_kv_heads}, head_dim: {config.head_dim}")
    if config.attention_layer_indices is not None:
        print(f"  Attention layers: {config.attention_layer_indices}")

    for ctx in [4096, 16384, 65536, 131072]:
        fp16_mb = config.kv_cache_mb(ctx)
        tq3_mb = config.compressed_kv_cache_mb(ctx, bits=3)
        print(f"  KV @ {ctx:>6d} tokens: {fp16_mb:>8.1f} MB (FP16) → {tq3_mb:>8.1f} MB (TQ-3bit)  {fp16_mb/tq3_mb:.1f}x")
