# TurboQuant

**Online Vector Quantization with Near-optimal Distortion Rate** — A100 implementation

TurboQuant compresses KV cache vectors using random rotation + scalar quantization, achieving near-optimal rate-distortion tradeoffs. Designed for long-context LLM inference on A100 GPUs.

## How it works

1. **TurboQuantMSE** (Algorithm 1) — MSE-optimal quantization via random rotation (QR decomposition) followed by Lloyd-Max scalar quantization on each coordinate
2. **TurboQuantIP** (Algorithm 2) — Inner-product optimal quantization that combines MSE quantization at (b-1) bits with a 1-bit QJL (Quantized Johnson-Lindenstrauss) correction on the residual

After random rotation, each coordinate follows a distribution that converges to N(0, 1/d) for high dimensions, enabling efficient 1D quantization with precomputed codebooks.

## Theoretical guarantees

Distortion bounds from the paper:

- **MSE:** `D_mse <= (sqrt(3) * pi / 2) * (1 / 4^b)`
- **Inner product:** `D_ip <= (sqrt(3) * pi^2 * ||y||^2) / d * (1 / 4^b)`

## Distortion benchmarks

Tested on 10,000 random unit vectors (CUDA):

### Dimension 128 (Llama-style)

| Bits | MSE distortion | MSE bound | | IP distortion | IP bound | |
|------|---------------|-----------|------|--------------|----------|------|
| 1 | 0.361174 | 0.680175 | PASS | 0.535689 | 1.068416 | PASS |
| 2 | 0.115991 | 0.170044 | PASS | 0.535689 | 1.068416 | PASS |
| 3 | 0.033942 | 0.042511 | PASS | 0.171767 | 0.267104 | PASS |
| 4 | 0.009285 | 0.010628 | PASS | 0.050858 | 0.066776 | PASS |

### Dimension 256 (Qwen3.5-style)

| Bits | MSE distortion | MSE bound | | IP distortion | IP bound | |
|------|---------------|-----------|------|--------------|----------|------|
| 1 | 0.362179 | 0.680175 | PASS | 0.574927 | 1.068416 | PASS |
| 2 | 0.116763 | 0.170044 | PASS | 0.574927 | 1.068416 | PASS |
| 3 | 0.034296 | 0.042511 | PASS | 0.183099 | 0.267104 | PASS |
| 4 | 0.009421 | 0.010628 | PASS | 0.053517 | 0.066776 | PASS |

### Memory per vector

**128-dim (Llama):**

| Format | Bytes | Compression |
|--------|-------|-------------|
| FP16 | 256 | 1x |
| TurboQuant-1b | 20 | 12.8x |
| TurboQuant-2b | 36 | 7.1x |
| TurboQuant-3b | 52 | 4.9x |
| TurboQuant-4b | 68 | 3.8x |

**256-dim (Qwen3.5):**

| Format | Bytes | Compression |
|--------|-------|-------------|
| FP16 | 512 | 1x |
| TurboQuant-1b | 36 | 14.2x |
| TurboQuant-2b | 68 | 7.5x |
| TurboQuant-3b | 100 | 5.1x |
| TurboQuant-4b | 132 | 3.9x |

## KV cache memory comparison

Per token, per layer:

**Qwen3.5-9B** (4 KV heads, head_dim=256):

| Format | Bytes/token/layer | Compression |
|--------|-------------------|-------------|
| FP16 | 4096 | 1x |
| TQ-1b | 288 | 14.2x |
| TQ-2b | 544 | 7.5x |
| TQ-3b | 800 | 5.1x |
| TQ-4b | 1056 | 3.9x |

**Qwen3.5-35B-A3B** (2 KV heads, head_dim=256):

| Format | Bytes/token/layer | Compression |
|--------|-------------------|-------------|
| FP16 | 2048 | 1x |
| TQ-1b | 144 | 14.2x |
| TQ-2b | 272 | 7.5x |
| TQ-3b | 400 | 5.1x |
| TQ-4b | 528 | 3.9x |

## Supported models

| Model | Type | KV heads | head_dim | Attention layers | Notes |
|-------|------|----------|----------|-----------------|-------|
| Qwen3.5-0.8B | Hybrid (DeltaNet + Attention) | 2 | 256 | 6 / 24 | Quick validation |
| Qwen3.5-4B | Hybrid | 4 | 256 | 8 / 32 | Fits 1x A100 40GB |
| Qwen3.5-9B | Hybrid | 4 | 256 | 8 / 32 | Primary benchmark target |
| Qwen3.5-35B-A3B | Hybrid MoE (35B total, 3B active) | 2 | 256 | 10 / 40 | 2x A100 40GB |
| Llama-3.1-8B | Standard transformer | 8 | 128 | 32 / 32 | Comparison baseline |

Qwen3.5's hybrid architecture (3x DeltaNet + 1x Attention repeating) means only ~25% of layers need KV cache compression — DeltaNet layers use linear attention with no KV cache.

## Usage

```python
from turboquant import TurboQuantKVCache, make_cache_for_model

# Drop-in replacement for HuggingFace DynamicCache
cache = make_cache_for_model("Qwen/Qwen3.5-9B-Base", bits=3, mode="mse")
outputs = model.generate(..., past_key_values=cache)

# Or configure manually
cache = TurboQuantKVCache(bits=3, mode="mse", skip_layers={0,1,2, 4,5,6})
```

## Install

```bash
uv pip install -e .
```

## Run benchmarks

```bash
python scripts/run_distortion_bench.py
python scripts/run_kvcache_bench.py
python scripts/run_ann_bench.py
```
