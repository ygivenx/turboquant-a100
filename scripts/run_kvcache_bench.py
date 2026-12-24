"""
KV Cache Compression Benchmark on A100 — tailored for Qwen3.5.

Qwen3.5 uses hybrid DeltaNet + Attention architecture:
  - Only 25% of layers have KV caches (every 4th layer)
  - head_dim=256 (larger than Llama's 128 — better for TurboQuant)
  - GQA with 2-4 KV heads

Tests TurboQuant at various bit-widths against FP16 baseline.
Measures: needle-in-haystack accuracy, throughput, memory.

Usage:
    # Quick validation with 0.8B
    python scripts/run_kvcache_bench.py --model Qwen/Qwen3.5-0.8B --bits 3

    # Primary benchmark: 9B on single A100
    python scripts/run_kvcache_bench.py --model Qwen/Qwen3.5-9B-Base --bits 2 3 4

    # MoE 35B across 2 GPUs
    python scripts/run_kvcache_bench.py --model Qwen/Qwen3.5-35B-A3B-Base --bits 3 4

    # Compare Qwen vs Llama
    python scripts/run_kvcache_bench.py --model meta-llama/Llama-3.1-8B-Instruct --bits 3
"""

import argparse
import time
import json
import torch
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer
from turboquant.kv_cache import make_cache_for_model
from turboquant.model_configs import get_model_config, print_model_summary


def measure_memory(device: int = 0) -> float:
    """Return current GPU memory usage in MB."""
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize(device)
    return torch.cuda.memory_allocated(device) / (1024 * 1024)


def needle_in_haystack(
    model,
    tokenizer,
    cache_factory,
    context_lengths: list[int],
    needle: str = "The secret number is 42.",
    question: str = "What is the secret number?",
) -> dict:
    """Run needle-in-haystack test at various context lengths."""
    results = {}
    filler = "This is some filler text that serves as the haystack. " * 100

    for ctx_len in context_lengths:
        tokens_per_filler = len(tokenizer.encode(filler, add_special_tokens=False))
        target_filler_tokens = ctx_len - 100
        n_repeats = max(1, target_filler_tokens // tokens_per_filler)

        insert_pos = n_repeats // 4
        parts = []
        for i in range(n_repeats):
            if i == insert_pos:
                parts.append(needle)
            parts.append(filler)
        context = " ".join(parts)

        # Use chat template for instruct models, raw prompt for base models
        raw_prompt = f"{context}\n\nQuestion: {question}\nAnswer:"
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            messages = [
                {"role": "user", "content": f"Read the following text carefully:\n\n{context}\n\n{question} Reply with just the number, nothing else."}
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = raw_prompt
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=ctx_len)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        actual_len = inputs["input_ids"].shape[1]

        cache = cache_factory() if cache_factory else None

        mem_before = measure_memory()
        t0 = time.perf_counter()

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=20,
                past_key_values=cache,
                do_sample=False,
            )

        t1 = time.perf_counter()
        mem_after = measure_memory()

        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        found = "42" in response

        cache_mem = cache.memory_usage_mb() if hasattr(cache, "memory_usage_mb") else (mem_after - mem_before)

        results[actual_len] = {
            "found_needle": found,
            "response": response.strip(),
            "time_s": round(t1 - t0, 2),
            "cache_memory_mb": round(cache_mem, 1),
            "peak_memory_mb": round(mem_after, 1),
        }
        print(f"  ctx={actual_len:>6d}  found={found}  time={t1-t0:.2f}s  cache={cache_mem:.1f}MB")

        del cache
        torch.cuda.empty_cache()

    return results


def throughput_test(
    model,
    tokenizer,
    cache_factory,
    prompt_len: int = 2048,
    gen_tokens: int = 128,
    n_runs: int = 3,
) -> dict:
    """Measure tokens/sec for prefill + generation."""
    dummy = "Hello world. " * (prompt_len // 3)
    inputs = tokenizer(dummy, return_tensors="pt", truncation=True, max_length=prompt_len)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Warmup
    cache = cache_factory() if cache_factory else None
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=5, past_key_values=cache, do_sample=False)
    del cache
    torch.cuda.empty_cache()

    times = []
    for _ in range(n_runs):
        cache = cache_factory() if cache_factory else None
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=gen_tokens, past_key_values=cache, do_sample=False)

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)
        del cache
        torch.cuda.empty_cache()

    avg_time = sum(times) / len(times)
    return {
        "prompt_tokens": inputs["input_ids"].shape[1],
        "generated_tokens": gen_tokens,
        "avg_time_s": round(avg_time, 3),
        "tokens_per_sec": round(gen_tokens / avg_time, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="TurboQuant KV Cache Benchmark (Qwen3.5)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
                        help="HuggingFace model ID (default: Qwen2.5-7B-Instruct)")
    parser.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--mode", type=str, default="mse", choices=["mse", "ip"])
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[1024, 4096, 16384, 65536])
    parser.add_argument("--output", type=str, default="results/kv_bench.json")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"])
    parser.add_argument("--skip-throughput", action="store_true", help="Skip throughput test")
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    args = parser.parse_args()

    # Print model architecture info
    model_config = get_model_config(args.model)
    print_model_summary(model_config)
    print()

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
        attn_implementation="sdpa",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_results = {
        "model": args.model,
        "dtype": args.dtype,
        "architecture": {
            "hybrid": model_config.is_hybrid,
            "moe": model_config.is_moe,
            "total_layers": model_config.num_layers,
            "attention_layers": model_config.num_attention_layers,
            "kv_heads": model_config.num_kv_heads,
            "head_dim": model_config.head_dim,
        },
        "experiments": {},
    }

    # Baseline
    print("\n=== Baseline (FP16 KV cache) ===")
    print("Needle-in-haystack:")
    baseline_needle = needle_in_haystack(model, tokenizer, cache_factory=None, context_lengths=args.context_lengths)
    baseline_throughput = {}
    if not args.skip_throughput:
        print("Throughput:")
        baseline_throughput = throughput_test(model, tokenizer, cache_factory=None)
    all_results["experiments"]["baseline"] = {
        "needle": baseline_needle,
        "throughput": baseline_throughput,
    }

    # TurboQuant at each bit-width
    for bits in args.bits:
        label = f"turboquant_{args.mode}_{bits}bit"
        print(f"\n=== TurboQuant {args.mode.upper()} @ {bits} bits ===")
        if model_config.is_hybrid:
            print(f"  Compressing {model_config.num_attention_layers}/{model_config.num_layers} layers "
                  f"(DeltaNet layers pass through uncompressed)")

        def make_cache(b=bits, m=args.mode, cfg=model.config):
            return make_cache_for_model(cfg, bits=b, mode=m)

        print("Needle-in-haystack:")
        tq_needle = needle_in_haystack(model, tokenizer, cache_factory=make_cache, context_lengths=args.context_lengths)

        tq_throughput = {}
        if not args.skip_throughput:
            print("Throughput:")
            tq_throughput = throughput_test(model, tokenizer, cache_factory=make_cache)

        all_results["experiments"][label] = {
            "needle": tq_needle,
            "throughput": tq_throughput,
        }

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Model: {args.model}")
    if model_config.is_hybrid:
        print(f"Architecture: Hybrid — only {model_config.num_attention_layers}/{model_config.num_layers} layers have KV cache")
    print()
    for name, exp in all_results["experiments"].items():
        needle_pass = sum(1 for v in exp["needle"].values() if v["found_needle"])
        needle_total = len(exp["needle"])
        tp = exp["throughput"].get("tokens_per_sec", "N/A")
        avg_cache = sum(v["cache_memory_mb"] for v in exp["needle"].values()) / needle_total if needle_total else 0
        print(f"  {name:>30s}  needle={needle_pass}/{needle_total}  "
              f"avg_cache={avg_cache:.1f}MB  {tp} tok/s")


if __name__ == "__main__":
    main()
