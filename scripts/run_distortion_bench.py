"""
Standalone distortion benchmark — no GPU model needed.

Tests TurboQuant MSE and IP distortion on random vectors.
Uses head_dim=256 (Qwen3.5) and head_dim=128 (Llama) to compare.

Verifies the theoretical bounds from the paper:
  - MSE: D_mse <= (sqrt(3)*pi/2) * (1/4^b)
  - IP:  D_prod <= (sqrt(3)*pi^2 * ||y||^2) / d * (1/4^b)

Usage:
    python scripts/run_distortion_bench.py
    python scripts/run_distortion_bench.py --dims 128 256 --bits 1 2 3 4
"""

import argparse
import math
import time
import torch
from turboquant.quantizer import TurboQuantMSE, TurboQuantIP


def mse_distortion(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    mse = (x - x_hat).pow(2).sum(dim=-1).mean()
    norm_sq = x.pow(2).sum(dim=-1).mean()
    return (mse / norm_sq).item()


def ip_distortion(x: torch.Tensor, y: torch.Tensor, x_hat: torch.Tensor) -> float:
    ip_true = (y * x).sum(dim=-1)
    ip_approx = (y * x_hat).sum(dim=-1)
    ip_err = (ip_true - ip_approx).pow(2).mean()
    d = x.shape[-1]
    normalizer = y.pow(2).sum(dim=-1).mean() * x.pow(2).sum(dim=-1).mean() / d
    return (ip_err / normalizer).item()


def theoretical_mse_bound(bits: int) -> float:
    return math.sqrt(3) * math.pi / 2 * (1 / 4**bits)


def theoretical_ip_bound(bits: int) -> float:
    return math.sqrt(3) * math.pi**2 / (4**bits)


def main():
    parser = argparse.ArgumentParser(description="TurboQuant Distortion Benchmark")
    parser.add_argument("--dims", type=int, nargs="+", default=[128, 256],
                        help="Vector dimensions to test (128=Llama, 256=Qwen3.5)")
    parser.add_argument("--bits", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--n-vectors", type=int, default=10000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    for d in args.dims:
        n = args.n_vectors
        label = "Llama-style" if d == 128 else "Qwen3.5-style" if d == 256 else f"d={d}"
        print(f"\n{'='*70}")
        print(f"Dimension: {d} ({label})")
        print(f"Vectors: {n}, Device: {device}")
        print(f"{'='*70}")

        x = torch.randn(n, d, device=device)
        x = x / x.norm(dim=-1, keepdim=True)
        y = torch.randn(n, d, device=device)
        y = y / y.norm(dim=-1, keepdim=True)

        header = f"{'bits':>4s}  {'MSE_dist':>10s}  {'MSE_bound':>10s}  {'MSE_ok':>6s}  {'IP_dist':>10s}  {'IP_bound':>10s}  {'IP_ok':>6s}  {'time_ms':>8s}"
        print(header)
        print("-" * len(header))

        for bits in args.bits:
            mse_q = TurboQuantMSE(d, bits=bits).to(device)
            ip_q = TurboQuantIP(d, bits=max(bits, 2)).to(device)

            t0 = time.perf_counter()
            with torch.no_grad():
                x_hat_mse = mse_q(x)
                x_hat_ip = ip_q(x)
            t1 = time.perf_counter()

            mse_d = mse_distortion(x, x_hat_mse)
            mse_b = theoretical_mse_bound(bits)
            ip_d = ip_distortion(x, y, x_hat_ip)
            ip_b = theoretical_ip_bound(max(bits, 2))

            print(
                f"{bits:>4d}  {mse_d:>10.6f}  {mse_b:>10.6f}  {'PASS' if mse_d <= mse_b * 1.1 else 'FAIL':>6s}  "
                f"{ip_d:>10.6f}  {ip_b:>10.6f}  {'PASS' if ip_d <= ip_b * 1.1 else 'FAIL':>6s}  "
                f"{(t1-t0)*1000:>8.1f}"
            )

        print(f"\nMemory per vector ({d}-dim):")
        print(f"  FP16:         {d * 2:>6d} bytes ({16} bits/dim)")
        for bits in args.bits:
            size = d * bits // 8 + 4
            ratio = d * 2 / size
            print(f"  TurboQuant-{bits}b: {size:>6d} bytes ({bits} bits/dim)  {ratio:.1f}x compression")

    # Qwen3.5 KV cache comparison
    print(f"\n{'='*70}")
    print("Qwen3.5 KV Cache Memory Comparison (per token, per layer)")
    print(f"{'='*70}")
    head_dim = 256
    for kv_heads, model in [(4, "Qwen3.5-9B"), (2, "Qwen3.5-35B-A3B")]:
        fp16_bytes = 2 * kv_heads * head_dim * 2  # K+V, 2 bytes each
        print(f"\n  {model} ({kv_heads} KV heads, head_dim={head_dim}):")
        print(f"    FP16: {fp16_bytes} bytes/token/layer")
        for bits in args.bits:
            tq_bytes = 2 * kv_heads * (head_dim * bits // 8 + 4)
            ratio = fp16_bytes / tq_bytes
            print(f"    TQ-{bits}b: {tq_bytes} bytes/token/layer  ({ratio:.1f}x compression)")


if __name__ == "__main__":
    main()
