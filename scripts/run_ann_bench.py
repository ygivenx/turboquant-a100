"""
Approximate Nearest Neighbor benchmark using TurboQuant.

Compresses a database of vectors with TurboQuant, then measures
recall@k compared to exact brute-force search.

Usage:
    python scripts/run_ann_bench.py --dataset random
    python scripts/run_ann_bench.py --dataset glove --bits 3 4
"""

import argparse
import time
import torch
import numpy as np
from pathlib import Path

from turboquant.quantizer import TurboQuantMSE, TurboQuantIP


def load_dataset(name: str, dim: int = 200, n_db: int = 50000, n_queries: int = 1000, device: str = "cpu"):
    """Load or generate dataset."""
    if name == "random":
        db = torch.randn(n_db, dim, device=device)
        queries = torch.randn(n_queries, dim, device=device)
        return db, queries
    elif name == "glove":
        # Try to load GloVe; fall back to random
        glove_path = Path("data/glove.6B.200d.pt")
        if glove_path.exists():
            data = torch.load(glove_path, map_location=device)
            db = data[:n_db]
            queries = data[n_db : n_db + n_queries]
            return db, queries
        else:
            print(f"GloVe not found at {glove_path}, generating random data with d={dim}")
            return load_dataset("random", dim=dim, n_db=n_db, n_queries=n_queries, device=device)
    else:
        raise ValueError(f"Unknown dataset: {name}")


def exact_topk(db: torch.Tensor, queries: torch.Tensor, k: int = 10) -> torch.Tensor:
    """Brute-force exact top-k by inner product."""
    scores = queries @ db.T  # (n_queries, n_db)
    return scores.topk(k, dim=-1).indices  # (n_queries, k)


def recall_at_k(true_indices: torch.Tensor, pred_indices: torch.Tensor) -> float:
    """Compute recall@k: fraction of true top-k found in predicted top-k."""
    k = true_indices.shape[1]
    matches = 0
    for i in range(true_indices.shape[0]):
        true_set = set(true_indices[i].tolist())
        pred_set = set(pred_indices[i].tolist())
        matches += len(true_set & pred_set)
    return matches / (true_indices.shape[0] * k)


def main():
    parser = argparse.ArgumentParser(description="TurboQuant ANN Benchmark")
    parser.add_argument("--dataset", type=str, default="random", choices=["random", "glove"])
    parser.add_argument("--dim", type=int, default=200)
    parser.add_argument("--n-db", type=int, default=50000)
    parser.add_argument("--n-queries", type=int, default=1000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Dataset: {args.dataset}, dim={args.dim}, db_size={args.n_db}, queries={args.n_queries}")
    db, queries = load_dataset(args.dataset, args.dim, args.n_db, args.n_queries, args.device)

    # Exact baseline
    print("\nComputing exact top-k...")
    t0 = time.perf_counter()
    true_topk = exact_topk(db, queries, args.k)
    t_exact = time.perf_counter() - t0
    print(f"  Exact search: {t_exact:.3f}s")

    header = f"{'method':>20s}  {'bits':>4s}  {'recall@{}'.format(args.k):>10s}  {'compress_s':>10s}  {'search_s':>10s}  {'mem_MB':>8s}"
    print(f"\n{header}")
    print("-" * len(header))

    for bits in args.bits:
        for mode, Quantizer in [("MSE", TurboQuantMSE), ("IP", TurboQuantIP)]:
            effective_bits = max(bits, 2) if mode == "IP" else bits
            q = Quantizer(args.dim, bits=effective_bits).to(args.device)

            # Compress database
            t0 = time.perf_counter()
            with torch.no_grad():
                db_compressed = q(db)
            t_compress = time.perf_counter() - t0

            # Search using compressed database
            t0 = time.perf_counter()
            pred_topk = exact_topk(db_compressed, queries, args.k)
            t_search = time.perf_counter() - t0

            recall = recall_at_k(true_topk, pred_topk)
            mem_mb = db_compressed.nelement() * db_compressed.element_size() / (1024 * 1024)

            label = f"TQ-{mode}-{effective_bits}b"
            print(f"{label:>20s}  {effective_bits:>4d}  {recall:>10.4f}  {t_compress:>10.3f}  {t_search:>10.3f}  {mem_mb:>8.1f}")


if __name__ == "__main__":
    main()
