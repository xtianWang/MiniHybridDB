"""Compare independent query vectors against an exact, single-query NumPy scan."""
import argparse
from time import perf_counter
from typing import Callable

import numpy as np

from .hnsw import HNSWIndex


def measure(queries: np.ndarray, search: Callable) -> tuple[list, np.ndarray]:
    results, times = [], []
    for query in queries:
        start = perf_counter()
        results.append(search(query))
        times.append(perf_counter() - start)
    return results, np.asarray(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("n", 2000), ("dim", 64), ("queries", 100), ("k", 10),
                          ("M", 16), ("ef-construction", 200), ("ef-search", 64), ("seed", 42)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--metric", choices=["cosine", "l2"], default="cosine")
    args = parser.parse_args()
    if not 1 <= args.k <= args.n or args.queries < 1:
        parser.error("Require 1 <= k <= n and positive queries")
    rng = np.random.default_rng(args.seed)
    rows = rng.standard_normal((args.n + args.queries, args.dim), dtype=np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    corpus, queries = rows[:args.n], rows[args.n:]
    index = HNSWIndex(args.dim, args.metric, args.M, args.ef_construction, args.ef_search, args.seed)
    start = perf_counter()
    for i, row in enumerate(corpus):
        index.add(str(i), row)
    build = perf_counter() - start

    def exact(query: np.ndarray) -> np.ndarray:
        if args.metric == "cosine":
            distances = -np.einsum("ij,j->i", corpus, query)
        else:
            distances = np.linalg.norm(corpus - query, axis=1)
        return np.argpartition(distances, args.k - 1)[:args.k]

    truth, baseline = measure(queries, exact)
    hits, ann = measure(queries, lambda q: index.search(q, args.k))
    recall = np.mean([len(set(expected) & {int(doc) for doc, _ in found}) / args.k
                      for expected, found in zip(truth, hits)])
    print("| Metric | Value |")
    print("|---|---:|")
    print(f"| Build (s) | {build:.3f} |")
    print(f"| Build (vectors/s) | {args.n / build:.1f} |")
    print(f"| Recall@{args.k} | {recall:.3f} |")
    for label, seconds in (("HNSW", ann), ("Brute-force", baseline)):
        print(f"| {label} QPS | {1 / seconds.mean():.1f} |")
        ms = seconds * 1000
        for stat, value in zip(("Mean", "P50", "P95", "P99"),
                               [ms.mean(), *np.percentile(ms, [50, 95, 99])]):
            print(f"| {label} {stat} (ms) | {value:.4f} |")
    print(f"| Speedup | {baseline.mean() / ann.mean():.4f}x |")


if __name__ == "__main__":
    main()
