"""Compare independent query vectors against an exact, single-query NumPy scan."""
import argparse
from time import perf_counter
from typing import Callable

import numpy as np

from .engine import HybridEngine
from .hnsw import HNSWIndex


def measure(queries, search: Callable) -> tuple[list, np.ndarray]:
    results, times = [], []
    for query in queries:
        start = perf_counter()
        results.append(search(query))
        times.append(perf_counter() - start)
    return results, np.asarray(times)


def compare(args, corpus, queries, exact):
    engine = HybridEngine(args.dim, args.metric, M=args.M,
                          ef_construction=args.ef_construction, seed=args.seed)
    for i, row in enumerate(corpus):
        engine.upsert(str(i), f"topic{i % 40} tag{i % 127}", row)
    pairs = [(f"topic{i % 40} tag{i % 127}", q) for i, q in enumerate(queries)]

    def report(label, ef, recall, seconds):
        p50, p95 = np.percentile(seconds * 1000, [50, 95])
        print(f"| {label} | {ef} | {recall} | {1 / seconds.mean():.1f} | {p50:.4f} | {p95:.4f} |")

    print(f"| Method | efSearch | Recall@{args.k} | QPS | P50 (ms) | P95 (ms) |")
    print("|---|---:|---:|---:|---:|---:|")
    measure(queries[:10], exact)
    truth, seconds = measure(queries, exact)
    report("Brute-force", "-", "1.000", seconds)
    for ef in args.sweep:
        def search_vector(q):
            return engine.hnsw.search(q, args.k, ef)

        measure(queries[:10], search_vector)
        hits, seconds = measure(queries, search_vector)
        recall = np.mean([len(set(expected) & {int(doc) for doc, _ in found}) / args.k
                          for expected, found in zip(truth, hits)])
        report("HNSW", ef, f"{recall:.3f}", seconds)

    def search_hybrid(pair):
        text, vector = pair
        return engine.search(text, vector, k=args.k, ef_search=args.ef_search)

    measure(pairs[:10], search_hybrid)
    _, seconds = measure(pairs, search_hybrid)
    report("Hybrid", args.ef_search, "-", seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("n", 2000), ("dim", 64), ("queries", 100), ("k", 10),
                          ("M", 16), ("ef-construction", 200), ("ef-search", 64), ("seed", 42)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--metric", choices=["cosine", "l2"], default="cosine")
    parser.add_argument("--sweep", nargs="+", type=int, metavar="EF",
                        help="Compare these HNSW widths and benchmark hybrid at --ef-search")
    args = parser.parse_args()
    if args.sweep and min(*args.sweep, args.ef_search) < 1:
        parser.error("Search widths must be positive")
    if not 1 <= args.k <= args.n or args.queries < 1:
        parser.error("Require 1 <= k <= n and positive queries")
    rng = np.random.default_rng(args.seed)
    rows = rng.standard_normal((args.n + args.queries, args.dim), dtype=np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    corpus, queries = rows[:args.n], rows[args.n:]
    def exact(query: np.ndarray) -> np.ndarray:
        if args.metric == "cosine":
            distances = -np.einsum("ij,j->i", corpus, query)
        else:
            distances = np.linalg.norm(corpus - query, axis=1)
        return np.argpartition(distances, args.k - 1)[:args.k]

    if args.sweep:
        compare(args, corpus, queries, exact)
        return

    index = HNSWIndex(args.dim, args.metric, args.M, args.ef_construction, args.ef_search, args.seed)
    start = perf_counter()
    for i, row in enumerate(corpus):
        index.add(str(i), row)
    build = perf_counter() - start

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
