import operator
from typing import Any

OPS = {"$eq": operator.eq, "$ne": operator.ne, "$gt": operator.gt,
       "$gte": operator.ge, "$lt": operator.lt, "$lte": operator.le,
       "$in": lambda value, choices: value in choices}


def matches_filter(metadata: dict[str, Any], flt: dict[str, Any] | None) -> bool:
    for key, condition in (flt or {}).items():
        if key not in metadata:
            return False
        conditions = condition if isinstance(condition, dict) else {"$eq": condition}
        for op, expected in conditions.items():
            if op not in OPS:
                raise ValueError(f"Unknown filter operator {op}")
            try:
                if not OPS[op](metadata[key], expected):
                    return False
            except TypeError:
                return False
    return True


def rrf_fuse(vector_results: list[tuple[str, float]], bm25_results: list[tuple[str, float]],
             k: int = 10, rrf_k: int = 60, vector_weight: float = 1.0,
             bm25_weight: float = 1.0) -> list[tuple[str, float, float | None, float | None]]:
    scores: dict[str, float] = {}
    if rrf_k < 0:
        raise ValueError("rrf_k must be nonnegative")
    for results, weight in ((vector_results, vector_weight), (bm25_results, bm25_weight)):
        if weight:
            for rank, (doc, _) in enumerate(results, 1):
                scores[doc] = scores.get(doc, 0.0) + weight / (rrf_k + rank)
    vec, lexical = dict(vector_results), dict(bm25_results)
    return [(doc, scores[doc], vec.get(doc), lexical.get(doc))
            for doc in sorted(scores, key=scores.get, reverse=True)[:k]]
