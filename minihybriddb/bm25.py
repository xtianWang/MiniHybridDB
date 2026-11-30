"""Incrementally maintained bilingual Okapi BM25 index."""
import heapq
import math
import re
from collections import Counter, defaultdict
from typing import Callable


def tokenize(text: str) -> list[str]:
    tokens = []
    for part in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.lower()):
        if part.isascii():
            tokens.append(part)
        else:
            tokens.extend(part)
            tokens.extend(part[i:i + 2] for i in range(len(part) - 1))
    return tokens


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, dict[str, int]] = {}
        self.terms: dict[str, Counter[str]] = {}
        self.lengths: dict[str, int] = {}
        self.total = 0

    def add(self, doc_id: str, text: str) -> None:
        tokens = tokenize(text)
        self.delete(doc_id)
        counts = Counter(tokens)
        self.terms[doc_id] = counts
        self.lengths[doc_id] = len(tokens)
        self.total += len(tokens)
        for term, count in counts.items():
            self.postings.setdefault(term, {})[doc_id] = count

    def delete(self, doc_id: str) -> bool:
        if doc_id not in self.terms:
            return False
        self.total -= self.lengths.pop(doc_id)
        for term in self.terms.pop(doc_id):
            posting = self.postings[term]
            del posting[doc_id]
            if not posting:
                del self.postings[term]
        return True

    def search(self, query: str, k: int = 10, filter_fn: Callable[[str], bool] | None = None) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        n = len(self.lengths)
        for term in dict.fromkeys(tokenize(query)):
            posting = self.postings.get(term, {})
            idf = math.log1p((n - len(posting) + 0.5) / (len(posting) + 0.5))
            for doc, tf in posting.items():
                if filter_fn and not filter_fn(doc):
                    continue
                norm = 1 - self.b + self.b * self.lengths[doc] * n / self.total
                scores[doc] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return heapq.nlargest(k, scores.items(), key=lambda pair: pair[1])

    def to_dict(self) -> dict:
        from copy import deepcopy
        return deepcopy(vars(self))

    @classmethod
    def from_dict(cls, state: dict) -> "BM25Index":
        from copy import deepcopy
        index = cls()
        vars(index).update(deepcopy(state))
        return index
