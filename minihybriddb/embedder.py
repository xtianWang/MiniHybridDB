import hashlib
from collections import Counter

import numpy as np

from .bm25 import tokenize


class DeterministicEmbedder:
    def __init__(self, dim: int = 128, seed: int = 42):
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.key = hashlib.sha256(str(seed).encode()).digest()

    def embed(self, text: str) -> np.ndarray:
        text = text.lower()
        features = Counter("w:" + token for token in tokenize(text))
        for size in (2, 3):
            features.update(text[i:i + size] for i in range(len(text) - size + 1))
        vector = np.zeros(self.dim, dtype=np.float32)
        for token, weight in features.items():
            digest = hashlib.blake2b(token.encode(), key=self.key, digest_size=8).digest()
            bits = int.from_bytes(digest, "little")
            vector[(bits >> 1) % self.dim] += weight if bits & 1 else -weight
        return vector / (np.linalg.norm(vector) or 1)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.stack([self.embed(text) for text in texts])
