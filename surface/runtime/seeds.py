"""Deterministic, named random-number streams for reproducible runs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


def _seed_words(root_seed: int, namespace: str, index: int) -> list[int]:
    if not isinstance(root_seed, int) or isinstance(root_seed, bool):
        raise TypeError("root_seed must be an integer")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("index must be a non-negative integer")
    payload = f"{root_seed}:{namespace}:{index}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=16, person=b"surface-seeds").digest()
    return [int.from_bytes(digest[offset:offset + 4], "little") for offset in range(0, 16, 4)]


@dataclass(frozen=True)
class SeedLedger:
    """Derive independent streams without depending on Python's hash seed."""

    root_seed: int

    def seed(self, namespace: str, index: int = 0) -> int:
        if not namespace:
            raise ValueError("namespace must be non-empty")
        return int(np.random.SeedSequence(_seed_words(self.root_seed, namespace, index)).generate_state(1)[0])

    def sequence(self, namespace: str, index: int = 0) -> np.random.SeedSequence:
        if not namespace:
            raise ValueError("namespace must be non-empty")
        return np.random.SeedSequence(_seed_words(self.root_seed, namespace, index))

    def generator(self, namespace: str, index: int = 0) -> np.random.Generator:
        return np.random.default_rng(self.sequence(namespace, index))
