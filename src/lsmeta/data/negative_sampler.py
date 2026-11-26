from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class NegativeSampler:
    train_matrix: sp.csr_matrix
    negative_size: int
    seed: int

    def __post_init__(self) -> None:
        if self.negative_size < 1:
            raise ValueError("negative_size must be positive")
        self.train_matrix = self.train_matrix.tocsr()
        self.rng = np.random.default_rng(self.seed)
        self.edge_users, self.edge_items = self.train_matrix.nonzero()
        self.n_items = self.train_matrix.shape[1]

    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        edge_indices = self.rng.integers(0, len(self.edge_users), size=batch_size)
        users = self.edge_users[edge_indices].astype(np.int64, copy=False)
        positives = self.edge_items[edge_indices].astype(np.int64, copy=False)
        negatives = self.sample_negatives(users)
        return users, positives, negatives

    def sample_negatives(self, users: np.ndarray) -> np.ndarray:
        users = np.asarray(users, dtype=np.int64)
        result = self.rng.integers(
            0, self.n_items, size=(len(users), self.negative_size), dtype=np.int64
        )
        for row, user in enumerate(users):
            start, end = self.train_matrix.indptr[user : user + 2]
            positives = self.train_matrix.indices[start:end]
            if len(positives) >= self.n_items:
                raise RuntimeError(f"User {user} has no negative items")
            invalid = np.isin(result[row], positives, assume_unique=False)
            attempts = 0
            while invalid.any() and attempts < 32:
                result[row, invalid] = self.rng.integers(0, self.n_items, size=int(invalid.sum()))
                invalid = np.isin(result[row], positives, assume_unique=False)
                attempts += 1
            if invalid.any():
                candidates = np.setdiff1d(np.arange(self.n_items), positives, assume_unique=True)
                result[row, invalid] = self.rng.choice(candidates, size=int(invalid.sum()), replace=True)
        return result
