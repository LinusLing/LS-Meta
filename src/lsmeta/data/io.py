from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np
import scipy.sparse as sp

from lsmeta.config import atomic_write_text


Interactions = dict[int, np.ndarray]


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_interactions(path: Path) -> Interactions:
    """Read user-item lists, merging repeated users and removing duplicate edges."""
    if not path.is_file():
        raise FileNotFoundError(path)
    collected: dict[int, set[int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            fields = raw_line.strip().split()
            if not fields:
                continue
            try:
                values = [int(field) for field in fields]
            except ValueError as exc:
                raise ValueError(f"Non-integer token in {path}:{line_number}") from exc
            user, items = values[0], values[1:]
            if user < 0 or any(item < 0 for item in items):
                raise ValueError(f"Negative identifier in {path}:{line_number}")
            if not items:
                continue
            collected.setdefault(user, set()).update(items)
    return {
        user: np.asarray(sorted(items), dtype=np.int64)
        for user, items in sorted(collected.items())
        if items
    }


def write_interactions(path: Path, interactions: Mapping[int, np.ndarray]) -> None:
    lines: list[str] = []
    for user in sorted(interactions):
        items = np.unique(np.asarray(interactions[user], dtype=np.int64))
        if items.size:
            lines.append(f"{int(user)} {' '.join(str(int(item)) for item in items)}")
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def interaction_count(interactions: Mapping[int, np.ndarray]) -> int:
    return sum(len(items) for items in interactions.values())


def infer_shape(*collections: Mapping[int, np.ndarray]) -> tuple[int, int]:
    max_user = -1
    max_item = -1
    for interactions in collections:
        if interactions:
            max_user = max(max_user, max(interactions))
        for items in interactions.values():
            if len(items):
                max_item = max(max_item, int(np.max(items)))
    if max_user < 0 or max_item < 0:
        raise ValueError("Cannot infer a bipartite shape from empty interactions")
    return max_user + 1, max_item + 1


def interactions_to_csr(
    interactions: Mapping[int, np.ndarray], n_users: int, n_items: int
) -> sp.csr_matrix:
    edge_count = interaction_count(interactions)
    rows = np.empty(edge_count, dtype=np.int64)
    cols = np.empty(edge_count, dtype=np.int64)
    offset = 0
    for user, items in interactions.items():
        values = np.unique(np.asarray(items, dtype=np.int64))
        length = len(values)
        rows[offset : offset + length] = int(user)
        cols[offset : offset + length] = values
        offset += length
    matrix = sp.csr_matrix(
        (np.ones(offset, dtype=np.uint8), (rows[:offset], cols[:offset])),
        shape=(n_users, n_items),
        dtype=np.uint8,
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1
    matrix.sort_indices()
    return matrix


def canonical_csr(matrix: sp.spmatrix) -> sp.csr_matrix:
    result = matrix.tocsr(copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    if result.nnz:
        result.data = np.ones(result.nnz, dtype=np.uint8)
    else:
        result.data = result.data.astype(np.uint8)
    return result


def csr_sha256(matrix: sp.spmatrix) -> str:
    canonical = canonical_csr(matrix)
    digest = hashlib.sha256(b"lsmeta-csr-v1\0")
    digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
    digest.update(np.asarray(canonical.indptr, dtype="<i8").tobytes())
    digest.update(np.asarray(canonical.indices, dtype="<i8").tobytes())
    digest.update(np.asarray(canonical.data, dtype=np.uint8).tobytes())
    return digest.hexdigest()


def interactions_sha256(interactions: Mapping[int, np.ndarray]) -> str:
    digest = hashlib.sha256(b"lsmeta-interactions-v1\0")
    for user in sorted(interactions):
        items = np.unique(np.asarray(interactions[user], dtype="<i8"))
        digest.update(np.asarray([int(user), len(items)], dtype="<i8").tobytes())
        digest.update(items.tobytes())
    return digest.hexdigest()
