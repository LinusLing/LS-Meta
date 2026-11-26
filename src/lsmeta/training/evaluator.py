"""Exact full-ranking evaluation with protocol-correct positive masking."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class RankingResult:
    metrics: dict[str, float]
    per_user: dict[int, dict[str, float]]
    evaluated_users: int
    elapsed_seconds: float

    def as_dict(self, *, include_per_user: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            **self.metrics,
            "evaluated_users": self.evaluated_users,
            "elapsed_seconds": self.elapsed_seconds,
        }
        if include_per_user:
            result["per_user"] = self.per_user
        return result


def _to_positive_dict(values: Any) -> dict[int, np.ndarray]:
    if values is None:
        return {}
    if hasattr(values, "tocsr"):
        matrix = values.tocsr()
        return {
            user: matrix.indices[matrix.indptr[user] : matrix.indptr[user + 1]].astype(
                np.int64, copy=True
            )
            for user in range(matrix.shape[0])
            if matrix.indptr[user + 1] > matrix.indptr[user]
        }
    if isinstance(values, Mapping):
        return {
            int(user): np.unique(np.asarray(items, dtype=np.int64))
            for user, items in values.items()
            if len(items)
        }
    if isinstance(values, Sequence):
        return {
            int(user): np.unique(np.asarray(items, dtype=np.int64))
            for user, items in enumerate(values)
            if len(items)
        }
    raise TypeError("positives must be a mapping, sequence, or SciPy CSR matrix")


def merge_positive_sets(*values: Any) -> dict[int, np.ndarray]:
    dictionaries = [_to_positive_dict(value) for value in values if value is not None]
    users = set().union(*(dictionary.keys() for dictionary in dictionaries))
    merged: dict[int, np.ndarray] = {}
    for user in users:
        parts = [dictionary[user] for dictionary in dictionaries if user in dictionary]
        merged[user] = np.unique(np.concatenate(parts)).astype(np.int64, copy=False)
    return merged


def _embedding_matrices(model: nn.Module) -> tuple[Tensor, Tensor]:
    state = model.forward_embeddings()
    if hasattr(state, "users") and hasattr(state, "items"):
        return state.users, state.items
    if isinstance(state, tuple) and len(state) >= 2:
        return state[0], state[1]
    raise TypeError("model.forward_embeddings() must expose users/items or return a tuple")


@torch.no_grad()
def evaluate_ranking(
    model: nn.Module,
    targets: Any,
    *,
    mask_positives: Any,
    cutoffs: Sequence[int] = (5, 10, 20, 50),
    user_batch_size: int = 256,
    return_per_user: bool = True,
) -> RankingResult:
    """Evaluate macro Recall/NDCG using exact all-item scores.

    ``mask_positives`` must be train positives for validation and train+validation
    positives for final test.  An overlap with targets raises immediately instead
    of silently masking a held-out relevant item.
    """
    cutoffs = tuple(sorted({int(k) for k in cutoffs}))
    if not cutoffs or cutoffs[0] < 1:
        raise ValueError("cutoffs must contain positive integers")
    if user_batch_size < 1:
        raise ValueError("user_batch_size must be positive")
    target_dict = _to_positive_dict(targets)
    mask_dict = _to_positive_dict(mask_positives)
    users = sorted(user for user, items in target_dict.items() if len(items))
    for user in users:
        overlap = np.intersect1d(
            target_dict[user], mask_dict.get(user, np.empty(0, dtype=np.int64))
        )
        if overlap.size:
            raise ValueError(
                f"held-out targets overlap the score mask for user {user}: "
                f"{overlap[:5].tolist()}"
            )
    start_time = time.perf_counter()
    was_training = model.training
    model.eval()
    user_embeddings, item_embeddings = _embedding_matrices(model)
    num_items = int(item_embeddings.shape[0])
    maximum_k = min(cutoffs[-1], num_items)
    if maximum_k < 1:
        raise ValueError("cannot evaluate a model with zero items")

    sums = {f"recall@{k}": 0.0 for k in cutoffs}
    sums.update({f"ndcg@{k}": 0.0 for k in cutoffs})
    per_user: dict[int, dict[str, float]] = {}

    for start in range(0, len(users), user_batch_size):
        batch_users = users[start : start + user_batch_size]
        user_tensor = torch.as_tensor(
            batch_users, dtype=torch.long, device=user_embeddings.device
        )
        scores = user_embeddings[user_tensor] @ item_embeddings.t()
        mask_rows: list[int] = []
        mask_columns: list[int] = []
        for row, user in enumerate(batch_users):
            known = mask_dict.get(user)
            if known is None or not len(known):
                continue
            valid_known = known[(known >= 0) & (known < num_items)]
            mask_rows.extend([row] * len(valid_known))
            mask_columns.extend(valid_known.tolist())
        if mask_rows:
            scores[
                torch.as_tensor(mask_rows, device=scores.device),
                torch.as_tensor(mask_columns, device=scores.device),
            ] = -torch.inf
        ranking = torch.topk(scores, k=maximum_k, dim=1).indices.cpu().numpy()

        for row, user in enumerate(batch_users):
            relevant = set(target_dict[user].tolist())
            user_metrics: dict[str, float] = {}
            for requested_k in cutoffs:
                effective_k = min(requested_k, maximum_k)
                top_items = ranking[row, :effective_k]
                relevance = np.fromiter(
                    (1.0 if int(item) in relevant else 0.0 for item in top_items),
                    dtype=np.float64,
                    count=effective_k,
                )
                recall = float(relevance.sum() / len(relevant))
                discounts = 1.0 / np.log2(np.arange(2, effective_k + 2))
                dcg = float((relevance * discounts).sum())
                ideal_length = min(len(relevant), effective_k)
                idcg = float(discounts[:ideal_length].sum())
                ndcg = dcg / idcg if idcg else 0.0
                user_metrics[f"recall@{requested_k}"] = recall
                user_metrics[f"ndcg@{requested_k}"] = ndcg
                sums[f"recall@{requested_k}"] += recall
                sums[f"ndcg@{requested_k}"] += ndcg
            if return_per_user:
                per_user[user] = user_metrics

    denominator = max(1, len(users))
    metrics = {name: value / denominator for name, value in sums.items()}
    if was_training:
        model.train()
    return RankingResult(
        metrics=metrics,
        per_user=per_user,
        evaluated_users=len(users),
        elapsed_seconds=time.perf_counter() - start_time,
    )


def evaluate_validation(
    model: nn.Module,
    *,
    train_positives: Any,
    validation_positives: Any,
    cutoffs: Sequence[int] = (5, 10, 20, 50),
    user_batch_size: int = 256,
) -> RankingResult:
    return evaluate_ranking(
        model,
        validation_positives,
        mask_positives=train_positives,
        cutoffs=cutoffs,
        user_batch_size=user_batch_size,
    )


def evaluate_test(
    model: nn.Module,
    *,
    train_positives: Any,
    validation_positives: Any,
    test_positives: Any,
    cutoffs: Sequence[int] = (5, 10, 20, 50),
    user_batch_size: int = 256,
) -> RankingResult:
    return evaluate_ranking(
        model,
        test_positives,
        mask_positives=merge_positive_sets(train_positives, validation_positives),
        cutoffs=cutoffs,
        user_batch_size=user_batch_size,
    )
