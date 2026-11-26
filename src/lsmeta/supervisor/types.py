"""Immutable messages shared between the trainer and supervisor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class TrainGraph:
    """The only graph type accepted by the Supervisor.

    The matrix has users on rows and items on columns.  Validation and test
    interactions deliberately have no representation in this type.
    """

    matrix: sparse.csr_matrix = field(repr=False)
    graph_hash: str

    def __post_init__(self) -> None:
        matrix = self.matrix.tocsr(copy=True)
        matrix.sum_duplicates()
        matrix.data[:] = 1.0
        matrix.eliminate_zeros()
        matrix.sort_indices()
        object.__setattr__(self, "matrix", matrix)

    @property
    def num_users(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def num_items(self) -> int:
        return int(self.matrix.shape[1])

    @property
    def num_edges(self) -> int:
        return int(self.matrix.nnz)


@dataclass(frozen=True)
class ProjectionEstimate:
    value: float
    mode: str
    pairs_total: int
    pairs_evaluated: int
    standard_error: float


@dataclass(frozen=True)
class ClusterProfile:
    cluster_id: int
    cluster_size: int
    sampled_users: tuple[int, ...]
    user_degree: float
    pagerank: float
    projection_clustering: float
    neighbor_item_degree: float
    clustering_modes: Mapping[str, int]
    clustering_standard_error: float
    baselines: Mapping[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "cluster_size": self.cluster_size,
            "sample_size": len(self.sampled_users),
            "sampled_users": list(self.sampled_users),
            "user_degree": self.user_degree,
            "pagerank": self.pagerank,
            "projection_clustering": self.projection_clustering,
            "neighbor_item_degree": self.neighbor_item_degree,
            "clustering_modes": dict(self.clustering_modes),
            "clustering_standard_error": self.clustering_standard_error,
            "baselines": dict(self.baselines),
        }


@dataclass(frozen=True)
class SupervisorSnapshot:
    trigger_epoch: int
    primary_cluster_ids: np.ndarray = field(repr=False)
    train_graph_hash: str
    codebook_version: int

    def __post_init__(self) -> None:
        ids = np.asarray(self.primary_cluster_ids, dtype=np.int64).copy()
        ids.setflags(write=False)
        object.__setattr__(self, "primary_cluster_ids", ids)


@dataclass(frozen=True)
class InjectionPatch:
    cycle_id: int
    cluster_id: int
    trigger_epoch: int
    semantic_unit_vector: np.ndarray = field(repr=False)
    profile: Mapping[str, Any]
    label: str
    prompt_hash: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        vector = np.asarray(self.semantic_unit_vector, dtype=np.float32).copy()
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValueError("semantic vector must have a finite, non-zero norm")
        vector /= norm
        vector.setflags(write=False)
        object.__setattr__(self, "semantic_unit_vector", vector)


@dataclass(frozen=True)
class CycleResult:
    cycle_id: int
    trigger_epoch: int
    patches: tuple[InjectionPatch, ...]
    events: tuple[Mapping[str, Any], ...]
