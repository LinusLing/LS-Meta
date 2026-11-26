"""Structural profiles computed exclusively from the fixed training graph."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Iterable

import numpy as np

from .types import ClusterProfile, ProjectionEstimate, TrainGraph


def _seed_for_user(base_seed: int, user_id: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{user_id}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


class StructuralProfiler:
    """Precomputes graph-wide statistics and lazily profiles projection triangles."""

    def __init__(
        self,
        graph: TrainGraph,
        *,
        seed: int = 2024,
        exact_pair_limit: int = 100_000,
        sampled_pairs: int = 4_096,
        pagerank_alpha: float = 0.85,
        pagerank_tolerance: float = 1e-10,
        pagerank_max_iter: int = 200,
    ) -> None:
        self.graph = graph
        self.seed = int(seed)
        self.exact_pair_limit = int(exact_pair_limit)
        self.sampled_pairs = int(sampled_pairs)
        self.user_degree = np.diff(graph.matrix.indptr).astype(np.float64)
        self.item_degree = np.asarray(graph.matrix.sum(axis=0)).ravel().astype(np.float64)
        weighted_items = graph.matrix @ self.item_degree
        self.neighbor_item_degree = np.divide(
            np.asarray(weighted_items).ravel(),
            self.user_degree,
            out=np.zeros_like(self.user_degree),
            where=self.user_degree > 0,
        )
        self.user_pagerank = self._pagerank(
            alpha=pagerank_alpha,
            tolerance=pagerank_tolerance,
            max_iter=pagerank_max_iter,
        )[: graph.num_users]
        self._projection_cache: dict[int, ProjectionEstimate] = {}
        self.baselines = {
            "user_degree_mean": float(self.user_degree.mean()) if graph.num_users else 0.0,
            "user_pagerank_mean": float(self.user_pagerank.mean()) if graph.num_users else 0.0,
            "item_degree_mean": float(self.item_degree.mean()) if graph.num_items else 0.0,
            "neighbor_item_degree_mean": (
                float(self.neighbor_item_degree.mean()) if graph.num_users else 0.0
            ),
        }

    def _pagerank(self, *, alpha: float, tolerance: float, max_iter: int) -> np.ndarray:
        matrix = self.graph.matrix
        n_users, n_items = matrix.shape
        n_nodes = n_users + n_items
        if n_nodes == 0:
            return np.empty(0, dtype=np.float64)
        user_degree = self.user_degree
        item_degree = self.item_degree
        rank_u = np.full(n_users, 1.0 / n_nodes, dtype=np.float64)
        rank_i = np.full(n_items, 1.0 / n_nodes, dtype=np.float64)
        teleport = (1.0 - alpha) / n_nodes
        for _ in range(max_iter):
            dangling = float(rank_u[user_degree == 0].sum() + rank_i[item_degree == 0].sum())
            dangling_share = alpha * dangling / n_nodes
            from_items = np.divide(rank_i, item_degree, out=np.zeros_like(rank_i), where=item_degree > 0)
            from_users = np.divide(rank_u, user_degree, out=np.zeros_like(rank_u), where=user_degree > 0)
            next_u = teleport + dangling_share + alpha * np.asarray(matrix @ from_items).ravel()
            next_i = teleport + dangling_share + alpha * np.asarray(matrix.T @ from_users).ravel()
            error = float(np.abs(next_u - rank_u).sum() + np.abs(next_i - rank_i).sum())
            rank_u, rank_i = next_u, next_i
            if error < tolerance:
                break
        ranks = np.concatenate([rank_u, rank_i])
        total = ranks.sum()
        return ranks / total if total > 0 else ranks

    def _projection_neighbors(self, user_id: int) -> np.ndarray:
        matrix = self.graph.matrix
        item_ids = matrix.indices[matrix.indptr[user_id] : matrix.indptr[user_id + 1]]
        if item_ids.size == 0:
            return np.empty(0, dtype=np.int64)
        candidates = matrix[:, item_ids].getnnz(axis=1)
        neighbors = np.flatnonzero(np.asarray(candidates).ravel() > 0).astype(np.int64)
        return neighbors[neighbors != user_id]

    def _share_item(self, user_a: int, user_b: int) -> bool:
        matrix = self.graph.matrix
        a = matrix.indices[matrix.indptr[user_a] : matrix.indptr[user_a + 1]]
        b = matrix.indices[matrix.indptr[user_b] : matrix.indptr[user_b + 1]]
        ia = ib = 0
        while ia < a.size and ib < b.size:
            if a[ia] == b[ib]:
                return True
            if a[ia] < b[ib]:
                ia += 1
            else:
                ib += 1
        return False

    @staticmethod
    def _sample_pair_positions(
        n: int, count: int, rng: np.random.Generator
    ) -> list[tuple[int, int]]:
        pairs: set[tuple[int, int]] = set()
        while len(pairs) < count:
            remaining = count - len(pairs)
            left = rng.integers(0, n, size=max(remaining * 2, 16))
            right = rng.integers(0, n, size=max(remaining * 2, 16))
            for i, j in zip(left.tolist(), right.tolist()):
                if i == j:
                    continue
                if i > j:
                    i, j = j, i
                pairs.add((i, j))
                if len(pairs) == count:
                    break
        return sorted(pairs)

    def projection_clustering(self, user_id: int) -> ProjectionEstimate:
        user_id = int(user_id)
        cached = self._projection_cache.get(user_id)
        if cached is not None:
            return cached
        neighbors = self._projection_neighbors(user_id)
        n = int(neighbors.size)
        total_pairs = n * (n - 1) // 2
        if total_pairs == 0:
            estimate = ProjectionEstimate(0.0, "exact", total_pairs, total_pairs, 0.0)
        elif total_pairs <= self.exact_pair_limit:
            sub = self.graph.matrix[neighbors]
            shared = (sub @ sub.T).tocsr()
            shared.setdiag(0)
            shared.eliminate_zeros()
            connected_pairs = int(shared.nnz // 2)
            estimate = ProjectionEstimate(
                connected_pairs / total_pairs,
                "exact",
                total_pairs,
                total_pairs,
                0.0,
            )
        else:
            sample_size = min(self.sampled_pairs, total_pairs)
            rng = np.random.default_rng(_seed_for_user(self.seed, user_id))
            positions = self._sample_pair_positions(n, sample_size, rng)
            successes = sum(
                self._share_item(int(neighbors[i]), int(neighbors[j])) for i, j in positions
            )
            value = successes / sample_size
            finite_population = math.sqrt((total_pairs - sample_size) / (total_pairs - 1))
            standard_error = math.sqrt(value * (1.0 - value) / sample_size) * finite_population
            estimate = ProjectionEstimate(
                value,
                "sampled",
                total_pairs,
                sample_size,
                standard_error,
            )
        self._projection_cache[user_id] = estimate
        return estimate

    def profile_cluster(
        self,
        cluster_id: int,
        members: Iterable[int],
        *,
        sample_cap: int,
        rng: np.random.Generator,
    ) -> ClusterProfile:
        member_ids = np.asarray(sorted(set(int(u) for u in members)), dtype=np.int64)
        if member_ids.size == 0:
            raise ValueError(f"cluster {cluster_id} has no members")
        sample_size = min(int(sample_cap), int(member_ids.size))
        sampled = np.sort(rng.choice(member_ids, size=sample_size, replace=False))
        clustering = [self.projection_clustering(int(user)) for user in sampled]
        modes = Counter(item.mode for item in clustering)
        profile_baselines = dict(self.baselines)
        profile_baselines["projection_clustering_median"] = float(
            np.median([item.value for item in clustering])
        )
        return ClusterProfile(
            cluster_id=int(cluster_id),
            cluster_size=int(member_ids.size),
            sampled_users=tuple(int(x) for x in sampled),
            user_degree=float(self.user_degree[sampled].mean()),
            pagerank=float(self.user_pagerank[sampled].mean()),
            projection_clustering=float(np.mean([item.value for item in clustering])),
            neighbor_item_degree=float(self.neighbor_item_degree[sampled].mean()),
            clustering_modes=dict(modes),
            clustering_standard_error=float(
                math.sqrt(sum(item.standard_error**2 for item in clustering)) / sample_size
            ),
            baselines=profile_baselines,
        )
