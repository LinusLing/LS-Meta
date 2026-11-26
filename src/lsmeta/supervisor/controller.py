"""Synchronous cluster profiling and semantic supervision."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .llm_provider import LLMGenerationError, RoleProvider
from .profiling import StructuralProfiler
from .prompts import PROMPT_VERSION, build_role_prompt
from .semantic_encoder import SemanticEncoder
from .types import CycleResult, InjectionPatch, SupervisorSnapshot, TrainGraph


@dataclass(frozen=True)
class SubmissionStatus:
    submitted: bool
    cycle_id: int | None
    reason: str


class SupervisorEngine:
    """Pure CPU cycle executor; it never receives or mutates a model."""

    def __init__(
        self,
        graph: TrainGraph,
        *,
        encoder: SemanticEncoder,
        role_provider: RoleProvider,
        seed: int = 2024,
        sample_cap: int = 50,
        clusters_per_cycle: int = 5,
        exact_pair_limit: int = 100_000,
        sampled_pairs: int = 4_096,
    ) -> None:
        self.graph = graph
        self.encoder = encoder
        self.role_provider = role_provider
        self.seed = int(seed)
        self.sample_cap = int(sample_cap)
        self.clusters_per_cycle = int(clusters_per_cycle)
        self._exact_pair_limit = int(exact_pair_limit)
        self._sampled_pairs = int(sampled_pairs)
        self._profiler: StructuralProfiler | None = None

    def _get_profiler(self) -> StructuralProfiler:
        if self._profiler is None:
            self._profiler = StructuralProfiler(
                self.graph,
                seed=self.seed,
                exact_pair_limit=self._exact_pair_limit,
                sampled_pairs=self._sampled_pairs,
            )
        return self._profiler

    def choose_clusters(
        self,
        snapshot: SupervisorSnapshot,
        *,
        cycle_id: int,
        eligible_clusters: np.ndarray | None = None,
    ) -> np.ndarray:
        if snapshot.train_graph_hash != self.graph.graph_hash:
            raise ValueError("snapshot graph hash does not match the Supervisor training graph")
        cluster_ids, sizes = np.unique(snapshot.primary_cluster_ids, return_counts=True)
        if eligible_clusters is not None:
            mask = np.isin(cluster_ids, eligible_clusters)
            cluster_ids, sizes = cluster_ids[mask], sizes[mask]
        if cluster_ids.size == 0:
            return np.empty(0, dtype=np.int64)
        count = min(self.clusters_per_cycle, int(cluster_ids.size))
        weights = np.log1p(sizes.astype(np.float64))
        weights /= weights.sum()
        rng = np.random.default_rng(self.seed + int(cycle_id))
        return np.sort(rng.choice(cluster_ids, size=count, replace=False, p=weights))

    def run_cycle(
        self,
        snapshot: SupervisorSnapshot,
        *,
        cycle_id: int,
        selected_clusters: np.ndarray,
    ) -> CycleResult:
        rng = np.random.default_rng(self.seed + int(cycle_id))
        events: list[dict[str, Any]] = []
        patches: list[InjectionPatch] = []
        for cluster_id in selected_clusters.tolist():
            cluster_started = time.perf_counter()
            profile_wall_seconds = 0.0
            llm_wall_seconds = 0.0
            encoding_wall_seconds = 0.0
            members = np.flatnonzero(snapshot.primary_cluster_ids == cluster_id)
            try:
                profile_started = time.perf_counter()
                profile = self._get_profiler().profile_cluster(
                    int(cluster_id), members, sample_cap=self.sample_cap, rng=rng
                )
                profile_payload = profile.as_dict()
                profile_wall_seconds = time.perf_counter() - profile_started
                prompt = build_role_prompt(profile)
                assert self.role_provider is not None
                llm_started = time.perf_counter()
                try:
                    response = self.role_provider.infer(prompt)
                finally:
                    llm_wall_seconds = time.perf_counter() - llm_started
                label = response.label
                encoding_started = time.perf_counter()
                semantic = self.encoder.encode(label)
                encoding_wall_seconds = time.perf_counter() - encoding_started
                digest = response.prompt_hash
                metadata = {
                    "prompt_version": PROMPT_VERSION,
                    "llm_model": response.model,
                    "llm_model_digest": response.model_digest,
                    "llm_attempts": response.attempts,
                    "llm_cache_hit": response.cache_hit,
                }
                metadata.update(
                    {
                        "profile_wall_seconds": profile_wall_seconds,
                        "llm_wall_seconds": llm_wall_seconds,
                        "encoding_wall_seconds": encoding_wall_seconds,
                        "cluster_wall_seconds": time.perf_counter() - cluster_started,
                    }
                )
                patches.append(
                    InjectionPatch(
                        cycle_id=cycle_id,
                        cluster_id=int(cluster_id),
                        trigger_epoch=snapshot.trigger_epoch,
                        semantic_unit_vector=semantic,
                        profile=profile_payload,
                        label=label,
                        prompt_hash=digest,
                        metadata=metadata,
                    )
                )
                events.append(
                    {
                        "event": "patch_created",
                        "cycle_id": cycle_id,
                        "trigger_epoch": snapshot.trigger_epoch,
                        "cluster_id": int(cluster_id),
                        "label": label,
                        "prompt_hash": digest,
                        "profile": profile_payload,
                        "metadata": metadata,
                        "encoder": self.encoder.metadata(),
                    }
                )
            except (LLMGenerationError, RuntimeError, ValueError) as error:
                events.append(
                    {
                        "event": "patch_skipped",
                        "cycle_id": cycle_id,
                        "trigger_epoch": snapshot.trigger_epoch,
                        "cluster_id": int(cluster_id),
                        "reason": f"{type(error).__name__}: {error}",
                        "metadata": {
                            "profile_wall_seconds": profile_wall_seconds,
                            "llm_wall_seconds": llm_wall_seconds,
                            "encoding_wall_seconds": encoding_wall_seconds,
                            "cluster_wall_seconds": time.perf_counter() - cluster_started,
                        },
                    }
                )
        return CycleResult(
            cycle_id=cycle_id,
            trigger_epoch=snapshot.trigger_epoch,
            patches=tuple(patches),
            events=tuple(events),
        )


class SyncSupervisor:
    """Run each diagnosis to completion before the next validation checkpoint."""

    def __init__(
        self,
        engine: SupervisorEngine,
        *,
        cooldown_epochs: int = 20,
        max_patch_age_epochs: int = 20,
    ) -> None:
        self.engine = engine
        self.cooldown_epochs = int(cooldown_epochs)
        self.max_patch_age_epochs = int(max_patch_age_epochs)
        self._next_cycle_id = 0
        self._last_submitted: dict[int, int] = {}
        self._events: list[dict[str, Any]] = []
        self._ready: list[CycleResult] = []

    def _new_submission(self, snapshot: SupervisorSnapshot) -> tuple[int, np.ndarray]:
        cycle_id = self._next_cycle_id
        self._next_cycle_id += 1
        occupied = np.unique(snapshot.primary_cluster_ids)
        eligible = np.asarray(
            [
                cluster
                for cluster in occupied
                if snapshot.trigger_epoch - self._last_submitted.get(int(cluster), -10**9)
                >= self.cooldown_epochs
            ],
            dtype=np.int64,
        )
        selected = self.engine.choose_clusters(
            snapshot, cycle_id=cycle_id, eligible_clusters=eligible
        )
        for cluster in selected:
            self._last_submitted[int(cluster)] = snapshot.trigger_epoch
        return cycle_id, selected

    def _accept_result(self, result: CycleResult, current_epoch: int) -> list[InjectionPatch]:
        self._events.extend(dict(event) for event in result.events)
        age = int(current_epoch) - result.trigger_epoch
        if age > self.max_patch_age_epochs:
            self._events.append(
                {
                    "event": "patch_cycle_stale",
                    "cycle_id": result.cycle_id,
                    "trigger_epoch": result.trigger_epoch,
                    "current_epoch": int(current_epoch),
                    "age": age,
                }
            )
            return []
        return list(result.patches)

    def pop_events(self) -> list[dict[str, Any]]:
        events, self._events = self._events, []
        return events

    def maybe_submit(self, snapshot: SupervisorSnapshot) -> SubmissionStatus:
        cycle_id, selected = self._new_submission(snapshot)
        if selected.size == 0:
            self._events.append(
                {"event": "cycle_skipped", "cycle_id": cycle_id, "reason": "cooldown_or_empty"}
            )
            return SubmissionStatus(False, cycle_id, "cooldown_or_empty")
        self._ready.append(
            self.engine.run_cycle(snapshot, cycle_id=cycle_id, selected_clusters=selected)
        )
        return SubmissionStatus(True, cycle_id, "completed_sync")

    def drain_ready(self, current_epoch: int) -> list[InjectionPatch]:
        ready, self._ready = self._ready, []
        return [
            patch
            for result in ready
            for patch in self._accept_result(result, current_epoch=current_epoch)
        ]

    def close(self) -> None:
        self._ready.clear()
