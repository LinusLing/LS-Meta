from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import scipy.sparse as sp

from lsmeta.config import resolve_path

from .io import (
    Interactions,
    canonical_csr,
    csr_sha256,
    infer_shape,
    interaction_count,
    interactions_to_csr,
    read_interactions,
)
from .split import PreparedSplit, prepare_fixed_split


def _freeze_interactions(interactions: Interactions) -> Mapping[int, np.ndarray]:
    frozen: dict[int, np.ndarray] = {}
    for user, items in interactions.items():
        values = np.asarray(items, dtype=np.int64)
        values.setflags(write=False)
        frozen[int(user)] = values
    return MappingProxyType(frozen)


@dataclass(frozen=True)
class SupervisorData:
    """The complete and intentionally narrow data surface visible to Supervisor."""

    train_matrix: sp.csr_matrix
    train_graph_hash: str
    dataset: str


@dataclass(frozen=True)
class DatasetBundle:
    dataset: str
    n_users: int
    n_items: int
    train_matrix: sp.csr_matrix
    train_pos: Mapping[int, np.ndarray]
    validation_pos: Mapping[int, np.ndarray]
    test_pos: Mapping[int, np.ndarray]
    train_graph_hash: str
    split_hash: str
    split_manifest_path: Path
    raw_directory: Path

    @property
    def valid_pos(self) -> Mapping[int, np.ndarray]:
        return self.validation_pos

    @property
    def train_edge_count(self) -> int:
        return int(self.train_matrix.nnz)

    def supervisor_data(self) -> SupervisorData:
        return SupervisorData(self.train_matrix, self.train_graph_hash, self.dataset)

    def heldout_matrix(self, partition: str) -> sp.csr_matrix:
        if partition in {"validation", "valid"}:
            source = self.validation_pos
        elif partition == "test":
            source = self.test_pos
        else:
            raise ValueError("partition must be validation or test")
        return interactions_to_csr(source, self.n_users, self.n_items)

    def exclusion_matrix(self, partition: str) -> sp.csr_matrix:
        if partition in {"validation", "valid"}:
            return self.train_matrix
        if partition == "test":
            combined = self.train_matrix + self.heldout_matrix("validation")
            combined.data[:] = 1
            return canonical_csr(combined)
        raise ValueError("partition must be validation or test")


def _data_locations(config: Mapping[str, Any]) -> tuple[Path, Path, Path]:
    raw_dir = resolve_path(config, "data_root") / str(config["dataset"]["directory"])
    train_path = raw_dir / str(config["data"]["train_file"])
    heldout_path = raw_dir / str(config["data"]["heldout_file"])
    return raw_dir, train_path, heldout_path


def prepare_dataset(config: Mapping[str, Any], force: bool = False) -> PreparedSplit:
    raw_dir, train_path, heldout_path = _data_locations(config)
    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {raw_dir}. Copy the raw train/test files first."
        )
    return prepare_fixed_split(
        train_path=train_path,
        heldout_path=heldout_path,
        prepared_dir=raw_dir / str(config["data"]["prepared_subdir"]),
        split_seed=int(config["data"]["split_seed"]),
        validation_fraction=float(config["data"]["validation_fraction"]),
        force=force,
    )


def load_dataset(config: Mapping[str, Any], prepare: bool = True) -> DatasetBundle:
    raw_dir, train_path, heldout_path = _data_locations(config)
    prepared = prepare_dataset(config) if prepare else _load_prepared(config)
    train = read_interactions(train_path)
    raw_heldout = read_interactions(heldout_path)
    inferred_users, inferred_items = infer_shape(train, raw_heldout)
    n_users = max(inferred_users, int(config["dataset"].get("expected_users", 0)))
    n_items = max(inferred_items, int(config["dataset"].get("expected_items", 0)))
    train_matrix = interactions_to_csr(train, n_users, n_items)
    train_matrix.data.setflags(write=False)
    train_matrix.indices.setflags(write=False)
    train_matrix.indptr.setflags(write=False)
    return DatasetBundle(
        dataset=str(config["dataset"]["name"]),
        n_users=n_users,
        n_items=n_items,
        train_matrix=train_matrix,
        train_pos=_freeze_interactions(train),
        validation_pos=_freeze_interactions(prepared.validation),
        test_pos=_freeze_interactions(prepared.test),
        train_graph_hash=csr_sha256(train_matrix),
        split_hash=prepared.split_hash,
        split_manifest_path=prepared.manifest_path,
        raw_directory=raw_dir,
    )


def _load_prepared(config: Mapping[str, Any]) -> PreparedSplit:
    raw_dir, train_path, heldout_path = _data_locations(config)
    prepared_dir = raw_dir / str(config["data"]["prepared_subdir"])
    return prepare_fixed_split(
        train_path,
        heldout_path,
        prepared_dir,
        int(config["data"]["split_seed"]),
        float(config["data"]["validation_fraction"]),
        force=False,
    )


def _overlap_count(left: sp.spmatrix, right: sp.spmatrix) -> int:
    return int(left.multiply(right).count_nonzero())


def audit_bundle(bundle: DatasetBundle, config: Mapping[str, Any]) -> dict[str, Any]:
    validation = bundle.heldout_matrix("validation")
    test = bundle.heldout_matrix("test")
    raw_heldout = read_interactions(
        bundle.raw_directory / str(config["data"]["heldout_file"])
    )
    train_validation_overlap = _overlap_count(bundle.train_matrix, validation)
    train_test_overlap = _overlap_count(bundle.train_matrix, test)
    validation_test_overlap = _overlap_count(validation, test)
    expected_edges = int(config["dataset"]["expected_train_edges"])
    expected_users = int(config["dataset"].get("expected_users", bundle.n_users))
    expected_items = int(config["dataset"].get("expected_items", bundle.n_items))
    all_heldout_users_retained = set(raw_heldout) == set(bundle.test_pos)
    split_preserves_heldout_edges = all(
        set(np.asarray(raw_items, dtype=np.int64).tolist())
        == (
            set(np.asarray(bundle.validation_pos.get(user, ()), dtype=np.int64).tolist())
            | set(np.asarray(bundle.test_pos.get(user, ()), dtype=np.int64).tolist())
        )
        for user, raw_items in raw_heldout.items()
    )
    checks = {
        "expected_train_edge_count": bundle.train_edge_count == expected_edges,
        "expected_shape": (bundle.n_users, bundle.n_items) == (expected_users, expected_items),
        "train_validation_disjoint": train_validation_overlap == 0,
        "train_test_disjoint": train_test_overlap == 0,
        "validation_test_disjoint": validation_test_overlap == 0,
        "test_users_nonempty": all(len(items) > 0 for items in bundle.test_pos.values()),
        "all_heldout_users_retained_in_test": all_heldout_users_retained,
        "split_preserves_all_heldout_edges": split_preserves_heldout_edges,
        "supervisor_is_train_only": bundle.supervisor_data().train_matrix is bundle.train_matrix,
    }
    return {
        "dataset": bundle.dataset,
        "n_users": bundle.n_users,
        "n_items": bundle.n_items,
        "train_edges": bundle.train_edge_count,
        "expected_train_edges": expected_edges,
        "validation_edges": int(validation.nnz),
        "test_edges": int(test.nnz),
        "supervisor_train_edges": int(bundle.supervisor_data().train_matrix.nnz),
        "train_validation_overlap": train_validation_overlap,
        "train_test_overlap": train_test_overlap,
        "validation_test_overlap": validation_test_overlap,
        "train_graph_hash": bundle.train_graph_hash,
        "split_hash": bundle.split_hash,
        "split_manifest": str(bundle.split_manifest_path),
        "checks": checks,
        "ok": all(checks.values()),
    }


def audit_dataset(config: Mapping[str, Any], strict: bool = True) -> dict[str, Any]:
    bundle = load_dataset(config, prepare=True)
    report = audit_bundle(bundle, config)
    if strict and not report["ok"]:
        failed = ", ".join(key for key, passed in report["checks"].items() if not passed)
        raise RuntimeError(f"Data audit failed for {bundle.dataset}: {failed}")
    return report
