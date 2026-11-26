from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lsmeta.config import write_json
from lsmeta.reproducibility import derive_seed

from .io import (
    Interactions,
    file_sha256,
    interaction_count,
    interactions_sha256,
    read_interactions,
    write_interactions,
)


@dataclass(frozen=True)
class PreparedSplit:
    validation: Interactions
    test: Interactions
    split_hash: str
    manifest: dict
    manifest_path: Path


def split_heldout(
    heldout: Interactions,
    split_seed: int = 2024,
    validation_fraction: float = 1.0 / 3.0,
) -> tuple[Interactions, Interactions]:
    if split_seed != 2024:
        raise ValueError("The benchmark split uses split_seed=2024")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must lie strictly between zero and one")

    validation: Interactions = {}
    test: Interactions = {}
    for user, raw_items in sorted(heldout.items()):
        items = np.unique(np.asarray(raw_items, dtype=np.int64))
        if len(items) == 1:
            test[user] = items
            continue
        validation_size = min(len(items) - 1, max(1, math.ceil(validation_fraction * len(items))))
        user_rng = np.random.default_rng(derive_seed(split_seed, f"heldout-user:{user}"))
        order = user_rng.permutation(len(items))
        validation[user] = np.sort(items[order[:validation_size]])
        test[user] = np.sort(items[order[validation_size:]])
    return validation, test


def compute_split_hash(
    source_train_hash: str,
    source_heldout_hash: str,
    validation: Interactions,
    test: Interactions,
    split_seed: int,
) -> str:
    digest = hashlib.sha256(b"lsmeta-heldout-split-v1\0")
    digest.update(source_train_hash.encode("ascii"))
    digest.update(source_heldout_hash.encode("ascii"))
    digest.update(str(split_seed).encode("ascii"))
    digest.update(interactions_sha256(validation).encode("ascii"))
    digest.update(interactions_sha256(test).encode("ascii"))
    return digest.hexdigest()


def prepare_fixed_split(
    train_path: Path,
    heldout_path: Path,
    prepared_dir: Path,
    split_seed: int = 2024,
    validation_fraction: float = 1.0 / 3.0,
    force: bool = False,
) -> PreparedSplit:
    validation_path = prepared_dir / "validation.txt"
    test_path = prepared_dir / "test.txt"
    manifest_path = prepared_dir / "split_manifest.json"
    train_source_hash = file_sha256(train_path)
    heldout_source_hash = file_sha256(heldout_path)

    if not force and manifest_path.is_file() and validation_path.is_file() and test_path.is_file():
        import json

        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        sources_match = (
            manifest.get("source_train_sha256") == train_source_hash
            and manifest.get("source_heldout_sha256") == heldout_source_hash
            and int(manifest.get("split_seed", -1)) == split_seed
            and float(manifest.get("validation_fraction", -1.0)) == validation_fraction
        )
        if sources_match:
            validation = read_interactions(validation_path)
            test = read_interactions(test_path)
            split_hash = compute_split_hash(
                train_source_hash, heldout_source_hash, validation, test, split_seed
            )
            if split_hash == manifest.get("split_hash"):
                return PreparedSplit(validation, test, split_hash, manifest, manifest_path)

    heldout = read_interactions(heldout_path)
    validation, test = split_heldout(heldout, split_seed, validation_fraction)
    split_hash = compute_split_hash(
        train_source_hash, heldout_source_hash, validation, test, split_seed
    )
    prepared_dir.mkdir(parents=True, exist_ok=True)
    write_interactions(validation_path, validation)
    write_interactions(test_path, test)
    manifest = {
        "protocol": "fixed-heldout-v1",
        "split_seed": split_seed,
        "validation_fraction": validation_fraction,
        "source_train_sha256": train_source_hash,
        "source_heldout_sha256": heldout_source_hash,
        "validation_sha256": interactions_sha256(validation),
        "test_sha256": interactions_sha256(test),
        "validation_edges": interaction_count(validation),
        "test_edges": interaction_count(test),
        "single_item_users_kept_in_test": sum(len(items) == 1 for items in heldout.values()),
        "split_hash": split_hash,
    }
    write_json(manifest_path, manifest)
    return PreparedSplit(validation, test, split_hash, manifest, manifest_path)
