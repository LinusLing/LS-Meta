"""Portable state-dict checkpoints with exact RNG restoration."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

SCHEMA_VERSION = 1


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, set):
        return sorted(value)
    if hasattr(value, "as_dict"):
        return value.as_dict()
    if hasattr(value, "__dict__"):
        return vars(value)
    raise TypeError(f"cannot hash config value of type {type(value).__name__}")


def config_digest(config: Mapping[str, Any] | Any) -> str:
    if not isinstance(config, Mapping):
        if hasattr(config, "model_dump"):
            config = config.model_dump()
        elif hasattr(config, "as_dict"):
            config = config.as_dict()
        else:
            config = vars(config)
    canonical = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=_json_default,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    stage: str,
    epoch: int,
    split_hash: str,
    config_hash: str,
    best_metric: float,
    best_epoch: int,
    scheduler: Any | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save state dictionaries; never pickle a live model object."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "stage": str(stage),
        "epoch": int(epoch),
        "split_hash": str(split_hash),
        "config_hash": str(config_hash),
        "best_metric": float(best_metric),
        "best_epoch": int(best_epoch),
        "rng_state": capture_rng_state(),
        "extra": dict(extra or {}),
    }
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    return destination


def _torch_load(path: Path, map_location: str | torch.device | None) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # pragma: no cover - older server PyTorch
        return torch.load(path, map_location=map_location)


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    expected_split_hash: str | None = None,
    expected_config_hash: str | None = None,
    map_location: str | torch.device | None = None,
    restore_rng: bool = True,
    strict: bool = True,
) -> dict[str, Any]:
    checkpoint_path = Path(path)
    payload = _torch_load(checkpoint_path, map_location)
    if int(payload.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported checkpoint schema {payload.get('schema_version')}; "
            f"expected {SCHEMA_VERSION}"
        )
    if expected_split_hash is not None and payload["split_hash"] != expected_split_hash:
        raise ValueError("checkpoint split hash does not match current fixed split")
    if expected_config_hash is not None and payload["config_hash"] != expected_config_hash:
        raise ValueError("checkpoint config hash does not match current resolved config")
    model.load_state_dict(payload["model_state"], strict=strict)
    if hasattr(model, "configure_stage_trainability"):
        model.configure_stage_trainability(payload["stage"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None and "scheduler_state" in payload:
        scheduler.load_state_dict(payload["scheduler_state"])
    if restore_rng:
        restore_rng_state(payload["rng_state"])
    return payload


def checkpoint_size_bytes(path: str | Path) -> int:
    return Path(path).stat().st_size
