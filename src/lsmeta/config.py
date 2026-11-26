from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping


DATASET_ALIASES = {
    "gowalla": "gowalla",
    "yelp": "yelp2020",
    "yelp2020": "yelp2020",
    "amazon": "amazon-book",
    "amazon_book": "amazon-book",
    "amazon-book": "amazon-book",
}

DATASET_CONFIG_FILES = {
    "gowalla": "gowalla.yaml",
    "yelp2020": "yelp2020.yaml",
    "amazon-book": "amazon_book.yaml",
}

def project_root() -> Path:
    """Return the standalone source root, independent of the current directory."""
    return Path(__file__).resolve().parents[2]


def normalize_dataset_name(name: str) -> str:
    key = name.strip().lower()
    try:
        return DATASET_ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(DATASET_CONFIG_FILES)
        raise ValueError(f"Unknown dataset {name!r}; expected one of: {supported}") from exc


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        text = handle.read()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                f"{path} uses extended YAML syntax, but PyYAML is not installed"
            ) from exc
        value = yaml.safe_load(text) or {}
    if not isinstance(value, dict):
        raise TypeError(f"Configuration root must be a mapping: {path}")
    return value


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def resolve_config(dataset: str) -> dict[str, Any]:
    dataset_name = normalize_dataset_name(dataset)
    config_dir = project_root() / "configs"
    resolved = _load_yaml(config_dir / "base.yaml")
    resolved = deep_merge(
        resolved, _load_yaml(config_dir / "datasets" / DATASET_CONFIG_FILES[dataset_name])
    )
    _validate_config(resolved)
    return resolved


def _validate_config(config: Mapping[str, Any]) -> None:
    model = config["model"]
    if int(model["coarse_top_k"]) > int(model["coarse_codebook_size"]):
        raise ValueError("coarse_top_k cannot exceed coarse_codebook_size")
    if int(model["fine_top_k"]) > int(model["fine_codebook_size"]):
        raise ValueError("fine_top_k cannot exceed fine_codebook_size")
    alpha = float(config["supervisor"]["alpha"])
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("supervisor.alpha must lie in [0, 1]")
    if int(config["data"]["split_seed"]) != 2024:
        raise ValueError("The benchmark split uses data.split_seed=2024")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_hash(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def resolve_path(config: Mapping[str, Any], key: str) -> Path:
    value = Path(str(config["paths"][key]))
    return value if value.is_absolute() else project_root() / value


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_yaml(path: Path, value: Mapping[str, Any]) -> None:
    # JSON is a strict YAML subset and remains readable without a PyYAML dependency.
    atomic_write_text(path, json.dumps(dict(value), indent=2, ensure_ascii=True) + "\n")


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
