"""Norm-matched semantic momentum injection into coarse centroids."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .types import InjectionPatch


def norm_matched_target(centroid: np.ndarray, semantic_vector: np.ndarray) -> np.ndarray:
    centroid = np.asarray(centroid, dtype=np.float64)
    semantic = np.asarray(semantic_vector, dtype=np.float64)
    if centroid.ndim != 1 or semantic.ndim != 1:
        raise ValueError("centroid and semantic vector must be one-dimensional")
    if semantic.size < centroid.size:
        raise ValueError(
            f"semantic vector has {semantic.size} dimensions; {centroid.size} are required"
        )
    sliced = semantic[: centroid.size]
    semantic_norm = float(np.linalg.norm(sliced))
    if not np.isfinite(semantic_norm) or semantic_norm <= 0.0:
        raise ValueError("MRL slice has zero or non-finite norm")
    return sliced / semantic_norm * float(np.linalg.norm(centroid))


def apply_smi(centroid: np.ndarray, semantic_vector: np.ndarray, alpha: float) -> np.ndarray:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    current = np.asarray(centroid)
    target = norm_matched_target(current, semantic_vector)
    return ((1.0 - alpha) * current + alpha * target).astype(current.dtype, copy=False)


def apply_injection_patches(codebook, patches: Iterable[InjectionPatch], alpha: float) -> list[dict]:
    """Atomically applies ready patches to a torch codebook at an epoch boundary."""

    import torch

    records: list[dict] = []
    with torch.no_grad():
        for patch in patches:
            centroid = codebook[patch.cluster_id]
            semantic = torch.as_tensor(
                patch.semantic_unit_vector,
                device=centroid.device,
                dtype=centroid.dtype,
            )
            if semantic.numel() < centroid.numel():
                raise ValueError("semantic vector is shorter than the centroid dimension")
            semantic = semantic[: centroid.numel()]
            target = semantic / semantic.norm().clamp_min(torch.finfo(centroid.dtype).eps)
            target = target * centroid.norm()
            before = centroid.detach().clone()
            centroid.mul_(1.0 - alpha).add_(target, alpha=alpha)
            cosine = torch.nn.functional.cosine_similarity(
                centroid.reshape(1, -1), target.reshape(1, -1)
            ).item()
            records.append(
                {
                    "cycle_id": patch.cycle_id,
                    "cluster_id": patch.cluster_id,
                    "trigger_epoch": patch.trigger_epoch,
                    "alpha": float(alpha),
                    "centroid_norm_before": float(before.norm().item()),
                    "centroid_norm_after": float(centroid.norm().item()),
                    "target_norm": float(target.norm().item()),
                    "prototype_cosine_after": float(cosine),
                    "label": patch.label,
                    "prompt_hash": patch.prompt_hash,
                }
            )
    return records
