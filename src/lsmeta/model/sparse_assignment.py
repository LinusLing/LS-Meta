"""Trainable fixed-cardinality sparse assignment matrices.

The discrete support is stored separately from the trainable logits.  This
keeps forward passes differentiable without materialising an ``N x K`` dense
matrix, while still allowing a pseudoinverse refresh at epoch boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class AssignmentStats:
    rows: int
    codes: int
    top_k: int
    entropy_mean: float
    weight_min: float
    weight_max: float
    changed_rows: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "codes": self.codes,
            "top_k": self.top_k,
            "entropy_mean": self.entropy_mean,
            "weight_min": self.weight_min,
            "weight_max": self.weight_max,
            "changed_rows": self.changed_rows,
        }


class SparseAssignment(nn.Module):
    """A row-stochastic top-k assignment with trainable non-zero weights.

    Parameters
    ----------
    support_indices:
        Integer tensor of shape ``[num_rows, top_k]``.  Every row must contain
        distinct code indices.
    num_codes:
        Number of columns in the conceptual sparse matrix.
    initial_logits:
        Optional logits with the same shape as ``support_indices``.  Equal
        logits give a uniform assignment.
    """

    def __init__(
        self,
        support_indices: Tensor,
        num_codes: int,
        initial_logits: Tensor | None = None,
        *,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        support_indices = torch.as_tensor(support_indices, dtype=torch.long)
        if support_indices.ndim != 2 or support_indices.shape[1] < 1:
            raise ValueError("support_indices must have shape [rows, top_k]")
        if num_codes < support_indices.shape[1]:
            raise ValueError("num_codes must be at least top_k")
        if support_indices.numel() and (
            support_indices.min().item() < 0
            or support_indices.max().item() >= num_codes
        ):
            raise ValueError("assignment support index is out of range")
        sorted_support = support_indices.sort(dim=1).values
        if sorted_support.shape[1] > 1 and torch.any(
            sorted_support[:, 1:] == sorted_support[:, :-1]
        ):
            raise ValueError("each assignment row must contain distinct codes")
        if temperature <= 0:
            raise ValueError("temperature must be positive")

        if initial_logits is None:
            initial_logits = torch.zeros(
                support_indices.shape, dtype=torch.float32, device=support_indices.device
            )
        initial_logits = torch.as_tensor(
            initial_logits, dtype=torch.float32, device=support_indices.device
        )
        if initial_logits.shape != support_indices.shape:
            raise ValueError("initial_logits must match support_indices")

        self.num_codes = int(num_codes)
        self.temperature = float(temperature)
        self.register_buffer("support_indices", support_indices.clone())
        self.logits = nn.Parameter(initial_logits.clone())

    @property
    def num_rows(self) -> int:
        return int(self.support_indices.shape[0])

    @property
    def top_k(self) -> int:
        return int(self.support_indices.shape[1])

    @property
    def weights(self) -> Tensor:
        return torch.softmax(self.logits / self.temperature, dim=1)

    @classmethod
    def balanced(
        cls,
        num_rows: int,
        num_codes: int,
        top_k: int,
        *,
        seed: int,
    ) -> "SparseAssignment":
        """Create a deterministic balanced primary support plus random extras."""
        if num_rows < 0 or num_codes < top_k or top_k < 1:
            raise ValueError("invalid balanced assignment dimensions")
        primary = torch.arange(num_rows, dtype=torch.long) % num_codes
        support = torch.empty((num_rows, top_k), dtype=torch.long)
        support[:, 0] = primary
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        for row in range(num_rows):
            if top_k == 1:
                continue
            candidates = torch.cat(
                (torch.arange(primary[row]), torch.arange(primary[row] + 1, num_codes))
            )
            permutation = torch.randperm(num_codes - 1, generator=generator)
            support[row, 1:] = candidates[permutation[: top_k - 1]]
        return cls(support, num_codes)

    @classmethod
    def from_primary_clusters(
        cls,
        primary: Tensor,
        num_codes: int,
        top_k: int,
        *,
        seed: int,
        primary_weight: float = 0.5,
    ) -> "SparseAssignment":
        """Create top-k supports while retaining an externally computed primary cluster."""
        primary = torch.as_tensor(primary, dtype=torch.long).flatten().cpu()
        if primary.numel() and (primary.min() < 0 or primary.max() >= num_codes):
            raise ValueError("primary cluster is out of range")
        if not 0 < primary_weight <= 1:
            raise ValueError("primary_weight must lie in (0, 1]")
        assignment = cls.balanced(
            len(primary), num_codes, top_k, seed=seed
        )
        assignment.support_indices[:, 0].copy_(primary)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) + 1)
        for row, code in enumerate(primary.tolist()):
            if top_k == 1:
                continue
            candidates = torch.cat((torch.arange(code), torch.arange(code + 1, num_codes)))
            permutation = torch.randperm(num_codes - 1, generator=generator)
            assignment.support_indices[row, 1:] = candidates[permutation[: top_k - 1]]
        if top_k == 1:
            probabilities = torch.ones_like(assignment.logits)
        else:
            remainder = (1.0 - primary_weight) / (top_k - 1)
            probabilities = torch.full_like(assignment.logits, remainder)
            probabilities[:, 0] = primary_weight
        assignment.logits.data.copy_(probabilities.clamp_min(1e-12).log())
        return assignment

    def aggregate(self, codebook: Tensor) -> Tensor:
        """Compute ``S @ codebook`` without constructing ``S``."""
        if codebook.ndim != 2 or codebook.shape[0] != self.num_codes:
            raise ValueError("codebook shape is incompatible with assignment")
        selected = codebook[self.support_indices]
        return (selected * self.weights.unsqueeze(-1)).sum(dim=1)

    def transpose_aggregate(self, row_values: Tensor) -> Tensor:
        """Compute ``S.T @ row_values`` using differentiable scatter-add."""
        if row_values.ndim != 2 or row_values.shape[0] != self.num_rows:
            raise ValueError("row_values shape is incompatible with assignment")
        output = row_values.new_zeros((self.num_codes, row_values.shape[1]))
        contribution = row_values.unsqueeze(1) * self.weights.unsqueeze(-1)
        output.index_add_(
            0,
            self.support_indices.reshape(-1),
            contribution.reshape(-1, row_values.shape[1]),
        )
        return output

    def column_sums(self) -> Tensor:
        result = self.weights.new_zeros(self.num_codes)
        result.index_add_(0, self.support_indices.reshape(-1), self.weights.reshape(-1))
        return result

    def primary_clusters(self) -> Tensor:
        """Return one cluster per row; ties resolve to the smaller cluster ID."""
        weights = self.weights
        maximum = weights.max(dim=1, keepdim=True).values
        sentinel = torch.full_like(self.support_indices, self.num_codes)
        candidates = torch.where(weights == maximum, self.support_indices, sentinel)
        return candidates.min(dim=1).values

    def as_sparse_coo(self) -> Tensor:
        rows = torch.arange(self.num_rows, device=self.support_indices.device)
        rows = rows.unsqueeze(1).expand_as(self.support_indices)
        indices = torch.stack((rows.reshape(-1), self.support_indices.reshape(-1)))
        return torch.sparse_coo_tensor(
            indices,
            self.weights.reshape(-1),
            (self.num_rows, self.num_codes),
            device=self.logits.device,
        ).coalesce()

    def dense(self) -> Tensor:
        return self.as_sparse_coo().to_dense()

    @staticmethod
    def _stable_topk(scores: Tensor, k: int) -> Tensor:
        try:
            order = torch.argsort(scores, dim=1, descending=True, stable=True)
        except TypeError:  # pragma: no cover - compatibility with old server PyTorch
            epsilon = torch.finfo(scores.dtype).eps
            preference = torch.arange(
                scores.shape[1], device=scores.device, dtype=scores.dtype
            )
            order = torch.argsort(
                scores - epsilon * preference.unsqueeze(0), dim=1, descending=True
            )
        return order[:, :k]

    @torch.no_grad()
    def _install_refreshed_support(
        self,
        new_support: Tensor,
        selected_magnitudes: Tensor,
        *,
        preserve_overlapping_logits: bool = True,
    ) -> AssignmentStats:
        new_support = new_support.to(self.support_indices.device)
        selected = selected_magnitudes.to(self.logits.device).clamp_min(1e-12)
        if new_support.shape != self.support_indices.shape or selected.shape != self.logits.shape:
            raise ValueError("refreshed support and magnitudes must match the assignment shape")
        old_support = self.support_indices.clone()
        old_logits = self.logits.detach().clone()
        selected = selected / selected.sum(dim=1, keepdim=True)
        new_logits = selected.log()

        if preserve_overlapping_logits:
            matches = new_support.unsqueeze(2) == old_support.unsqueeze(1)
            has_match = matches.any(dim=2)
            old_positions = matches.to(torch.int64).argmax(dim=2)
            retained = old_logits.gather(1, old_positions)
            new_logits = torch.where(has_match, retained, new_logits)

        self.support_indices.copy_(new_support)
        self.logits.copy_(new_logits)
        changed_rows = int(torch.any(new_support != old_support, dim=1).sum().item())
        return self.stats(changed_rows=changed_rows)

    @torch.no_grad()
    def refresh_from_scores(
        self,
        scores: Tensor,
        *,
        preserve_overlapping_logits: bool = True,
    ) -> AssignmentStats:
        """Refresh discrete support from reconstruction coefficients.

        Selection uses coefficient magnitude. Existing logits are preserved for
        support entries that survive the refresh; newly selected entries start
        from normalized coefficient magnitudes.
        """
        if scores.shape != (self.num_rows, self.num_codes):
            raise ValueError("scores must have shape [num_rows, num_codes]")
        magnitudes = scores.detach().abs().to(self.logits.device)
        new_support = self._stable_topk(magnitudes, self.top_k)
        selected = magnitudes.gather(1, new_support)
        return self._install_refreshed_support(
            new_support,
            selected,
            preserve_overlapping_logits=preserve_overlapping_logits,
        )

    @torch.no_grad()
    def refresh_from_pseudoinverse(
        self,
        row_embeddings: Tensor,
        codebook: Tensor,
        *,
        chunk_size: int = 16384,
        rcond: float | None = None,
        preserve_overlapping_logits: bool = True,
    ) -> AssignmentStats:
        """Refresh support using coefficients ``E @ pinv(C)`` in row chunks."""
        if row_embeddings.shape != (self.num_rows, codebook.shape[1]):
            raise ValueError("row_embeddings and codebook dimensions do not match")
        if codebook.shape[0] != self.num_codes:
            raise ValueError("codebook row count does not match num_codes")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if rcond is None:
            inverse = torch.linalg.pinv(codebook.float())
        else:
            inverse = torch.linalg.pinv(codebook.float(), rcond=rcond)
        support_chunks = []
        magnitude_chunks = []
        for start in range(0, self.num_rows, chunk_size):
            rows = row_embeddings[start : start + chunk_size].float()
            magnitudes = (rows @ inverse).abs()
            support = self._stable_topk(magnitudes, self.top_k)
            support_chunks.append(support)
            magnitude_chunks.append(magnitudes.gather(1, support))
        return self._install_refreshed_support(
            torch.cat(support_chunks, dim=0),
            torch.cat(magnitude_chunks, dim=0),
            preserve_overlapping_logits=preserve_overlapping_logits,
        )

    def stats(self, *, changed_rows: int = 0) -> AssignmentStats:
        with torch.no_grad():
            weights = self.weights
            entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=1)
            return AssignmentStats(
                rows=self.num_rows,
                codes=self.num_codes,
                top_k=self.top_k,
                entropy_mean=float(entropy.mean().item()) if self.num_rows else 0.0,
                weight_min=float(weights.min().item()) if weights.numel() else 0.0,
                weight_max=float(weights.max().item()) if weights.numel() else 0.0,
                changed_rows=int(changed_rows),
            )

    def validate(self, *, atol: float = 1e-6) -> None:
        if self.support_indices.shape != self.logits.shape:
            raise AssertionError("support/logit shape mismatch")
        sorted_support = self.support_indices.sort(dim=1).values
        if self.top_k > 1 and torch.any(sorted_support[:, 1:] == sorted_support[:, :-1]):
            raise AssertionError("duplicate support entry")
        expected = torch.ones(self.num_rows, device=self.logits.device)
        if not torch.allclose(self.weights.sum(dim=1), expected, atol=atol, rtol=0):
            raise AssertionError("assignment rows do not sum to one")
