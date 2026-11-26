"""Differentiable expanded LightGCN propagation.

Each forward pass gathers and scatters assignment edges so gradients reach
the weights of the active codebook.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from .sparse_assignment import SparseAssignment


def scipy_or_tensor_to_sparse_coo(adjacency: Any) -> Tensor:
    """Convert a square SciPy or torch adjacency to coalesced float COO."""
    if isinstance(adjacency, Tensor):
        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError("entity adjacency must be square")
        if adjacency.layout == torch.strided:
            indices = adjacency.nonzero(as_tuple=False).t()
            values = adjacency[indices[0], indices[1]].float()
            return torch.sparse_coo_tensor(
                indices, values, adjacency.shape, device=adjacency.device
            ).coalesce()
        if adjacency.layout == torch.sparse_coo:
            return adjacency.float().coalesce()
        return adjacency.to_sparse_coo().float().coalesce()

    if not hasattr(adjacency, "tocoo"):
        raise TypeError("adjacency must be a torch tensor or SciPy sparse matrix")
    coo = adjacency.tocoo(copy=False)
    if coo.shape[0] != coo.shape[1]:
        raise ValueError("entity adjacency must be square")
    # Dataset CSR buffers are intentionally read-only. ``torch.tensor`` makes
    # an owned copy and avoids exposing a non-writable NumPy view to PyTorch.
    row = torch.tensor(coo.row, dtype=torch.long)
    col = torch.tensor(coo.col, dtype=torch.long)
    values = torch.tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(
        torch.stack((row, col)), values, coo.shape
    ).coalesce()


def user_item_to_entity_adjacency(train_matrix: Any) -> Tensor:
    """Build the raw symmetric entity adjacency from a train-only CSR matrix."""
    if not hasattr(train_matrix, "tocoo"):
        raise TypeError("train_matrix must be a SciPy sparse matrix")
    coo = train_matrix.tocoo(copy=False)
    num_users, num_items = coo.shape
    users = torch.tensor(coo.row, dtype=torch.long)
    items = torch.tensor(coo.col, dtype=torch.long) + num_users
    values = torch.tensor(coo.data, dtype=torch.float32)
    indices = torch.cat(
        (torch.stack((users, items)), torch.stack((items, users))), dim=1
    )
    return torch.sparse_coo_tensor(
        indices,
        torch.cat((values, values)),
        (num_users + num_items, num_users + num_items),
    ).coalesce()


class ExpandedLightGCN(nn.Module):
    """LightGCN over entity, coarse-code, and fine-code node partitions."""

    def __init__(self, entity_adjacency: Any, num_layers: int) -> None:
        super().__init__()
        if num_layers < 0:
            raise ValueError("num_layers must be non-negative")
        adjacency = scipy_or_tensor_to_sparse_coo(entity_adjacency)
        self.num_entities = int(adjacency.shape[0])
        self.num_layers = int(num_layers)
        # The graph is derived from the hash-checked train cache and should not
        # bloat every model checkpoint.  Pipeline reconstruction supplies it
        # before state_dict loading.
        self.register_buffer(
            "base_indices", adjacency.indices().clone(), persistent=False
        )
        self.register_buffer(
            "base_values", adjacency.values().float().clone(), persistent=False
        )
        degree = torch.zeros(self.num_entities, dtype=torch.float32)
        degree.index_add_(0, adjacency.indices()[0], adjacency.values().float())
        self.register_buffer("base_degree", degree, persistent=False)

    @staticmethod
    def _assignment_messages(
        left_features: Tensor,
        right_features: Tensor,
        assignment: SparseAssignment,
        left_inverse_sqrt_degree: Tensor,
        right_inverse_sqrt_degree: Tensor,
    ) -> tuple[Tensor, Tensor]:
        support = assignment.support_indices
        weights = assignment.weights
        normalized_weights = (
            weights
            * left_inverse_sqrt_degree.unsqueeze(1)
            * right_inverse_sqrt_degree[support]
        )
        message_to_left = (
            right_features[support] * normalized_weights.unsqueeze(-1)
        ).sum(dim=1)
        message_to_right = right_features.new_zeros(right_features.shape)
        contributions = (
            left_features.unsqueeze(1) * normalized_weights.unsqueeze(-1)
        )
        message_to_right.index_add_(
            0,
            support.reshape(-1),
            contributions.reshape(-1, left_features.shape[1]),
        )
        return message_to_left, message_to_right

    def _base_messages(
        self, entity_features: Tensor, inverse_sqrt_degree: Tensor
    ) -> Tensor:
        # Compute D^{-1/2} A D^{-1/2} X without putting a differentiable
        # normalization into sparse COO values.  Some PyTorch versions
        # materialize an N x N gradient for differentiable sparse values;
        # Gowalla would require 70,839^2 float32 entries (18.70 GiB).
        # Moving the diagonal factors around the fixed sparse multiplication is
        # algebraically identical and preserves gradients through both the
        # entity features and assignment-dependent degrees.
        degree = inverse_sqrt_degree.unsqueeze(-1)
        column_scaled = entity_features * degree
        adjacency = torch.sparse_coo_tensor(
            self.base_indices,
            self.base_values,
            (self.num_entities, self.num_entities),
            device=entity_features.device,
        ).coalesce()
        propagated = torch.sparse.mm(adjacency, column_scaled)
        return propagated * degree

    def forward(
        self,
        entity_features: Tensor,
        coarse_features: Tensor,
        fine_features: Tensor,
        assignment1: SparseAssignment,
        assignment2: SparseAssignment,
        *,
        use_fine: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if entity_features.shape[0] != self.num_entities:
            raise ValueError("entity feature count does not match adjacency")
        if assignment1.num_rows != self.num_entities:
            raise ValueError("S1 row count does not match entity count")
        if assignment1.num_codes != coarse_features.shape[0]:
            raise ValueError("S1 column count does not match coarse codebook")
        if assignment2.num_rows != coarse_features.shape[0]:
            raise ValueError("S2 row count does not match coarse codebook")
        if assignment2.num_codes != fine_features.shape[0]:
            raise ValueError("S2 column count does not match fine codebook")
        if not (
            entity_features.shape[1]
            == coarse_features.shape[1]
            == fine_features.shape[1]
        ):
            raise ValueError("all node partitions must share latent dimension")

        entity_degree = self.base_degree + assignment1.weights.sum(dim=1)
        coarse_degree = assignment1.column_sums()
        if use_fine:
            coarse_degree = coarse_degree + assignment2.weights.sum(dim=1)
            fine_degree = assignment2.column_sums()
        else:
            fine_degree = fine_features.new_zeros(fine_features.shape[0])

        entity_inverse = entity_degree.clamp_min(1e-12).rsqrt()
        coarse_inverse = coarse_degree.clamp_min(1e-12).rsqrt()
        fine_inverse = fine_degree.clamp_min(1e-12).rsqrt()

        current_entity = entity_features
        current_coarse = coarse_features
        current_fine = fine_features
        sum_entity = current_entity
        sum_coarse = current_coarse
        sum_fine = current_fine

        for _ in range(self.num_layers):
            next_entity = self._base_messages(current_entity, entity_inverse)
            from_coarse, from_entity = self._assignment_messages(
                current_entity,
                current_coarse,
                assignment1,
                entity_inverse,
                coarse_inverse,
            )
            next_entity = next_entity + from_coarse
            next_coarse = from_entity
            if use_fine:
                from_fine, from_coarse_to_fine = self._assignment_messages(
                    current_coarse,
                    current_fine,
                    assignment2,
                    coarse_inverse,
                    fine_inverse,
                )
                next_coarse = next_coarse + from_fine
                next_fine = from_coarse_to_fine
            else:
                next_fine = torch.zeros_like(current_fine)

            current_entity, current_coarse, current_fine = (
                next_entity,
                next_coarse,
                next_fine,
            )
            sum_entity = sum_entity + current_entity
            sum_coarse = sum_coarse + current_coarse
            sum_fine = sum_fine + current_fine

        divisor = float(self.num_layers + 1)
        return sum_entity / divisor, sum_coarse / divisor, sum_fine / divisor
