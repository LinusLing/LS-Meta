"""Two-stage collaborative recommender used by LS-Meta."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .expanded_lightgcn import ExpandedLightGCN, scipy_or_tensor_to_sparse_coo
from .sparse_assignment import AssignmentStats, SparseAssignment

Stage = Literal["coarse", "fine"]


@dataclass
class EmbeddingState:
    ego_entity: Tensor
    entity: Tensor
    coarse: Tensor
    fine: Tensor
    num_users: int

    @property
    def users(self) -> Tensor:
        return self.entity[: self.num_users]

    @property
    def items(self) -> Tensor:
        return self.entity[self.num_users :]


def metis_primary_clusters(
    entity_adjacency: Any, num_clusters: int, *, seed: int
) -> Tensor:
    """Return a DGL METIS primary partition without importing DGL at package import."""
    try:
        import dgl
    except ImportError as exc:  # pragma: no cover - exercised on the GPU server
        raise RuntimeError(
            "METIS initialization requires the server's working DGL installation"
        ) from exc
    adjacency = scipy_or_tensor_to_sparse_coo(entity_adjacency).cpu()
    dgl.seed(int(seed))
    graph = dgl.graph(
        (adjacency.indices()[0], adjacency.indices()[1]),
        num_nodes=adjacency.shape[0],
    )
    return dgl.metis_partition_assignment(graph, k=int(num_clusters)).long().cpu()


class TwoStageRecommender(nn.Module):
    """Learn sparse meta-embeddings and rank items by dot product."""

    def __init__(
        self,
        *,
        num_users: int,
        num_items: int,
        entity_adjacency: Any,
        latent_dim: int = 128,
        num_coarse: int = 300,
        num_fine: int = 100,
        top_k_coarse: int = 2,
        top_k_fine: int = 4,
        num_layers: int = 3,
        refinement_gate: float = 0.2,
        soft_threshold: float = 1.0,
        seed: int = 2024,
    ) -> None:
        super().__init__()
        if num_users < 1 or num_items < 1:
            raise ValueError("num_users and num_items must be positive")
        if latent_dim < 1 or num_coarse < 1 or num_fine < 1:
            raise ValueError("latent and codebook dimensions must be positive")
        if not 0 <= refinement_gate <= 1:
            raise ValueError("refinement_gate must lie in [0, 1]")
        if soft_threshold < 0:
            raise ValueError("soft_threshold must be non-negative")
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.num_entities = self.num_users + self.num_items
        self.latent_dim = int(latent_dim)
        self.num_coarse = int(num_coarse)
        self.num_fine = int(num_fine)
        self.refinement_gate = float(refinement_gate)
        self.soft_threshold_value = float(soft_threshold)
        self.seed = int(seed)

        adjacency = scipy_or_tensor_to_sparse_coo(entity_adjacency)
        if adjacency.shape != (self.num_entities, self.num_entities):
            raise ValueError("entity adjacency shape disagrees with user/item counts")
        primary = metis_primary_clusters(adjacency, num_coarse, seed=seed)
        self.assignment1 = SparseAssignment.from_primary_clusters(
            primary, num_coarse, top_k_coarse, seed=seed, primary_weight=0.9
        )
        self.assignment2 = SparseAssignment.balanced(
            num_coarse,
            num_fine,
            top_k_fine,
            seed=seed + 17,
        )
        self.coarse_codebook = nn.Parameter(torch.empty(num_coarse, latent_dim))
        self.fine_codebook = nn.Parameter(torch.empty(num_fine, latent_dim))
        # Unit-scale centroids preserve nonzero fine codes under soft thresholding.
        nn.init.normal_(self.coarse_codebook, mean=0.0, std=1.0)
        nn.init.normal_(self.fine_codebook, mean=0.0, std=1.0)

        self.graph = ExpandedLightGCN(adjacency, num_layers=num_layers)
        self.register_buffer("_stage_id", torch.tensor(0, dtype=torch.uint8))
        self.register_buffer("fine_initialized", torch.tensor(False))
        self.configure_stage_trainability("coarse")

    @property
    def stage(self) -> Stage:
        return "fine" if int(self._stage_id.item()) == 1 else "coarse"

    @property
    def centroids(self) -> nn.Parameter:
        """Stable name used by the Supervisor controller."""
        return self.coarse_codebook

    def configure_stage_trainability(self, stage: Stage) -> None:
        if stage not in {"coarse", "fine"}:
            raise ValueError("stage must be coarse or fine")
        self._stage_id.fill_(1 if stage == "fine" else 0)
        if stage == "coarse":
            self.coarse_codebook.requires_grad_(True)
            self.fine_codebook.requires_grad_(False)
            self.assignment1.logits.requires_grad_(True)
            self.assignment2.logits.requires_grad_(False)
        else:
            self.coarse_codebook.requires_grad_(False)
            self.fine_codebook.requires_grad_(True)
            self.assignment1.logits.requires_grad_(False)
            self.assignment2.logits.requires_grad_(True)

    @staticmethod
    def _threshold(values: Tensor, threshold: float) -> Tensor:
        return values.sign() * F.relu(values.abs() - threshold)

    def initial_embeddings(self) -> tuple[Tensor, Tensor, Tensor]:
        fine = self._threshold(self.fine_codebook, self.soft_threshold_value)
        if self.stage == "fine":
            fine_component = self.assignment2.aggregate(fine)
            coarse = (
                (1.0 - self.refinement_gate) * self.coarse_codebook
                + self.refinement_gate * fine_component
            )
        else:
            coarse = self.coarse_codebook
        entity = self.assignment1.aggregate(coarse)
        return entity, coarse, fine

    def forward_embeddings(self) -> EmbeddingState:
        ego_entity, coarse, fine = self.initial_embeddings()
        entity_out, coarse_out, fine_out = self.graph(
            ego_entity,
            coarse,
            fine,
            self.assignment1,
            self.assignment2,
            use_fine=self.stage == "fine",
        )
        return EmbeddingState(
            ego_entity=ego_entity,
            entity=entity_out,
            coarse=coarse_out,
            fine=fine_out,
            num_users=self.num_users,
        )

    def score_pairs(self, users: Tensor, items: Tensor) -> Tensor:
        state = self.forward_embeddings()
        user_vectors = state.users[users]
        item_vectors = state.items[items]
        return (user_vectors * item_vectors).sum(dim=-1)

    def forward(self, users: Tensor, items: Tensor) -> Tensor:
        return self.score_pairs(users, items)

    def bpr_loss(
        self,
        users: Tensor,
        positive_items: Tensor,
        negative_items: Tensor,
        *,
        l2: float = 5e-4,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Return BPR objective for one or many negatives per positive."""
        if negative_items.ndim == 1:
            negative_items = negative_items.unsqueeze(1)
        if users.ndim != 1 or positive_items.shape != users.shape:
            raise ValueError("users and positive_items must be one-dimensional peers")
        if negative_items.shape[0] != users.shape[0]:
            raise ValueError("negative_items batch dimension does not match users")
        state = self.forward_embeddings()
        user_vectors = state.users[users]
        positive_vectors = state.items[positive_items]
        negative_vectors = state.items[negative_items]
        positive_scores = (user_vectors * positive_vectors).sum(dim=-1, keepdim=True)
        negative_scores = (user_vectors.unsqueeze(1) * negative_vectors).sum(dim=-1)
        ranking_loss = F.softplus(negative_scores - positive_scores).mean()

        ego_users = state.ego_entity[users]
        ego_positive = state.ego_entity[self.num_users + positive_items]
        ego_negative = state.ego_entity[self.num_users + negative_items]
        regularization = (
            ego_users.square().sum()
            + ego_positive.square().sum()
            + ego_negative.square().sum()
        ) / max(1, users.shape[0])
        regularization = regularization * float(l2)
        total = ranking_loss + regularization
        return total, {
            "ranking_loss": ranking_loss.detach(),
            "regularization_loss": regularization.detach(),
            "positive_score": positive_scores.detach().mean(),
            "negative_score": negative_scores.detach().mean(),
        }

    @torch.no_grad()
    def initialize_fine_from_sparse_pca(self, *, random_state: int | None = None) -> None:
        """Initialize the fine codebook and its top-4 support before fine training."""
        try:
            from sklearn.decomposition import SparsePCA
        except ImportError as exc:  # pragma: no cover - server dependency preflight
            raise RuntimeError("fine initialization requires scikit-learn") from exc
        random_state = self.seed if random_state is None else int(random_state)
        coarse = self.coarse_codebook.detach().float().cpu().numpy()
        components = min(self.num_fine, coarse.shape[0], coarse.shape[1])
        estimator = SparsePCA(
            n_components=components,
            alpha=1.0,
            random_state=random_state,
        )
        estimator.fit(coarse)
        learned = torch.as_tensor(estimator.components_, dtype=self.fine_codebook.dtype)
        # SparsePCA atoms are normalized by sklearn.  Match their norm to the
        # coarse codebook so threshold=1 has the intended non-trivial support.
        target_norm = self.coarse_codebook.detach().float().norm(dim=1).median().cpu()
        learned = F.normalize(learned, dim=1) * target_norm
        initialized = torch.zeros_like(self.fine_codebook, device="cpu")
        initialized[:components].copy_(learned)
        if components < self.num_fine:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(random_state + 101)
            scale = float(learned.std().item()) if learned.numel() else 0.01
            initialized[components:].normal_(0.0, max(scale, 1e-3), generator=generator)
        self.fine_codebook.copy_(initialized.to(self.fine_codebook.device))
        self.assignment2.refresh_from_pseudoinverse(
            self.coarse_codebook.detach(),
            self.fine_codebook.detach(),
            preserve_overlapping_logits=False,
        )
        self.fine_initialized.fill_(True)

    def transition_to_fine(self, *, random_state: int | None = None) -> None:
        if not bool(self.fine_initialized.item()):
            self.initialize_fine_from_sparse_pca(random_state=random_state)
        self.configure_stage_trainability("fine")

    @torch.no_grad()
    def refresh_assignments(
        self, *, chunk_size: int = 16384
    ) -> dict[str, AssignmentStats]:
        """Refresh only the support associated with the active training stage."""
        state = self.forward_embeddings()
        stats: dict[str, AssignmentStats] = {}
        if self.stage == "coarse":
            stats["s1"] = self.assignment1.refresh_from_pseudoinverse(
                state.entity.detach(),
                state.coarse.detach(),
                chunk_size=chunk_size,
            )
        else:
            stats["s2"] = self.assignment2.refresh_from_pseudoinverse(
                state.coarse.detach(),
                state.fine.detach(),
                chunk_size=chunk_size,
            )
        return stats

    def primary_user_clusters(self) -> Tensor:
        return self.assignment1.primary_clusters()[: self.num_users]
