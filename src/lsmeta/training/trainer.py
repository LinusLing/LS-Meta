"""Two-stage LS-Meta training with synchronous centroid updates."""

from __future__ import annotations

import json
import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from lsmeta.data.negative_sampler import NegativeSampler
from lsmeta.model import TwoStageRecommender
from lsmeta.supervisor import SupervisorSnapshot, SyncSupervisor, apply_injection_patches

from .checkpoint import load_checkpoint, save_checkpoint
from .evaluator import RankingResult, evaluate_test, evaluate_validation


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
    digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "as_dict"):
        return value.as_dict()
    return str(value)


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(dict(record), sort_keys=True, default=_json_default) + "\n")
        handle.flush()


@dataclass(frozen=True)
class StageResult:
    stage: str
    best_epoch: int
    best_metric: float
    epochs_completed: int
    checkpoint: Path
    stopped_early: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "best_epoch": self.best_epoch,
            "best_metric": self.best_metric,
            "epochs_completed": self.epochs_completed,
            "checkpoint": str(self.checkpoint),
            "stopped_early": self.stopped_early,
        }


class LSMetaTrainer:
    def __init__(
        self,
        *,
        model: TwoStageRecommender,
        bundle: Any,
        config: Mapping[str, Any],
        seed: int,
        output_dir: str | Path,
        split_hash: str,
        config_hash: str,
        supervisor: SyncSupervisor,
    ) -> None:
        self.model = model
        self.bundle = bundle
        self.config = config
        self.seed = int(seed)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.split_hash = str(split_hash)
        self.config_hash = str(config_hash)
        self.supervisor = supervisor
        self.supervisor_patches_consumed = 0
        self.supervisor_last_intervention_epoch: int | None = None
        training = config["training"]
        evaluation = config["evaluation"]
        assignment = config["assignment"]
        self.batch_size = int(training["batch_size"])
        self.negative_size = int(training["negative_size"])
        self.learning_rate = float(training["learning_rate"])
        self.l2 = float(training["l2"])
        self.weight_decay = float(training.get("optimizer_weight_decay", 0.0))
        self.evaluate_every = int(training["evaluate_every"])
        self.patience = int(training["early_stop_patience"])
        self.early_stop_metric = str(training.get("early_stop_metric", "ndcg@5"))
        self.gradient_clip = float(training.get("gradient_clip", 0.0))
        self.cutoffs = tuple(int(value) for value in evaluation["cutoffs"])
        self.evaluation_batch_size = int(evaluation["user_batch_size"])
        self.refresh_interval = int(assignment.get("refresh_interval", 0))
        self.refresh_chunk_size = int(assignment.get("refresh_chunk_size", 16384))
        self.supervisor_interval = int(config["supervisor"].get("update_interval", 5))
        self.supervisor_alpha = float(config["supervisor"].get("alpha", 0.0))
        self.steps_per_epoch = max(
            1, math.ceil(int(bundle.train_matrix.nnz) / self.batch_size)
        )
        self.sampler = NegativeSampler(
            bundle.train_matrix,
            negative_size=self.negative_size,
            seed=self.seed,
        )
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.assignment_path = self.output_dir / "assignment_stats.jsonl"
        self.supervisor_path = self.output_dir / "supervisor_events.jsonl"
        self.optimizer: torch.optim.Optimizer | None = None

    def _new_optimizer(self) -> torch.optim.Optimizer:
        # Keep all parameters in stable groups so checkpoints remain loadable
        # across stage transitions; requires_grad controls actual updates.
        return torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

    def _reset_optimizer_parameter(self, parameter: nn.Parameter) -> None:
        if self.optimizer is not None:
            self.optimizer.state.pop(parameter, None)

    def _sampler_state(self) -> dict[str, Any]:
        return self.sampler.rng.bit_generator.state

    def _restore_sampler_state(self, value: Mapping[str, Any]) -> None:
        self.sampler.rng.bit_generator.state = dict(value)

    def _train_epoch(self, stage: str, epoch: int) -> dict[str, float]:
        assert self.optimizer is not None
        self.model.train()
        totals = {
            "loss": 0.0,
            "ranking_loss": 0.0,
            "regularization_loss": 0.0,
            "positive_score": 0.0,
            "negative_score": 0.0,
        }
        started = time.perf_counter()
        for _ in range(self.steps_per_epoch):
            users, positives, negatives = self.sampler.sample_batch(self.batch_size)
            device = self.model.coarse_codebook.device
            users_tensor = torch.as_tensor(users, dtype=torch.long, device=device)
            positives_tensor = torch.as_tensor(positives, dtype=torch.long, device=device)
            negatives_tensor = torch.as_tensor(negatives, dtype=torch.long, device=device)
            self.optimizer.zero_grad(set_to_none=True)
            loss, components = self.model.bpr_loss(
                users_tensor,
                positives_tensor,
                negatives_tensor,
                l2=self.l2,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite training loss at {stage} epoch {epoch}"
                )
            loss.backward()
            if self.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in self.model.parameters() if parameter.requires_grad],
                    self.gradient_clip,
                )
            self.optimizer.step()
            totals["loss"] += float(loss.detach().item())
            for name, value in components.items():
                totals[name] += float(value.item())
        elapsed = time.perf_counter() - started
        result = {name: value / self.steps_per_epoch for name, value in totals.items()}
        result["epoch_wall_seconds"] = elapsed
        result["steps"] = float(self.steps_per_epoch)
        if torch.cuda.is_available() and self.model.coarse_codebook.is_cuda:
            result["peak_gpu_memory_bytes"] = float(
                torch.cuda.max_memory_allocated(self.model.coarse_codebook.device)
            )
        return result

    def _refresh_assignment(self, stage: str, epoch: int) -> None:
        if self.refresh_interval < 1 or epoch % self.refresh_interval:
            return
        stats = self.model.refresh_assignments(chunk_size=self.refresh_chunk_size)
        for name, value in stats.items():
            parameter = (
                self.model.assignment1.logits
                if name == "s1"
                else self.model.assignment2.logits
            )
            self._reset_optimizer_parameter(parameter)
            append_jsonl(
                self.assignment_path,
                {"stage": stage, "epoch": epoch, "assignment": name, **value.as_dict()},
            )

    def _apply_ready_patches(self, epoch: int) -> None:
        patches = self.supervisor.drain_ready(current_epoch=epoch)
        if patches:
            records = apply_injection_patches(
                self.model.coarse_codebook, patches, self.supervisor_alpha
            )
            self._reset_optimizer_parameter(self.model.coarse_codebook)
            self.supervisor_patches_consumed += len(patches)
            self.supervisor_last_intervention_epoch = int(epoch)
            for record in records:
                append_jsonl(
                    self.supervisor_path,
                    {"event": "patch_applied", "applied_epoch": epoch, **record},
                )
        for event in self.supervisor.pop_events():
            append_jsonl(self.supervisor_path, event)

    def _submit_supervisor(self, epoch: int) -> None:
        if epoch % self.supervisor_interval:
            return
        primary = self.model.primary_user_clusters().detach().cpu().numpy()
        snapshot = SupervisorSnapshot(
            trigger_epoch=int(epoch),
            primary_cluster_ids=primary,
            train_graph_hash=self.bundle.train_graph_hash,
            codebook_version=int(epoch),
        )
        status = self.supervisor.maybe_submit(snapshot)
        append_jsonl(
            self.supervisor_path,
            {
                "event": "cycle_submission",
                "epoch": epoch,
                "submitted": status.submitted,
                "cycle_id": status.cycle_id,
                "reason": status.reason,
            },
        )
        for event in self.supervisor.pop_events():
            append_jsonl(self.supervisor_path, event)

    def _save(
        self,
        path: Path,
        *,
        stage: str,
        epoch: int,
        best_metric: float,
        best_epoch: int,
    ) -> None:
        assert self.optimizer is not None
        save_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            stage=stage,
            epoch=epoch,
            split_hash=self.split_hash,
            config_hash=self.config_hash,
            best_metric=best_metric,
            best_epoch=best_epoch,
            extra={
                "negative_sampler_state": self._sampler_state(),
                "supervisor_checkpoint": self.checkpoint_evidence(
                    stage=stage, epoch=epoch
                ),
            },
        )

    def checkpoint_evidence(self, *, stage: str, epoch: int) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "protocol_id": "lsmeta-sync-smi-v1",
            "stage": str(stage),
            "epoch": int(epoch),
            "patches_consumed_before_checkpoint": int(
                self.supervisor_patches_consumed
            ),
            "last_intervention_epoch": self.supervisor_last_intervention_epoch,
            "coarse_codebook_sha256": _tensor_sha256(self.model.coarse_codebook),
            "fine_codebook_sha256": _tensor_sha256(self.model.fine_codebook),
        }

    def _verify_restored_checkpoint(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        evidence = dict((payload.get("extra") or {}).get("supervisor_checkpoint") or {})
        if evidence.get("protocol_id") != "lsmeta-sync-smi-v1":
            raise ValueError("checkpoint Supervisor protocol does not match the run")
        if evidence.get("coarse_codebook_sha256") != _tensor_sha256(
            self.model.coarse_codebook
        ):
            raise ValueError("restored coarse codebook hash does not match checkpoint")
        if evidence.get("fine_codebook_sha256") != _tensor_sha256(
            self.model.fine_codebook
        ):
            raise ValueError("restored fine codebook hash does not match checkpoint")
        if int(evidence.get("patches_consumed_before_checkpoint", 0)) < 1:
            raise ValueError("selected checkpoint predates every Supervisor intervention")
        self.supervisor_patches_consumed = int(
            evidence.get("patches_consumed_before_checkpoint", 0)
        )
        last_epoch = evidence.get("last_intervention_epoch")
        self.supervisor_last_intervention_epoch = (
            int(last_epoch) if last_epoch is not None else None
        )
        return evidence

    def fit_stage(
        self,
        stage: str,
        *,
        max_epochs: int,
        checkpoint_name: str,
        resume_path: str | Path | None = None,
    ) -> StageResult:
        if max_epochs < 1:
            raise ValueError("max_epochs must be positive")
        self.model.configure_stage_trainability(stage)
        self.optimizer = self._new_optimizer()
        start_epoch = 1
        best_metric = -float("inf")
        best_epoch = 0
        checks_without_improvement = 0
        checkpoint_path = self.output_dir / checkpoint_name
        if resume_path is not None:
            payload = load_checkpoint(
                resume_path,
                model=self.model,
                optimizer=self.optimizer,
                expected_split_hash=self.split_hash,
                expected_config_hash=self.config_hash,
                map_location=self.model.coarse_codebook.device,
            )
            if payload["stage"] != stage:
                raise ValueError("resume checkpoint belongs to a different stage")
            start_epoch = int(payload["epoch"]) + 1
            best_metric = float(payload["best_metric"])
            best_epoch = int(payload["best_epoch"])
            sampler_state = payload.get("extra", {}).get("negative_sampler_state")
            if sampler_state is not None:
                self._restore_sampler_state(sampler_state)
            self._verify_restored_checkpoint(payload)

        stopped_early = False
        final_epoch = start_epoch - 1
        for epoch in range(start_epoch, max_epochs + 1):
            final_epoch = epoch
            train_metrics = self._train_epoch(stage, epoch)
            self._refresh_assignment(stage, epoch)
            if stage == "coarse":
                self._submit_supervisor(epoch)
                self._apply_ready_patches(epoch)
            append_jsonl(
                self.metrics_path,
                {"partition": "train", "stage": stage, "epoch": epoch, **train_metrics},
            )

            should_evaluate = epoch % self.evaluate_every == 0 or epoch == max_epochs
            if not should_evaluate:
                continue
            validation = evaluate_validation(
                self.model,
                train_positives=self.bundle.train_pos,
                validation_positives=self.bundle.validation_pos,
                cutoffs=self.cutoffs,
                user_batch_size=self.evaluation_batch_size,
            )
            append_jsonl(
                self.metrics_path,
                {
                    "partition": "validation",
                    "stage": stage,
                    "epoch": epoch,
                    **validation.as_dict(include_per_user=False),
                },
            )
            current = float(validation.metrics[self.early_stop_metric])
            eligible = self.supervisor_patches_consumed > 0
            if current > best_metric and eligible:
                best_metric = current
                best_epoch = epoch
                checks_without_improvement = 0
                self._save(
                    checkpoint_path,
                    stage=stage,
                    epoch=epoch,
                    best_metric=best_metric,
                    best_epoch=best_epoch,
                )
            elif eligible:
                checks_without_improvement += 1
            else:
                append_jsonl(
                    self.supervisor_path,
                    {
                        "event": "checkpoint_candidate_rejected",
                        "stage": stage,
                        "epoch": int(epoch),
                        "reason": "no_supervisor_intervention_before_validation",
                        "metric": current,
                    },
                )
            self._save(
                self.output_dir / f"{stage}_last.ckpt",
                stage=stage,
                epoch=epoch,
                best_metric=best_metric,
                best_epoch=best_epoch,
            )
            if checks_without_improvement >= self.patience:
                stopped_early = True
                break

        if not checkpoint_path.is_file():
            raise RuntimeError(f"stage {stage} finished without a best checkpoint")
        return StageResult(
            stage=stage,
            best_epoch=best_epoch,
            best_metric=best_metric,
            epochs_completed=max(0, final_epoch - start_epoch + 1),
            checkpoint=checkpoint_path,
            stopped_early=stopped_early,
        )

    def restore_model(self, checkpoint_path: str | Path) -> dict[str, Any]:
        payload = load_checkpoint(
            checkpoint_path,
            model=self.model,
            optimizer=None,
            expected_split_hash=self.split_hash,
            expected_config_hash=self.config_hash,
            map_location=self.model.coarse_codebook.device,
            restore_rng=False,
        )
        self._verify_restored_checkpoint(payload)
        return payload

    def test(self) -> RankingResult:
        result = evaluate_test(
            self.model,
            train_positives=self.bundle.train_pos,
            validation_positives=self.bundle.validation_pos,
            test_positives=self.bundle.test_pos,
            cutoffs=self.cutoffs,
            user_batch_size=self.evaluation_batch_size,
        )
        append_jsonl(
            self.metrics_path,
            {"partition": "test", "stage": self.model.stage, **result.as_dict()},
        )
        return result
