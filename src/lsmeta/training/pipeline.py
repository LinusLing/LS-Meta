"""Train LS-Meta and evaluate the validation-selected fine checkpoint."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import torch

from lsmeta.config import config_hash, resolve_path, write_json
from lsmeta.data.dataset import audit_bundle, load_dataset
from lsmeta.model import TwoStageRecommender, user_item_to_entity_adjacency
from lsmeta.reproducibility import seed_everything
from lsmeta.supervisor import SupervisorEngine, SyncSupervisor, TrainGraph
from lsmeta.supervisor.llm_provider import OllamaRoleProvider
from lsmeta.supervisor.semantic_encoder import NomicEncoder
from .trainer import LSMetaTrainer


def _select_device(config: Mapping[str, Any]) -> torch.device:
    requested = str(config["training"].get("device", "auto"))
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} requested but CUDA is unavailable")
    return device


def _build_supervisor(config: Mapping[str, Any], bundle, seed: int) -> SyncSupervisor:
    settings = config["supervisor"]
    encoder_settings = settings["encoder"]
    encoder = NomicEncoder(
        str(encoder_settings["model"]),
        revision=encoder_settings.get("revision"),
        trust_remote_code=bool(encoder_settings.get("trust_remote_code", True)),
        device=str(encoder_settings.get("device", "cpu")),
    )
    encoder.prepare()
    llm = settings["llm"]
    cache_root = resolve_path(config, "cache_root") / "ollama_responses"
    role_provider = OllamaRoleProvider(
        model=str(llm["model"]),
        endpoint=str(llm["endpoint"]),
        temperature=float(llm.get("temperature", 0.0)),
        seed=seed if llm.get("seed") is None else int(llm["seed"]),
        num_ctx=int(llm.get("num_ctx", 4096)),
        num_predict=int(llm.get("num_predict", 256)),
        top_k=int(llm.get("top_k", 40)),
        top_p=float(llm.get("top_p", 0.9)),
        retries=int(llm.get("retries", 3)),
        timeout_seconds=float(llm.get("timeout_seconds", 120)),
        cache_dir=cache_root,
    )

    graph = TrainGraph(bundle.train_matrix, bundle.train_graph_hash)
    engine = SupervisorEngine(
        graph,
        encoder=encoder,
        role_provider=role_provider,
        seed=seed if settings.get("seed") is None else int(settings["seed"]),
        sample_cap=int(settings.get("sample_cap", 50)),
        clusters_per_cycle=int(settings.get("clusters_per_cycle", 5)),
        exact_pair_limit=int(settings.get("projection_exact_pair_limit", 100_000)),
        sampled_pairs=int(settings.get("projection_sample_pairs", 4_096)),
    )
    return SyncSupervisor(
        engine,
        cooldown_epochs=int(settings["cooldown_epochs"]),
        max_patch_age_epochs=int(settings["max_patch_age_epochs"]),
    )


def run_pipeline(config: dict[str, Any], seed: int, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Choose a new or empty run directory: {output_dir}")
    write_json(output_dir / "resolved_config.json", config)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(seed, deterministic=bool(config["training"]["deterministic"]))
    bundle = load_dataset(config, prepare=True)
    audit = audit_bundle(bundle, config)
    if not audit["ok"]:
        failed = [key for key, ok in audit["checks"].items() if not ok]
        raise ValueError(f"Dataset audit failed: {', '.join(failed)}")

    device = _select_device(config)
    entity_adjacency = user_item_to_entity_adjacency(bundle.train_matrix)
    model_settings = config["model"]
    model = TwoStageRecommender(
        num_users=bundle.n_users,
        num_items=bundle.n_items,
        entity_adjacency=entity_adjacency,
        latent_dim=int(model_settings["latent_dim"]),
        num_coarse=int(model_settings["coarse_codebook_size"]),
        num_fine=int(model_settings["fine_codebook_size"]),
        top_k_coarse=int(model_settings["coarse_top_k"]),
        top_k_fine=int(model_settings["fine_top_k"]),
        num_layers=int(model_settings["propagation_layers"]),
        refinement_gate=float(model_settings.get("gate", 0.2)),
        soft_threshold=float(model_settings.get("soft_threshold", 1.0)),
        seed=seed,
    )
    model = model.to(device)
    supervisor = _build_supervisor(config, bundle, seed)
    try:
        trainer = LSMetaTrainer(
            model=model,
            bundle=bundle,
            config=config,
            seed=seed,
            output_dir=output_dir,
            split_hash=bundle.split_hash,
            config_hash=config_hash(config),
            supervisor=supervisor,
        )
        epochs = int(config["training"]["max_epochs"])
        coarse = trainer.fit_stage("coarse", max_epochs=epochs, checkpoint_name="coarse_best.ckpt")
        trainer.restore_model(coarse.checkpoint)
        model.transition_to_fine(random_state=seed)
        fine = trainer.fit_stage("fine", max_epochs=epochs, checkpoint_name="best.ckpt")
        trainer.restore_model(fine.checkpoint)
        result = trainer.test().as_dict(include_per_user=False)
        write_json(output_dir / "test_metrics.json", result)
        return result
    finally:
        supervisor.close()
