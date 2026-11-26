"""Nomic text encoding for structural-role labels."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class SemanticEncoder(Protocol):
    output_dimension: int

    def encode(self, text: str) -> np.ndarray: ...

    def metadata(self) -> dict[str, Any]: ...


class NomicEncoder:
    def __init__(
        self,
        model: str = "nomic-ai/nomic-embed-text-v1.5",
        *,
        revision: str | None = None,
        trust_remote_code: bool = True,
        device: str = "cpu",
    ) -> None:
        self.model_name = model
        self.revision = revision
        self.trust_remote_code = bool(trust_remote_code)
        self.device = str(device)
        self._model = None
        self.resolved_revision = revision
        self.output_dimension = 768

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    "sentence-transformers is required for semantic supervision; "
                    "install the dependencies in requirements-server.txt"
                ) from error
            kwargs: dict[str, Any] = {
                "trust_remote_code": self.trust_remote_code,
                "device": self.device,
            }
            if self.revision:
                kwargs["revision"] = self.revision
            self._model = SentenceTransformer(self.model_name, **kwargs)
            dimension = self._model.get_sentence_embedding_dimension()
            if dimension:
                self.output_dimension = int(dimension)
            try:
                first_module = self._model._first_module()
                model_config = getattr(getattr(first_module, "auto_model", None), "config", None)
                commit = getattr(model_config, "_commit_hash", None)
                if commit:
                    self.resolved_revision = str(commit)
            except (AttributeError, TypeError):
                pass
        return self._model

    def prepare(self) -> None:
        """Load the local model so the resolved revision can be manifested."""

        self._load()

    def encode(self, text: str) -> np.ndarray:
        vector = self._load().encode(
            [f"clustering: {text}"],
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )[0]
        return np.asarray(vector, dtype=np.float32)

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": "sentence-transformers",
            "model": self.model_name,
            "requested_revision": self.revision,
            "resolved_revision": self.resolved_revision,
            "trust_remote_code": self.trust_remote_code,
            "device": self.device,
            "output_dimension": self.output_dimension,
        }
