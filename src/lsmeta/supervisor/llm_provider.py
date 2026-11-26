"""Cached Ollama client for Figure 3 role generation."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import requests

from lsmeta.config import atomic_write_text
from .prompts import PROMPT_VERSION, SYSTEM_MESSAGE, prompt_hash


# The schema controls the shape of the reply, leaving the role vocabulary and
# word count to the model. The JSON string itself is the complete role text.
ROLE_PATTERN = r"^[A-Za-z][A-Za-z0-9'’-]*( +[A-Za-z0-9][A-Za-z0-9'’-]*)*[.,;!?…]*$"
ROLE_FORMAT = {"type": "string", "pattern": ROLE_PATTERN}


class LLMGenerationError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMResponse:
    label: str
    prompt_hash: str
    raw_response: str
    model: str
    model_digest: str | None
    attempts: int
    cache_hit: bool


class RoleProvider(Protocol):
    def infer(self, prompt: str) -> LLMResponse: ...

    def metadata(self) -> dict[str, Any]: ...


def _parse_response(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("Ollama message content must be text")
    phrase = json.loads(raw)
    if not isinstance(phrase, str):
        raise ValueError("Expected one JSON string containing a role phrase")
    label = phrase.strip()
    if not label or ":" in label or label.casefold() == "unknown group":
        raise ValueError("Empty, colon-containing or placeholder response")
    if not re.fullmatch(ROLE_PATTERN, label):
        raise ValueError("Role text does not match the single-phrase format")
    return label


class OllamaRoleProvider:
    def __init__(
        self,
        *,
        model: str,
        endpoint: str = "http://127.0.0.1:11434",
        temperature: float = 0.0,
        seed: int = 2024,
        num_ctx: int = 4096,
        num_predict: int = 256,
        top_k: int = 40,
        top_p: float = 0.9,
        retries: int = 3,
        timeout_seconds: float = 120.0,
        cache_dir: str | Path | None = None,
    ) -> None:
        if retries < 1:
            raise ValueError("retries must be positive")
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.num_ctx = int(num_ctx)
        self.num_predict = int(num_predict)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.retries = int(retries)
        self.timeout_seconds = float(timeout_seconds)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model_info_cache: dict[str, Any] | None = None

    def _cache_path(self, digest: str, model_digest: str | None) -> Path | None:
        if not self.cache_dir:
            return None
        key = prompt_hash(
            json.dumps(
                {
                    "prompt_hash": digest,
                    "protocol": PROMPT_VERSION,
                    "response_format": ROLE_FORMAT,
                    "system": SYSTEM_MESSAGE,
                    "model_digest": model_digest,
                    "model": self.model,
                    "temperature": self.temperature,
                    "seed": self.seed,
                    "num_ctx": self.num_ctx,
                    "num_predict": self.num_predict,
                    "top_k": self.top_k,
                    "top_p": self.top_p,
                },
                sort_keys=True,
            )
        )
        return self.cache_dir / f"{key}.json"

    def _model_info(self) -> dict[str, Any]:
        if self._model_info_cache is not None:
            return self._model_info_cache
        info: dict[str, Any] = {"digest": None, "details": {}}
        try:
            response = requests.post(
                f"{self.endpoint}/api/show",
                json={"name": self.model},
                timeout=min(self.timeout_seconds, 20.0),
            )
            response.raise_for_status()
            payload = response.json()
            info["digest"] = payload.get("digest")
            info["details"] = payload.get("details") or {}
        except (requests.RequestException, ValueError, TypeError):
            pass
        try:
            response = requests.get(
                f"{self.endpoint}/api/tags",
                timeout=min(self.timeout_seconds, 20.0),
            )
            response.raise_for_status()
            models = response.json().get("models", [])
            tag = next(
                (
                    item
                    for item in models
                    if (item.get("name") or item.get("model")) == self.model
                ),
                None,
            )
            if tag is not None:
                info["digest"] = tag.get("digest") or info["digest"]
                info["details"] = tag.get("details") or info["details"]
                info["size"] = tag.get("size")
                info["modified_at"] = tag.get("modified_at")
        except (requests.RequestException, ValueError, TypeError):
            pass
        try:
            response = requests.get(
                f"{self.endpoint}/api/version",
                timeout=min(self.timeout_seconds, 20.0),
            )
            response.raise_for_status()
            info["ollama_version"] = response.json().get("version")
        except (requests.RequestException, ValueError, TypeError):
            info["ollama_version"] = None
        self._model_info_cache = info
        return info

    def _model_digest(self) -> str | None:
        return self._model_info().get("digest")

    def infer(self, prompt: str) -> LLMResponse:
        digest = prompt_hash(prompt)
        model_digest = self._model_digest()
        cache_path = self._cache_path(digest, model_digest) if model_digest else None
        if cache_path and cache_path.is_file():
            try:
                record = json.loads(cache_path.read_text(encoding="utf-8"))
                raw = record["raw_response"]
                label = _parse_response(raw)
            except (KeyError, TypeError, ValueError):
                pass  # Replace an unreadable cached response with a fresh model reply.
            else:
                return LLMResponse(
                    label=label, prompt_hash=digest, raw_response=raw, model=self.model,
                    model_digest=model_digest, attempts=0, cache_hit=True,
                )

        failures: list[str] = []
        for attempt in range(1, self.retries + 1):
            try:
                response = requests.post(
                    f"{self.endpoint}/api/chat",
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": SYSTEM_MESSAGE},
                            {"role": "user", "content": prompt},
                        ],
                        "stream": False,
                        "format": ROLE_FORMAT,
                        "options": {
                            "temperature": self.temperature,
                            "seed": self.seed,
                            "num_ctx": self.num_ctx,
                            "num_predict": self.num_predict,
                            "top_k": self.top_k,
                            "top_p": self.top_p,
                        },
                    },
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                raw = response.json()["message"]["content"]
                label = _parse_response(raw)
                result = LLMResponse(
                    label=label,
                    prompt_hash=digest,
                    raw_response=raw,
                    model=self.model,
                    model_digest=model_digest,
                    attempts=attempt,
                    cache_hit=False,
                )
                if cache_path:
                    record = {
                        "protocol": PROMPT_VERSION,
                        "response_format": ROLE_FORMAT,
                        "raw_response": raw,
                        "model": self.model,
                        "model_digest": model_digest,
                        "temperature": self.temperature,
                        "seed": self.seed,
                        "num_ctx": self.num_ctx,
                        "num_predict": self.num_predict,
                        "top_k": self.top_k,
                        "top_p": self.top_p,
                    }
                    atomic_write_text(cache_path, json.dumps(record, indent=2))
                return result
            except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                failures.append(f"attempt {attempt}: {type(error).__name__}: {error}")
                if attempt < self.retries:
                    time.sleep(min(0.25 * attempt, 1.0))
        raise LLMGenerationError(
            f"Ollama failed after {self.retries} attempts; " + " | ".join(failures)
        )

    def metadata(self) -> dict[str, Any]:
        model_info = self._model_info()
        return {
            "provider": "ollama",
            "response_format": ROLE_FORMAT,
            "endpoint": self.endpoint,
            "model": self.model,
            "model_digest": model_info.get("digest"),
            "model_details": model_info.get("details", {}),
            "model_size": model_info.get("size"),
            "model_modified_at": model_info.get("modified_at"),
            "ollama_version": model_info.get("ollama_version"),
            "temperature": self.temperature,
            "seed": self.seed,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "retries": self.retries,
            "cache_dir": str(self.cache_dir) if self.cache_dir else None,
        }
