"""Local GPU Qwen3-Embedding-0.6B wrapper with left-padding and last-token pooling."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

DEFAULT_QUERY_INSTRUCTION = (
    "Given a viewer comment or technical question about tutorial videos, "
    "retrieve the most relevant tutorial transcript, errata, or FAQ passage."
)


def _resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _resolve_dtype(requested: str, device: str) -> Any:
    import torch

    if device == "cpu":
        return torch.float32
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping.get(requested, torch.bfloat16)


def _last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    import torch

    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


class Qwen3Embedder:
    """Lazy-loading local dense embedder for Qwen/Qwen3-Embedding-0.6B."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        *,
        dim: int = 1024,
        device: str = "auto",
        dtype: str = "bfloat16",
        max_length: int = 1024,
        batch_size: int = 16,
        hf_endpoint: str | None = None,
    ) -> None:
        self.model_name = model_name
        self._dim = dim
        self.requested_device = device
        self.requested_dtype = dtype
        self.max_length = max_length
        self.batch_size = batch_size
        self.hf_endpoint = hf_endpoint

        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str | None = None

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def active_device(self) -> str | None:
        return self._device

    def load(self) -> None:
        if self._model is not None:
            return
        if self.hf_endpoint and not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = self.hf_endpoint

        from transformers import AutoModel, AutoTokenizer

        device = _resolve_device(self.requested_device)
        torch_dtype = _resolve_dtype(self.requested_dtype, device)

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, padding_side="left", local_files_only=True
            )
            self._model = AutoModel.from_pretrained(
                self.model_name, dtype=torch_dtype, local_files_only=True
            )
        except OSError:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
            self._model = AutoModel.from_pretrained(self.model_name, dtype=torch_dtype)
        self._model.to(device)
        self._model.eval()
        self._device = device

        hidden_size = getattr(self._model.config, "hidden_size", None)
        if isinstance(hidden_size, int) and hidden_size > 0 and self._dim > hidden_size:
            self._dim = hidden_size

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self.load()
        import torch
        import torch.nn.functional as F

        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None

        results: list[list[float]] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
                outputs = self._model(**encoded)
                pooled = _last_token_pool(outputs.last_hidden_state, encoded["attention_mask"])
                if pooled.shape[-1] > self._dim:
                    pooled = pooled[:, : self._dim]
                normalized = F.normalize(pooled.float(), p=2, dim=1)
                results.extend(normalized.cpu().tolist())
        return results

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_queries(
        self,
        queries: Sequence[str],
        *,
        instruction: str | None = None,
    ) -> list[list[float]]:
        task = instruction or DEFAULT_QUERY_INSTRUCTION
        formatted = [f"Instruct: {task}\nQuery:{q}" for q in queries]
        return self._encode(formatted)
