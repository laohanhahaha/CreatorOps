"""Local GPU Qwen3-Reranker-0.6B wrapper using official yes/no causal logits scoring."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from .base import RerankItem, RerankResult

DEFAULT_RERANK_INSTRUCTION = (
    "Given a viewer question about a tutorial video, determine whether the document passage "
    "directly and accurately answers the question."
)

_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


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


class Qwen3Reranker:
    """Lazy-loading local cross-encoder reranker for Qwen/Qwen3-Reranker-0.6B."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-0.6B",
        *,
        device: str = "auto",
        dtype: str = "bfloat16",
        max_length: int = 2048,
        batch_size: int = 8,
        hf_endpoint: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.requested_device = device
        self.requested_dtype = dtype
        self.max_length = max_length
        self.batch_size = batch_size
        self.hf_endpoint = hf_endpoint

        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str | None = None
        self._prefix_tokens: list[int] = []
        self._suffix_tokens: list[int] = []
        self._yes_id: int = -1
        self._no_id: int = -1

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

        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = _resolve_device(self.requested_device)
        torch_dtype = _resolve_dtype(self.requested_dtype, device)

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, padding_side="left", local_files_only=True
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name, dtype=torch_dtype, local_files_only=True
            )
        except OSError:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch_dtype)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model.to(device)
        self._model.eval()
        self._device = device

        self._prefix_tokens = self._tokenizer.encode(_PREFIX, add_special_tokens=False)
        self._suffix_tokens = self._tokenizer.encode(_SUFFIX, add_special_tokens=False)
        self._yes_id = int(self._tokenizer.convert_tokens_to_ids("yes"))
        self._no_id = int(self._tokenizer.convert_tokens_to_ids("no"))

    def _prepare_batch(self, pairs: Sequence[str]) -> dict[str, Any]:
        assert self._tokenizer is not None
        assert self._device is not None

        body_budget = max(64, self.max_length - len(self._prefix_tokens) - len(self._suffix_tokens))
        encoded = self._tokenizer(
            list(pairs),
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=body_budget,
        )
        input_ids_list = [
            self._prefix_tokens + ids + self._suffix_tokens for ids in encoded["input_ids"]
        ]
        padded = self._tokenizer.pad(
            {"input_ids": input_ids_list},
            padding=True,
            return_tensors="pt",
        )
        return {k: v.to(self._device) for k, v in padded.items()}

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        instruction: str | None = None,
    ) -> list[float]:
        """Score arbitrary `(query, document)` pairs in unified GPU batches (used by DynamicBatchReranker)."""
        if not pairs:
            return []
        self.load()
        import torch

        assert self._model is not None

        task = instruction or DEFAULT_RERANK_INSTRUCTION
        formatted = [
            f"<Instruct>: {task}\n<Query>: {q}\n<Document>: {doc}" for q, doc in pairs
        ]

        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(formatted), self.batch_size):
                batch_inputs = self._prepare_batch(formatted[start : start + self.batch_size])
                logits = self._model(**batch_inputs).logits[:, -1, :]
                pair_logits = torch.stack(
                    [logits[:, self._no_id], logits[:, self._yes_id]], dim=1
                ).float()
                probs = torch.softmax(pair_logits, dim=1)[:, 1]
                scores.extend(float(s) for s in probs.cpu().tolist())
        return scores

    def rerank(
        self,
        query: str,
        items: Sequence[RerankItem],
        *,
        top_k: int | None = None,
        instruction: str | None = None,
    ) -> list[RerankResult]:
        if not items:
            return []
        scores = self.score_pairs([(query, item.text) for item in items], instruction=instruction)
        ranked = [
            RerankResult(item_id=item.item_id, index=idx, score=score)
            for idx, (item, score) in enumerate(zip(items, scores, strict=True))
        ]
        ranked.sort(key=lambda r: (-r.score, r.index))
        if top_k is not None:
            return ranked[:top_k]
        return ranked
