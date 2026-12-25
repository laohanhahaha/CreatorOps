"""Environment, LangGraph runtime, Milvus, and local Qwen3 GPU smoke-test utility."""

from __future__ import annotations

import argparse
import importlib.metadata
import math
import os
import sys
import time
from pathlib import Path

from creator_ops.config import get_settings
from creator_ops.db.schema import init_db
from creator_ops.graphs import build_studio_graph
from creator_ops.models import resolve_model_spec
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker, RerankItem
from creator_ops.rag.storage import MilvusChunkStore


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def check_langgraph() -> bool:
    settings = get_settings()
    try:
        lg_version = importlib.metadata.version("langgraph")
        spec = resolve_model_spec(settings.llm_model, base_url=settings.llm_base_url)
        graph = build_studio_graph()
        key_set = bool(settings.provider_key(spec.api_key_env))
        print(
            f"[{'OK' if key_set else 'WARN'}] LangGraph v{lg_version}: graph={graph.name!r}, "
            f"model={spec.key}, "
            f"{spec.api_key_env}={'set' if key_set else 'unset'}"
        )
        return key_set
    except Exception as exc:
        print(f"[FAIL] LangGraph / LLM setup: {type(exc).__name__}")
        return False


def check_torch_cuda() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            print(f"[WARN] PyTorch {torch.__version__}: CUDA not available (CPU fallback).")
            return False
        device_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        x = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
        y = (x @ x.T).sum().item()
        torch.cuda.synchronize()
        print(
            f"[OK] PyTorch {torch.__version__} CUDA={torch.version.cuda} | "
            f"GPU={device_name} (sm_{cap[0]}{cap[1]}) | bfloat16 matmul sum={y:.2f}"
        )
        return True
    except Exception as exc:
        print(f"[FAIL] PyTorch/CUDA smoke test failed: {exc}")
        return False


def check_sqlite() -> bool:
    settings = get_settings()
    db_path: Path = settings.resolved_sqlite_path()
    try:
        conn = init_db(db_path)
        tables = [
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
        ]
        conn.close()
        print(f"[OK] SQLite schema ready at {db_path} ({len(tables)} tables)")
        return True
    except Exception as exc:
        print(f"[FAIL] SQLite init failed: {exc}")
        return False


def check_milvus() -> bool:
    settings = get_settings()
    store = MilvusChunkStore(
        uri=settings.milvus_uri,
        collection_name=settings.milvus_collection,
        dim=settings.embedding_dim,
        token=settings.milvus_token,
    )
    ok, detail = store.ping(timeout=2.0)
    store.close()
    if ok:
        print(f"[OK] Milvus ({settings.milvus_uri}): {detail}")
    else:
        print(
            f"[WARN] Milvus ({settings.milvus_uri}) not reachable yet: {detail}\n"
            "       Start Docker Desktop, then run:\n"
            "       docker compose -f docker/docker-compose.milvus.yml up -d"
        )
    return ok


def check_local_models() -> bool:
    settings = get_settings()
    hf_endpoint = settings.hf_endpoint or os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com"
    print(f"[INFO] Testing local models via HF_ENDPOINT={hf_endpoint} ...")

    t0 = time.perf_counter()
    embedder = Qwen3Embedder(
        settings.embedding_model,
        dim=settings.embedding_dim,
        device=settings.model_device,
        dtype=settings.model_dtype,
        max_length=settings.embedding_max_length,
        hf_endpoint=hf_endpoint,
    )
    docs = [
        "使用 Q4_K_M 量化并设置 --gpu-memory-utilization 0.85 可在 8GB 显存显卡上运行 Qwen 7B。",
        "本期视频背景音乐来自 Epidemic Sound，剪辑使用达芬奇 19。",
    ]
    q_vec = embedder.embed_queries(["8G 显存爆显存了怎么部署 Qwen 7B？"])[0]
    d_vecs = embedder.embed_documents(docs)
    s_rel = _cosine(q_vec, d_vecs[0])
    s_irrel = _cosine(q_vec, d_vecs[1])
    t_emb = time.perf_counter() - t0
    print(
        f"[OK] {settings.embedding_model} on {embedder.active_device} ({t_emb:.1f}s) | "
        f"dim={len(q_vec)} | sim(relevant)={s_rel:.4f} vs sim(irrelevant)={s_irrel:.4f}"
    )

    t1 = time.perf_counter()
    reranker = Qwen3Reranker(
        settings.reranker_model,
        device=settings.model_device,
        dtype=settings.model_dtype,
        max_length=settings.reranker_max_length,
        hf_endpoint=hf_endpoint,
    )
    items = [RerankItem(item_id=f"d{i}", text=txt) for i, txt in enumerate(docs)]
    ranked = reranker.rerank("8G 显存爆显存了怎么部署 Qwen 7B？", items)
    t_rerank = time.perf_counter() - t1
    print(
        f"[OK] {settings.reranker_model} on {reranker.active_device} ({t_rerank:.1f}s) | "
        f"top={ranked[0].item_id} ({ranked[0].score:.4f}) vs second={ranked[1].item_id} ({ranked[1].score:.4f})"
    )
    return (s_rel > s_irrel) and (ranked[0].item_id == "d0")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CreatorOps LangGraph environment doctor")
    parser.add_argument(
        "--load-models",
        action="store_true",
        help="Download (if needed) and run GPU smoke test on Qwen3 Embedding & Reranker.",
    )
    parser.add_argument(
        "--require-milvus",
        action="store_true",
        help="Return non-zero exit code if Milvus is not currently running.",
    )
    args = parser.parse_args(argv)

    ok_lg = check_langgraph()
    ok_cuda = check_torch_cuda()
    ok_sqlite = check_sqlite()
    ok_milvus = check_milvus()
    ok_models = check_local_models() if args.load_models else True

    all_ok = ok_lg and ok_cuda and ok_sqlite and ok_models and (ok_milvus or not args.require_milvus)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
