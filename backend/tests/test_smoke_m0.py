"""Fast M0 smoke tests requiring no GPU or external Milvus container."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.db.schema import init_db, normalize_for_fts
from creator_ops.graphs import build_studio_graph
from creator_ops.models import resolve_model_spec
from creator_ops.rag.storage.milvus_store import ChunkFilter


def test_langgraph_and_deepseek_model_integration() -> None:
    spec = resolve_model_spec("deepseek/deepseek-chat")
    assert spec.provider == "deepseek"
    assert spec.model_id == "deepseek-chat"
    assert spec.base_url == "https://api.deepseek.com/v1"

    graph = build_studio_graph()
    assert graph.name == "creator_ops_studio_graph"


def test_sqlite_schema_and_fts_normalization(tmp_path: Path) -> None:
    db_path = tmp_path / "test.sqlite"
    conn = init_db(db_path)
    try:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        expected = {
            "videos",
            "knowledge_documents",
            "parent_chunks",
            "child_chunks",
            "child_chunks_fts",
            "comments",
            "review_drafts",
            "knowledge_gaps",
        }
        assert expected.issubset(tables)

        norm = normalize_for_fts("CUDA_ERROR_OUT_OF_MEMORY 显存不够")
        assert "CUDA_ERROR_OUT_OF_MEMORY" in norm
        assert "显存" in norm and "不够" in norm
    finally:
        conn.close()


def test_milvus_filter_expression_builder() -> None:
    filt = ChunkFilter(
        video_id="ep01",
        status="current",
        source_types=("pinned_errata", "subtitle"),
        software_version="vLLM 0.8",
    )
    expr = filt.to_milvus_expr()
    assert 'status == "current"' in expr
    assert 'video_id == "ep01"' in expr
    assert 'source_type in ["pinned_errata", "subtitle"]' in expr
    assert 'software_version == "vLLM 0.8"' in expr


@pytest.mark.parametrize("configured", [False, True], ids=["no-key", "configured"])
def test_fastapi_health_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: bool
) -> None:
    # Health reports local configuration without making a provider request.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-test" if configured else "")
    settings = Settings(
        llm_model="deepseek/deepseek-chat",
        llm_base_url=None,
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        reranker_model="Qwen/Qwen3-Reranker-0.6B",
        sqlite_path=tmp_path / "api.sqlite",
        milvus_uri="http://127.0.0.1:19599",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.get("/api/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["sqlite"]["ok"] is True
    assert payload["orchestrator"]["framework"] == "langgraph"
    assert payload["orchestrator"]["available"] is True
    assert payload["llm"]["available"] is configured
    assert payload["llm"]["deepseek_key_configured"] is configured
    assert payload["llm"]["model"] == "deepseek/deepseek-chat"
    assert payload["models"]["embedding"] == "Qwen/Qwen3-Embedding-0.6B"
    assert payload["models"]["reranker"] == "Qwen/Qwen3-Reranker-0.6B"
