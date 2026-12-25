"""M4 closed-loop workflow tests: review approval -> approved_qa feedback -> immediate RAG recall, errata, analytics."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.models import MockChatClient, mock_text_response, mock_tool_response
from tests.test_rag_m1 import FakeEmbedder, FakeReranker, InMemoryVectorStore


def test_review_feedback_loop_promotes_approved_qa_and_resolves_gap(tmp_path: Path) -> None:
    llm = MockChatClient(
        [
            mock_tool_response(
                (
                    "tc1",
                    "record_knowledge_gap",
                    {
                        "question": "终端配色主题是什么",
                        "category": "missing_fact",
                        "video_id": "ep02",
                    },
                )
            ),
            mock_tool_response(
                (
                    "tc2",
                    "submit_review_draft",
                    {
                        "action": "knowledge_gap",
                        "draft_text": "当前知识库未记录终端配色主题，已登记缺口等待作者补充。",
                        "citation_ids": [],
                        "intent": "gap",
                        "reasoning": "资料缺失",
                    },
                )
            ),
        ]
    )

    app = create_app(
        Settings(sqlite_path=tmp_path / "m4_loop.sqlite"),
        vector_store=InMemoryVectorStore(),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        llm_client=llm,
    )
    with TestClient(app) as client:
        s1 = client.post("/api/demo/seed")
        assert s1.status_code == 200
        assert s1.json()["videos_seeded"] == 6
        assert s1.json()["documents_indexed"] == 21
        s2 = client.post("/api/demo/seed")
        assert s2.status_code == 200
        assert s2.json()["documents_indexed"] == 0
        assert s2.json()["documents_skipped"] == 21

        r_triage = client.post(
            "/api/agent/triage",
            json={"comment": "UP 主你的终端配色主题是什么呀？", "video_id": "ep02", "persist": True},
        )
        assert r_triage.status_code == 200
        draft_id = r_triage.json()["draft_id"]
        assert draft_id

        r_dec = client.post(
            f"/api/reviews/{draft_id}/decision",
            json={
                "decision": "edit_approve",
                "final_text": "终端配色主题是 Catppuccin Mocha，字体是 JetBrains Mono Nerd Font。",
                "promote_to_kb": True,
            },
        )
        assert r_dec.status_code == 200
        dec = r_dec.json()
        assert dec["review_status"] == "edited_approved"
        assert dec["promoted_doc_id"] == f"qa_{draft_id}"
        assert dec["resolved_gap_count"] == 1
        assert dec["kb_version"] >= 2

        r_search = client.post(
            "/api/rag/search",
            json={"query": "终端配色主题是什么？", "video_id": "ep02"},
        )
        assert r_search.status_code == 200
        hits = r_search.json()["citations"]
        assert hits
        assert hits[0]["doc_id"] == f"qa_{draft_id}"
        assert "Catppuccin Mocha" in hits[0]["parent_content"]

        r_sum = client.get("/api/analytics/summary")
        assert r_sum.status_code == 200
        summary = r_sum.json()
        assert summary["reviews"]["adoption_rate"] == 1.0
        assert summary["reviews"]["promoted_to_kb"] == 1
        assert summary["gaps"]["open_count"] == 0


def test_errata_publishing_supersedes_old_doc_and_topic_report_works(tmp_path: Path) -> None:
    llm = MockChatClient(
        [
            mock_text_response(
                "# 下期选题报告\n\n## 选题 1：AMD ROCm 本地部署实战\n- 大纲：驱动、PyTorch、vLLM 实测"
            ),
        ]
    )

    app = create_app(
        Settings(sqlite_path=tmp_path / "m4_errata.sqlite"),
        vector_store=InMemoryVectorStore(),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        llm_client=llm,
    )
    with TestClient(app) as client:
        client.post("/api/demo/seed")

        r_err = client.post(
            "/api/errata",
            json={
                "video_id": "ep02",
                "title": "第 2 期脚本迁移至新仓库",
                "content": "置顶更正：Gitee 旧链接已下线，第 2 期 Ollama Modelfile 模板已迁移到 GitHub v3 仓库。",
                "supersedes_doc_id": "ep02_res",
            },
        )
        assert r_err.status_code == 200
        err_data = r_err.json()
        assert err_data["superseded_doc_id"] == "ep02_res"

        r_search = client.post(
            "/api/rag/search",
            json={"query": "第 2 期 Ollama Modelfile 模板去哪下载？", "video_id": "ep02"},
        )
        assert r_search.status_code == 200
        cits = r_search.json()["citations"]
        assert cits and cits[0]["doc_id"] == err_data["doc_id"]
        assert all(c["doc_id"] != "ep02_res" for c in cits)

        conn = app.state.db
        with conn:
            conn.execute(
                "INSERT INTO knowledge_gaps (gap_id, video_id, question, category, status) "
                "VALUES ('gap_1', 'ep01', 'AMD RX 7900 XTX ROCm 怎么跑 vLLM', 'unsupported_platform', 'open')"
            )

        r_off = client.post("/api/analytics/topic-report", json={"use_llm": False})
        assert r_off.status_code == 200
        assert r_off.json()["generated_by"] == "deterministic_cluster"
        assert r_off.json()["open_gap_count"] == 1

        r_llm = client.post("/api/analytics/topic-report", json={"use_llm": True})
        assert r_llm.status_code == 200
        assert "AMD ROCm" in r_llm.json()["markdown_report"]
