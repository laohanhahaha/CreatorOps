"""Deterministic M3 Agentic RAG tests running the LangGraph Comment Triage workflow."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.db.schema import init_db
from creator_ops.graphs import CreatorAgentService
from creator_ops.models import MockChatClient, mock_text_response, mock_tool_response
from creator_ops.rag.ingestion import KnowledgeIndexer
from creator_ops.rag.pipeline import RAGPipeline
from creator_ops.rag.types import DocumentInput, VideoMeta
from creator_ops.skills import discover_comment_skills
from tests.test_rag_m1 import SAMPLE_SRT, FakeEmbedder, FakeReranker, InMemoryVectorStore


def _setup_fixture(tmp_path: Path):
    conn = init_db(tmp_path / "m3.sqlite")
    vec_store = InMemoryVectorStore()
    embedder = FakeEmbedder()
    indexer = KnowledgeIndexer(conn, vector_store=vec_store, embedder=embedder)
    indexer.upsert_video(
        VideoMeta(
            video_id="ep01",
            title="第 1 期：vLLM 0.8 本地部署 Qwen2.5-7B 显存优化",
            software_name="vLLM",
            software_version="0.8",
        )
    )
    indexer.index_document(
        DocumentInput(
            doc_id="ep01_sub",
            video_id="ep01",
            source_type="subtitle",
            title="vLLM 字幕",
            content=SAMPLE_SRT,
            software_version="0.8",
        )
    )
    pipeline = RAGPipeline(
        conn,
        vector_store=vec_store,
        embedder=embedder,
        reranker=FakeReranker(),
    )
    return conn, pipeline


def test_discover_four_creator_skills_with_l3_references() -> None:
    registry = discover_comment_skills()
    names = {s.name for s in registry.list_skills()}
    assert names == {"comment-reply", "technical-support", "resource-guide", "knowledge-gap"}
    for skill in registry.list_skills():
        assert len(skill.resources) >= 1
        loaded = registry.load_skill(skill.name)
        assert loaded.instructions
        rel, content = registry.read_resource(skill.name, skill.resources[0])
        assert rel == skill.resources[0]
        assert content.strip()


async def test_agent_skill_loading_disambiguation_and_citation_grounding(tmp_path: Path) -> None:
    conn, pipeline = _setup_fixture(tmp_path)
    try:
        llm = MockChatClient(
            [
                mock_tool_response(("tc1", "skill_load", {"name": "comment-reply"})),
                mock_tool_response(("tc2", "get_video_info", {"video_id": "ep01"})),
                mock_tool_response(
                    (
                        "tc3",
                        "rag_search",
                        {"query": "vLLM 0.8 RTX 4060 CUDA_ERROR_OUT_OF_MEMORY 显存优化", "video_id": "ep01"},
                    )
                ),
                mock_tool_response(
                    (
                        "tc4",
                        "submit_review_draft",
                        {
                            "action": "reply_with_citation",
                            "draft_text": "参考本期 08:14，把 --gpu-memory-utilization 调到 0.85 并改用 AWQ 4bit 量化即可。",
                            "citation_ids": ["R1-C1"],
                            "intent": "troubleshooting",
                            "reasoning": "检索命中 ep01 08:14 显存优化方案，硬件与参数匹配。",
                        },
                    )
                ),
                mock_text_response("已提交待审核草稿。"),
            ]
        )

        service = CreatorAgentService(conn, pipeline, llm_client=llm)
        res = await service.triage_comment(
            "这期跑 7B 报 CUDA_ERROR_OUT_OF_MEMORY 咋办？", video_id="ep01", persist=True
        )

        assert res.action == "reply_with_citation"
        assert res.citation_ids == ("R1-C1",)
        assert len(res.citations) == 1
        assert res.citations[0]["location_label"] == "08:14"
        assert "comment-reply" in res.skills_loaded
        assert res.search_rounds == 1
        assert res.draft_id is not None
        assert not res.hook_blocks
        assert res.usage.total_tokens > 0
        # Verify L1 skill catalog was injected into system prompt
        assert "comment-reply" in llm.requests[0].system_prompt
    finally:
        conn.close()


async def test_guard_blocks_fabricated_citation_ungrounded_timestamp_and_retry_overflow(
    tmp_path: Path,
) -> None:
    conn, pipeline = _setup_fixture(tmp_path)
    try:
        llm = MockChatClient(
            [
                mock_tool_response(("tc1", "rag_search", {"query": "CUDA_ERROR_OUT_OF_MEMORY", "video_id": "ep01"})),
                mock_tool_response(("tc2", "rag_search", {"query": "--max-model-len 4096", "video_id": "ep01"})),
                mock_tool_response(("tc3", "rag_search", {"query": "third retry should fail", "video_id": "ep01"})),
                mock_tool_response(
                    (
                        "tc4",
                        "submit_review_draft",
                        {
                            "action": "reply_with_citation",
                            "draft_text": "参考 08:14 调参。",
                            "citation_ids": ["R9-C99"],
                            "intent": "parameter_qa",
                            "reasoning": "test fabricated id",
                        },
                    )
                ),
                mock_tool_response(
                    (
                        "tc5",
                        "submit_review_draft",
                        {
                            "action": "reply_with_citation",
                            "draft_text": "参考 59:59 处的演示。",
                            "citation_ids": ["R1-C1"],
                            "intent": "parameter_qa",
                            "reasoning": "test hallucinated timestamp",
                        },
                    )
                ),
                mock_tool_response(
                    (
                        "tc6",
                        "submit_review_draft",
                        {
                            "action": "reply_with_citation",
                            "draft_text": "参考本期 08:14，调整 --gpu-memory-utilization 0.85 并限制 --max-model-len 4096。",
                            "citation_ids": ["R1-C1"],
                            "intent": "parameter_qa",
                            "reasoning": "self-corrected after guard checks",
                        },
                    )
                ),
            ]
        )

        service = CreatorAgentService(
            conn, pipeline, llm_client=llm, max_search_rounds=2, max_turns=10
        )
        res = await service.triage_comment("显存不够怎么调？", video_id="ep01", persist=False)

        assert res.action == "reply_with_citation"
        assert res.search_rounds == 2
        blocked_rules = [b["rule"] for b in res.hook_blocks]
        assert "max_search_rounds" in blocked_rules
        assert "fabricated_citation_id" in blocked_rules
        assert "ungrounded_timestamp" in blocked_rules
    finally:
        conn.close()


async def test_guard_enforces_commercial_red_line_escalation(tmp_path: Path) -> None:
    conn, pipeline = _setup_fixture(tmp_path)
    try:
        llm = MockChatClient(
            [
                mock_tool_response(
                    (
                        "tc1",
                        "submit_review_draft",
                        {
                            "action": "reply_with_citation",
                            "draft_text": "可以退款的，直接找平台就行。",
                            "citation_ids": [],
                            "intent": "refund",
                            "reasoning": "wrongly answering refund",
                        },
                    )
                ),
                mock_tool_response(
                    (
                        "tc2",
                        "submit_review_draft",
                        {
                            "action": "escalate_human",
                            "draft_text": "涉及订单重复扣款与退款事宜，已转交 UP 主人工核实处理。",
                            "citation_ids": [],
                            "intent": "commercial_escalation",
                            "reasoning": "退款红线必须转人工。",
                        },
                    )
                ),
            ]
        )

        service = CreatorAgentService(conn, pipeline, llm_client=llm)
        res = await service.triage_comment("课程订单重复扣款了能退款吗？", video_id="ep01", persist=False)

        assert res.action == "escalate_human"
        assert any(b["rule"] == "commercial_red_line" for b in res.hook_blocks)
    finally:
        conn.close()


def test_fastapi_agent_triage_skills_reviews_and_gaps_endpoints(tmp_path: Path) -> None:
    llm = MockChatClient(
        [
            mock_tool_response(
                (
                    "tc1",
                    "record_knowledge_gap",
                    {"question": "片头 BGM 歌名", "category": "missing_fact", "video_id": "ep01"},
                )
            ),
            mock_tool_response(
                (
                    "tc2",
                    "submit_review_draft",
                    {
                        "action": "knowledge_gap",
                        "draft_text": "本期资料里没有记录片头 BGM 歌名，已标记缺口待作者补充。",
                        "citation_ids": [],
                        "intent": "gap",
                        "reasoning": "无对应信息。",
                    },
                )
            ),
        ]
    )

    settings = Settings(sqlite_path=tmp_path / "api_m3.sqlite")
    app = create_app(
        settings,
        vector_store=InMemoryVectorStore(),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        llm_client=llm,
    )
    with TestClient(app) as client:
        r_skills = client.get("/api/skills")
        assert r_skills.status_code == 200
        assert len(r_skills.json()) == 4

        r_triage = client.post(
            "/api/agent/triage",
            json={"comment": "视频开头 BGM 叫什么名字？", "video_id": "ep01", "persist": True},
        )
        assert r_triage.status_code == 200
        payload = r_triage.json()
        assert payload["action"] == "knowledge_gap"
        assert len(payload["logged_gaps"]) == 1

        r_reviews = client.get("/api/reviews", params={"video_id": "ep01"})
        assert r_reviews.status_code == 200
        assert len(r_reviews.json()) == 1

        r_gaps = client.get("/api/gaps")
        assert r_gaps.status_code == 200
        assert len(r_gaps.json()) == 1
