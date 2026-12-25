"""M11 backend tests verifying LangGraph SSE streaming events for CreatorOps Studio Assistant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.models import MockChatClient, mock_tool_response
from tests.test_platform_kb_m8 import _FakeEmbedder, _FakeReranker, _InMemoryPlatformVectorStore


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_assistant_sse_stream_emits_live_events_and_charts(tmp_path: Path) -> None:
    llm = MockChatClient(
        [
            mock_tool_response(("s1", "skill_load", {"name": "account-analysis"})),
            mock_tool_response(("s2", "get_follower_trends", {"days": 30})),
            mock_tool_response(
                (
                    "s3",
                    "submit_assistant_answer",
                    {
                        "intent": "account_analysis",
                        "answer_markdown": "近 10 天取关飙升导致净掉粉，拐点与题材切换事件重合。",
                    },
                )
            ),
        ]
    )
    settings = Settings(
        sqlite_path=tmp_path / "sse_m11.sqlite",
        milvus_uri="http://127.0.0.1:19599",
    )
    app = create_app(
        settings,
        platform_vector_store=_InMemoryPlatformVectorStore(),
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        llm_client=llm,
        enable_dynamic_batching=False,
    )
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/platform/seed",
                json={"reset": True, "creators": 15, "videos": 340, "days": 90},
            ).status_code
            == 200
        )

        with client.stream(
            "POST",
            "/api/assistant/stream",
            json={"creator_id": "cr_0005", "question": "我最近为什么掉粉？"},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            body = "".join(resp.iter_text())

        events = _parse_sse(body)
        names = [e[0] for e in events]
        assert names[0] == "session"
        assert "tool_start" in names
        assert "tool_end" in names
        assert "chart" in names
        assert "verification" in names
        assert "token" in names
        # Verified tokens are ONLY emitted AFTER verification passes!
        assert names.index("verification") < names.index("token")
        assert "result" in names
        assert names[-1] == "done"

        result_payload = next(d for n, d in events if n == "result")
        assert result_payload["intent"] == "account_analysis"
        assert len(result_payload["charts"]) == 1
        chart = result_payload["charts"][0]
        trends = next(
            json.loads(msg.content)
            for msg in llm.requests[-1].messages
            if msg.role == "tool" and msg.tool_name == "get_follower_trends"
        )
        assert "charts" not in trends and trends["daily"]["dates"] == chart["x_axis"]
        for series in chart["series"]:
            assert trends["daily"][series["name"]] == series["data"]

        # Missing creator returns clean error + done SSE frames
        with client.stream(
            "POST",
            "/api/assistant/stream",
            json={"creator_id": "cr_9999", "question": "test"},
        ) as err_resp:
            err_events = _parse_sse("".join(err_resp.iter_text()))
        assert err_events[0][0] == "error"
        assert err_events[0][1]["status"] == 404
        assert err_events[-1][0] == "done"


def test_concurrent_dashboard_requests_are_thread_safe(tmp_path: Path) -> None:
    """Regression test for sqlite3.InterfaceError under Promise.all concurrent requests."""
    from concurrent.futures import ThreadPoolExecutor

    settings = Settings(
        sqlite_path=tmp_path / "concurrent_m11.sqlite",
        milvus_uri="http://127.0.0.1:19599",
    )
    app = create_app(
        settings,
        platform_vector_store=_InMemoryPlatformVectorStore(),
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        enable_dynamic_batching=False,
    )
    urls = [
        "/api/platform/creators/cr_0001",
        "/api/platform/creators/cr_0001/eligibility?rule_id=creator_incentive_v2",
        "/api/platform/creators/cr_0001/follower-trends?days=30",
        "/api/platform/creators/cr_0001/content-insights?days=90",
        "/api/platform/creators/cr_0001/videos?limit=15",
    ] * 4
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/platform/seed",
                json={"reset": True, "creators": 15, "videos": 340, "days": 90},
            ).status_code
            == 200
        )
        with ThreadPoolExecutor(max_workers=8) as pool:
            statuses = [client.get(u).status_code for u in urls]
            futs = [pool.submit(client.get, u) for u in urls]
            parallel_statuses = [f.result().status_code for f in futs]
    assert all(s == 200 for s in statuses)
    assert all(s == 200 for s in parallel_statuses)
