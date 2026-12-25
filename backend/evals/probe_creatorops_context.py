"""Replay the Studio diagnosis workflow against a frozen context baseline using LangGraph."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import mean
from typing import Any

from creator_ops.config import get_settings
from creator_ops.graphs import CreatorAssistantService
from creator_ops.memory import estimate_context_tokens, estimate_message_tokens
from creator_ops.models import MockChatClient, mock_tool_response
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from evals.probe_creatorops_tools import ROOT


async def replay(
    repo: PlatformRepository, pipe: PlatformRAGPipeline, creator: str, vid: str
) -> list[Any]:
    llm = MockChatClient(
        [
            mock_tool_response(("s", "skill_load", {"name": "video-diagnosis"})),
            mock_tool_response(("f", "analyze_conversion_funnel", {"video_id": vid})),
            mock_tool_response(
                (
                    "a",
                    "submit_assistant_answer",
                    {"intent": "video_diagnosis", "answer_markdown": "已完成该视频的数据诊断。"},
                )
            ),
        ]
    )
    svc = CreatorAssistantService(repo, pipe, llm_client=llm)
    result = await svc.ask(f"请分析视频 {vid} 的表现，和我以往同类作品对比。", creator_id=creator)
    if (
        len(llm.requests) != 3
        or result.used_fallback
        or result.hook_blocks
        or len(result.charts) != 3
    ):
        raise ValueError(f"Unexpected tool workflow for {vid}")
    req = llm.requests[-1]
    (tool,) = [
        m for m in req.messages if m.role == "tool" and m.tool_name == "analyze_conversion_funnel"
    ]
    (full,) = result.diagnosis_reports
    report = dict(full)
    peer_ids = report.pop("peer_video_ids")
    if report.pop("baseline_limit") != 10 or len(peer_ids) != report["peer_sample_size"]:
        raise ValueError(f"Invalid peer baseline for {vid}")
    if tool.is_error or json.loads(tool.content) != {
        k: v for k, v in full.items() if k not in {"charts", "comparison_rows"}
    }:
        raise ValueError(f"Unexpected model evidence for {vid}")
    return [
        len(tool.content),
        estimate_message_tokens(tool),
        estimate_context_tokens(
            list(req.messages), system_prompt=req.system_prompt, tools=req.tools
        ),
        hashlib.sha256(json.dumps([report, result.charts], sort_keys=True).encode()).hexdigest(),
    ]


async def run(out: Path | None) -> None:
    baseline = json.loads((ROOT / "context_baseline.json").read_text(encoding="utf8"))
    before = baseline["cases"]
    current = {}
    uri = get_settings().resolved_sqlite_path().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        repo = PlatformRepository(conn)
        pipe = PlatformRAGPipeline(conn)
        for case in repo.list_scenarios(flagship_only=False):
            if case["video_id"]:
                key = case["scenario_id"]
                current[key] = await replay(repo, pipe, case["creator_id"], case["video_id"])
    if before.keys() != current.keys():
        raise ValueError("Video scenarios differ from the frozen baseline")
    changed = [key for key in current if before[key][-1] != current[key][-1]]
    comparison = {}
    for idx, metric in enumerate(baseline["metrics"][:-1]):
        old = mean(row[idx] for row in before.values())
        new = mean(row[idx] for row in current.values())
        comparison[metric] = {"before": old, "after": new, "reduction": round(1 - new / old, 5)}
    summary = {
        "offline_scenarios": len(current),
        "changed_reports_or_charts": changed,
        "mean_estimates": comparison,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if out:
        with out.open("x", encoding="utf8") as f:
            json.dump({**summary, "metrics": baseline["metrics"], "cases": current}, f, indent=2)
    if changed:
        raise ValueError(f"Diagnosis content changed for {changed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    asyncio.run(run(parser.parse_args().out))
