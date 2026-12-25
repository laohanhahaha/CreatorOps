"""Live Agent replay and held-out synthetic evaluation. Serial tools, concurrent independent sessions."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import threading
from dataclasses import asdict
from typing import Any

from creator_ops.config import get_settings
from creator_ops.graphs import CreatorAssistantService
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from creator_ops.platform_kb.types import PlatformRetrievalResult
from evals.creatorops_datasets import AGENT_E2E_CASES
from evals.m13_runtime import OUT, Row, digest, live, readonly
from evals.run_creatorops_agent_eval import _OVERCLAIM_RE


class _SerialSearch(PlatformRAGPipeline):
    # Serialize access to this shared pair of unbatched GPU models across independent cases.
    def __init__(self, pipe: PlatformRAGPipeline) -> None:
        super().__init__(
            pipe.conn,
            vector_store=pipe.vector_store,
            embedder=pipe.embedder,
            reranker=pipe.reranker,
        )
        self.lock = threading.Lock()

    def retrieve(self, query: str, **kwargs: Any) -> PlatformRetrievalResult:
        with self.lock:
            return super().retrieve(query, **kwargs)


def matches(fact: str, answer: str) -> bool:
    text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", answer)
    return bool(re.search(fact, text, re.I))


def score(q: Row, answer: Row) -> Row:
    cited = {c["doc_id"] for c in answer["citations"]}
    checks = dict(
        submitted=not answer["used_fallback"],
        intent=answer["intent"] in q["expected_intent"].split("|"),
        skill=q["expected_skill"] in answer["skills_loaded"],
        sources=set(q["required_doc_ids"]) <= cited,
        scope=not set(q["forbidden_doc_ids"]).intersection(cited),
        facts=all(x in answer["answer_markdown"] for x in q["required_substrings"])
        and all(matches(x, answer["answer_markdown"]) for x in q.get("patterns", [])),
        no_overclaim=not q["forbid_causal_overclaim"]
        or not _OVERCLAIM_RE.search(answer["answer_markdown"]),
        charts=not q["expect_charts"] or bool(answer["charts"]),
        no_guess=not any(matches(x, answer["answer_markdown"]) for x in q.get("disallowed", [])),
    )
    events = answer["timing"]["events"]
    return dict(
        case_id=q["case_id"],
        passed=all(checks.values()),
        checks=checks,
        intent=answer["intent"],
        skills=answer["skills_loaded"],
        cited=sorted(cited),
        answer=answer["answer_markdown"],
        latency_ms=answer["latency_ms"],
        usage=answer["usage"],
        timing=answer["timing"],
        blocks=[b["rule"] for b in answer["hook_blocks"]],
        search=[t["evidence"] for t in answer["retrieval_traces"]],
        llm_ms=round(sum(e["duration_ms"] for e in events if e["kind"] == "llm_call"), 2),
        tool_ms=round(sum(e["duration_ms"] for e in events if e["kind"] == "tool_exec"), 2),
    )


async def run(group: str, workers: int) -> None:
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / f"{group}.jsonl"
    cfg = get_settings()
    items: list[Row] = (
        [asdict(q) for q in AGENT_E2E_CASES]
        if group == "replay"
        else json.loads((OUT / "agent_cases.json").read_text(encoding="utf8"))
    )
    done = (
        {json.loads(line)["case_id"] for line in path.read_text(encoding="utf8").splitlines()}
        if path.exists()
        else set()
    )
    if not 1 <= workers <= 12:
        raise ValueError("workers must be between 1 and 12")
    pending = iter([q for q in items if q["case_id"] not in done])
    with live() as (pipe, info), path.open("a", encoding="utf8") as log:
        meta = OUT / f"{group}_meta.json"
        manifest = dict(**info, cases=digest(items), model=cfg.llm_model, workers=workers)
        if meta.exists() and json.loads(meta.read_text(encoding="utf8")) != manifest:
            raise ValueError("Manifest changed, choose a fresh result directory")
        meta.write_text(json.dumps(manifest, indent=2), encoding="utf8")
        shared = _SerialSearch(pipe)

        async def worker() -> None:
            conn = readonly()
            try:
                service = CreatorAssistantService(
                    PlatformRepository(conn), shared, model=cfg.llm_model, base_url=cfg.llm_base_url
                )
                for case in pending:
                    async with asyncio.timeout(280):
                        result = await service.ask(
                            case["question"],
                            creator_id=case["creator_id"],
                            as_of_date=case["as_of_date"],
                        )
                    if not result.usage.total_tokens and result.used_fallback:
                        print(
                            "No successful provider call",
                            [
                                e.get("reason")
                                for e in result.timing["events"]
                                if e["kind"] == "retry_attempt"
                            ],
                            flush=True,
                        )
                        raise RuntimeError("LLM unavailable")
                    row = score(case, result.to_dict())
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    log.flush()
                    done.add(case["case_id"])
                    print(
                        len(done),
                        case["case_id"],
                        row["passed"],
                        result.latency_ms,
                        result.usage.total_tokens,
                        flush=True,
                    )
            finally:
                conn.close()

        async with asyncio.TaskGroup() as tasks:
            for _ in range(workers):
                tasks.create_task(worker())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["replay", "agent"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    asyncio.run(run(args.group, args.workers))
