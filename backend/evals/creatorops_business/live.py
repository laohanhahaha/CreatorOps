"""Run matched, read-only requests through the production FastAPI ask handler in process."""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import getpass
import hashlib
import json
import os
import threading
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from creator_ops.data_sources import KuaiRecRepository
from creator_ops.graphs import CreatorAssistantService
from creator_ops.models import OpenAICompatibleChatClient
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from evals.creatorops_bench.runtime import DBS, ROOT, load_rows, readonly, save

from .cohort import plan

MODEL = "openai/gpt-6.1-sol"
BASE = os.getenv("CREATOR_OPS_LLM_BASE_URL", "").strip().rstrip("/")
OUT = ROOT / "backend/evals/results/creatorops_business/v1"
REQUESTS: contextvars.ContextVar[list[dict[str, Any]]] = contextvars.ContextVar("calls")


def key():
    if not BASE:
        raise ValueError("Set CREATOR_OPS_LLM_BASE_URL to the evaluation gateway URL first.")
    return os.getenv("CREATOROPS_SOL_KEY") or getpass.getpass("Gateway key: ")


def append(path, row):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def fingerprint():
    def digest(file):
        with file.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    h = hashlib.sha256()
    for file in sorted((ROOT / "backend/src/creator_ops").rglob("*")):
        if file.suffix in (".py", ".yaml", ".md"):
            h.update(file.relative_to(ROOT).as_posix().encode())
            h.update(digest(file).encode())
    return {
        "backend": h.hexdigest(),
        "databases": {f.name: digest(f) for f in DBS},
        "runner": digest(Path(__file__)),
        "cohort": digest(Path(__file__).with_name("cohort.py")),
    }


class Meter(OpenAICompatibleChatClient):
    async def complete(self, request, **kwargs):
        t = time.perf_counter()
        call: dict[str, Any] = {}
        REQUESTS.get().append(call)
        try:
            result = await super().complete(request, **kwargs)
            call["usage"] = {k: v for k, v in result.usage.to_dict().items() if k != "cost_usd"}
            call["tools"] = [tc.name for tc in result.tool_calls]
            return result
        except BaseException as exc:
            call.update(error=type(exc).__name__, status=getattr(exc, "status_code", None))
            raise
        finally:
            call["elapsed_s"] = round(time.perf_counter() - t, 4)


async def request(http, job, block, w, start):
    measured = []
    token = REQUESTS.set(measured)
    record: dict[str, Any] = dict(id=job["id"], block=block, workers=w, requests=measured)
    t = time.perf_counter()
    record["offset_s"] = round(t - start, 5)
    try:
        async with asyncio.timeout(210):
            response = await http.post(
                "/api/assistant/ask", json=dict(creator_id=job["creator"], question=job["question"])
            )
        record["elapsed_s"] = round(time.perf_counter() - t, 5)
        record["http_status"] = response.status_code
        response.raise_for_status()
        raw = response.json()
        record.update(
            {
                k: raw[k]
                for k in (
                    "creator_id",
                    "answer_markdown",
                    "used_fallback",
                    "intent",
                    "tool_events",
                    "latency_ms",
                    "analysis_plans",
                    "data_source",
                )
            }
        )
        record["blocks"] = [v.get("rule") for v in raw["hook_blocks"]]
        record["service_tokens"] = raw["usage"]["total_tokens"]
        record["evidence"] = [
            {k: e.get(k) for k in ("operator", "evidence_id", "time_range", "summary", "cached")}
            for e in raw["data_evidences"]
        ]
        if raw["creator_id"] != job["creator"] or raw["data_source"] != "kuairec_real":
            raise ValueError("unexpected data scope")
    except Exception as exc:
        record.setdefault("elapsed_s", round(time.perf_counter() - t, 5))
        record["error"] = type(exc).__name__
    finally:
        REQUESTS.reset(token)
    return record


async def run(out, plan_only):
    manifest: dict[str, Any] = dict(
        **plan(),
        model=MODEL,
        transport="httpx.ASGITransport /api/assistant/ask",
        timeout=210,
        versions=fingerprint(),
    )
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "manifest.json"
    if dest.exists() and json.loads(dest.read_text(encoding="utf8")) != manifest:
        raise SystemExit("Manifest changed. Use a separate output directory.")
    save(dest, manifest)
    jobs = {j["id"]: j for j in manifest["jobs"]}
    if plan_only:
        print(manifest["stats"], len(jobs), "authors", flush=True)
        return
    result_path = out / "runs.jsonl"
    finished = load_rows(out / "blocks.jsonl")
    if len(load_rows(result_path)) != sum(r["count"] for r in finished):
        raise SystemExit("Incomplete performance block. Preserve it and use a separate directory.")
    if len(finished) == len(manifest["blocks"]):
        return
    credential = key()
    from creator_ops.api.main import create_app

    app = create_app()
    # Only the real /ask route is exercised. Avoid startup seeding, external vector stores and writes.
    with closing(readonly(0)) as p, closing(readonly(1)) as k:
        lock = threading.RLock()
        async with (
            httpx.AsyncClient(timeout=90) as remote,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost"
            ) as local,
        ):
            llm = Meter(MODEL, base_url=BASE, api_key=credential, http_client=remote)
            for b, block in enumerate(manifest["blocks"], 1):
                if b <= len(finished):
                    continue
                svc = CreatorAssistantService(
                    PlatformRepository(p),
                    PlatformRAGPipeline(p, db_lock=lock),
                    model=MODEL,
                    base_url=BASE,
                    llm_client=llm,
                    db_lock=lock,
                    kuairec_repo=KuaiRecRepository(k),
                )
                app.state.assistant_service = svc
                queue = iter(block["ids"])
                w = block["workers"]
                rows = []
                fatal = asyncio.Event()

                async def worker(queue, fatal, rows, b, w, t0):
                    for jid in queue:
                        if fatal.is_set():
                            return
                        r = await request(local, jobs[jid], b, w, t0)
                        rows.append(r)
                        append(result_path, r)
                        print(
                            "block",
                            b,
                            len(rows),
                            jid,
                            r["elapsed_s"],
                            r.get("error", "fallback" if r.get("used_fallback") else "ok"),
                            len(r["requests"]),
                            flush=True,
                        )
                        if any(c.get("status") in (401, 402, 403) for c in r["requests"]) or (
                            len(rows) >= 3 and all("error" in x for x in rows[-3:])
                        ):
                            fatal.set()

                utc = datetime.now(UTC).isoformat()
                t0 = time.perf_counter()
                await asyncio.gather(*(worker(queue, fatal, rows, b, w, t0) for _ in range(w)))
                duration = time.perf_counter() - t0
                if fatal.is_set() or len(rows) != len(block["ids"]):
                    raise SystemExit("Dispatch stopped, inspect sanitized records.")
                append(
                    out / "blocks.jsonl",
                    dict(block=b, workers=w, started=utc, elapsed_s=duration, count=len(rows)),
                )
                print("finished", b, duration, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    asyncio.run(run(args.out, args.plan_only))
