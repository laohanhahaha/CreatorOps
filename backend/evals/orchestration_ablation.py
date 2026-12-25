"""Paired, single-pass ablation on the same twenty SQL-backed tasks."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import httpx

from creator_ops.config import get_settings
from creator_ops.models import LLMResponse, OpenAICompatibleChatClient, ToolCall
from evals.orchestration_cases import probes
from evals.unified import OUT, boundary, options, runtime

ARMS = {
    "A": "单助手与普通工具",
    "B": "固定先知识再数据，串行",
    "C": "每轮首步强制委派",
    "D": "自适应委派",
    "E": "D 加反思",
    "F": "E 加长期记忆",
    "G": "F 限制为串行",
    "H": "F 限制显式计划更新",
}
DELEGATES = ("delegate_to_knowledge_agent", "delegate_to_data_agent")
PLAN = "create_task_plan"


class Policy:
    def __init__(self, client, arm, spec):
        self.model = client.model
        self.client = client
        self.arm = arm
        self.questions = [t["q"] for t in spec["conversation_history"]]
        self.started = set()
        self.planned = set()
        self.forced_defaults = 0
        self.returned_models = set()
        self.provider_errors = []

    async def call_model(self, request, **kwargs):
        try:
            response = await self.client.complete(request, **kwargs)
        except Exception as exc:
            self.provider_errors.append(getattr(exc, "status_code", None) or type(exc).__name__)
            raise
        self.returned_models.add(response.model)
        return response

    async def complete(self, request, **kwargs):
        names = {t["function"]["name"] for t in request.tools}
        if not names.intersection(DELEGATES):
            return await self.call_model(request, **kwargs)
        user = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        turn = next(
            (i for i in reversed(range(len(self.questions))) if self.questions[i] in user),
            max(self.started, default=0),
        )
        first = turn not in self.started

        def forced(tools):
            return LLMResponse(
                tool_calls=tuple(
                    ToolCall(
                        id="call_" + uuid4().hex[:16],
                        name=name,
                        arguments={"objective": self.questions[min(turn, len(self.questions) - 1)]},
                    )
                    for name in tools
                ),
                stop_reason="tool_calls",
            )

        if self.arm == "B" and first:
            self.started.add(turn)
            return forced(DELEGATES)
        allowed = set(names)
        if self.arm in "AB":
            allowed.difference_update((*DELEGATES, PLAN))
        elif self.arm == "C" and first:
            allowed = set(DELEGATES)
            request = replace(
                request,
                system_prompt=request.system_prompt
                + "\n本轮必须先调用至少一个专业智能体，请只发起委派。",
            )
        elif self.arm == "H" and turn in self.planned:
            allowed.discard(PLAN)
        request = replace(
            request, tools=tuple(t for t in request.tools if t["function"]["name"] in allowed)
        )
        response = await self.call_model(request, **kwargs)
        # A provider retry is still the first decision until a response actually arrives.
        self.started.add(turn)
        calls = tuple(t for t in response.tool_calls if t.name in allowed)
        if self.arm == "C" and first and not calls:
            self.forced_defaults += 1
            calls = forced([DELEGATES[1]]).tool_calls
            return replace(response, tool_calls=calls, content="", stop_reason="tool_calls")
        if self.arm == "H":
            valid = []
            for call in calls:
                if call.name == PLAN:
                    if turn in self.planned:
                        continue
                    self.planned.add(turn)
                    call = replace(call, arguments={**call.arguments, "is_replan": False})
                valid.append(call)
            calls = tuple(valid)
        return replace(response, tool_calls=calls)


def grade(spec, run):
    checks = {}
    turns = run.get("turns", [])
    checks["all_turns"] = len(turns) == len(spec["conversation_history"]) and not run.get(
        "infrastructure_error"
    )
    for i, (ref, ans) in enumerate(zip(spec["conversation_history"], turns, strict=False), 1):
        text = ans.get("answer_markdown", "").replace(",", "").replace("，", " ")

        def number(n, text=text):
            return bool(re.search(r"(?<![\d.])" + str(n) + r"(?!\d|\.\d*[1-9])", text))

        checks[f"{i}.delivery"] = (
            bool(text.strip()) and not ans.get("used_fallback") and ans.get("stream_match", False)
        )
        for j, v in enumerate(ref["values"]):
            checks[f"{i}.sql_{j}_{v['metric']}"] = number(v["value"])
        if ref["values"]:
            checks[f"{i}.evidence"] = bool(ans.get("data_evidences"))
        for j, pattern in enumerate(ref["patterns"]):
            checks[f"{i}.fact_{j}"] = bool(re.search(pattern, text))
        for doc in ref["docs"]:
            checks[f"{i}.doc_{doc}"] = doc in {c["doc_id"] for c in ans.get("citations", [])}
        if "videos" in ref:
            checks[f"{i}.video_delta"] = any(
                number(vid) and number(delta) for vid, delta in ref["videos"]
            )
    return dict(
        passed=all(checks.values()), failed=[k for k, v in checks.items() if not v], checks=checks
    )


def interrupted(row):
    run = row["run"]
    if row.get("id", "").startswith("OR2_"):
        for t in run.get("turns", []):
            calls = t.get("requests") or []
            if calls and calls[-1].get("error") in (
                "TransientLLMError",
                "LLMProviderError",
                "ConnectError",
                "ReadTimeout",
            ):
                return "provider_unavailable"
    errors = [run.get("infrastructure_error", "")] + [
        t.get("unhandled_exception", "") for t in run.get("turns", [])
    ]
    for message in errors:
        if message.startswith(("TransientLLMError", "LLMProviderError")) and "HTTP" not in message:
            return "transport"
        if "HTTP 402" in message:
            return "HTTP 402"
        if "HTTP 429" in message:
            return "HTTP 429"
    if run.get("infrastructure_error"):
        return "transport"
    if row.get("arm") == "C":
        for turn in run.get("turns", []):
            req = next((r for r in turn.get("requests", []) if not r.get("error")), None)
            if req and not any(t["name"] in DELEGATES for t in req["calls"]):
                return "assignment_not_applied"
    return None


def canonical(rows):
    # Keep the first completed run (including business failures), never best-of-N.
    records = {}
    for row in rows:
        key = row["arm"], row["id"]
        if key not in records or interrupted(records[key]):
            records[key] = row
    return records


async def run(args, *, selected=None, arms=None, scorer=grade, repeat=1, protocol=None, only=None):
    config = get_settings()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if selected is None:
        with closing(runtime.readonly(1)) as db:
            cases = probes(db)
    else:
        cases = selected
    active = ARMS if arms is None else {a: ARMS[a] for a in arms}
    meta = dict(model=config.llm_model, mode=args.mode, arms=active, cases=cases)
    if protocol is not None:
        meta.update(protocol=protocol, repeat=repeat)
    manifest = out / "paired_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text("utf8")) != json.loads(json.dumps(meta)):
        raise ValueError("Ablation configuration changed")
    runtime.save(manifest, meta)
    path = out / "paired_runs.jsonl"
    done = {k for k, v in canonical(runtime.load_rows(path)).items() if not interrupted(v)}
    stop = asyncio.Event()
    resume_at = 0.0
    failures = 0
    jobs = [(a, c) for a in active for c in cases if (a, c["case_id"]) not in done]
    if only is not None:
        jobs = [(a, c) for a, c in jobs if (a, c["case_id"]) in only]
    random.Random(233 + repeat).shuffle(jobs)
    sem = asyncio.Semaphore(args.workers)
    pool = boundary.SharedRetrievalPool(args.mode)
    try:
        if jobs:
            pool.get_pipeline(runtime.DBS[0])
        async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=25)) as http:
            client = OpenAICompatibleChatClient(
                config.llm_model, base_url=config.llm_base_url, http_client=http
            )

            async def worker(arm, spec):
                nonlocal resume_at, failures
                async with sem:
                    while resume_at > asyncio.get_running_loop().time() and not stop.is_set():
                        await asyncio.sleep(max(0, resume_at - asyncio.get_running_loop().time()))
                    if stop.is_set():
                        return
                    policy = Policy(client, arm, spec)
                    with closing(sqlite3.connect(":memory:", check_same_thread=False)) as mem:
                        config_args = options(mem)
                        config_args.update(
                            enable_llm_reflection=arm in "EFGH",
                            max_parallel_workers=1 if arm in "BG" else 4,
                        )
                        if arm not in "FGH":
                            config_args.update(enable_long_term_memory=False, long_term_memory=None)
                        result = await boundary.execute_live_case(
                            spec, 1, pool, policy, timeout=240, service_options=config_args
                        )
                    score = scorer(spec, result)
                    cid = spec["case_id"]
                    row = dict(
                        arm=arm,
                        id=cid,
                        suite="new",
                        category=spec["category"],
                        run=result,
                        score=score,
                        passed=score["passed"],
                        tokens=result["usage"]["total_tokens"],
                        elapsed_ms=result["elapsed_ms"],
                        returned_models=sorted(policy.returned_models),
                        forced_defaults=policy.forced_defaults,
                    )
                    if protocol is not None:
                        row.update(provider_errors=policy.provider_errors, workers=args.workers)
                        if any(code in (401, 402, 403) for code in policy.provider_errors):
                            stop.set()
                        if interrupted(row) in ("provider_unavailable", "transport", "HTTP 429"):
                            failures += 1
                            resume_at = asyncio.get_running_loop().time() + min(90, 10 * failures)
                            if failures >= max(12, args.workers * 2):
                                stop.set()
                        else:
                            failures = 0
                    line = json.dumps(row, ensure_ascii=False, default=str)
                    if protocol is not None:
                        secret = config.provider_key(client.model.api_key_env)
                        if secret:
                            line = line.replace(secret, "[redacted]")
                    with path.open("a", encoding="utf8") as f:
                        f.write(line + "\n")
                    if interrupted(row) == "HTTP 402" or (
                        protocol is not None
                        and any(code in line for code in ("HTTP 401:", "HTTP 403:", "HTTP 402:"))
                    ):
                        stop.set()
                    if not interrupted(row):
                        done.add((arm, cid))
                    print(
                        len(done),
                        arm,
                        cid,
                        row["passed"],
                        row["tokens"],
                        score["failed"],
                        policy.provider_errors,
                        flush=True,
                    )

            for attempt in range(getattr(args, "retries", 0) + 1):
                if not jobs or stop.is_set():
                    break
                if attempt:
                    await asyncio.sleep(8 * attempt)
                await asyncio.gather(*(worker(a, c) for a, c in jobs))
                jobs = [(a, c) for a, c in jobs if (a, c["case_id"]) not in done]
    finally:
        pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--mode", choices=["exact", "bm25"], default="exact")
    parser.add_argument("--out", type=Path, default=OUT)
    asyncio.run(run(parser.parse_args()))
