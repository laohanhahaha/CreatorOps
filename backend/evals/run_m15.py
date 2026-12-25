"""Paired Agent experiments over a frozen holdout, without exposing gold labels to the model."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import threading
from contextlib import closing
from contextvars import ContextVar
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from creator_ops.config import get_settings
from evals.m13_runtime import Row, digest, live, readonly
from evals.m15_cases import OUT, build
from evals.run_m14_paired import (
    SearchPolicy,
    Transport,
    accounts,
    read_cases,
    require_historical_runtime,
    run_one,
)

FROZEN = "3589ff9755803386ae7252e5d9e0e0d507e6a0bc585a7472ff2e5419a5674ebe"
SEED = 1515
M15_POLICIES = tuple(p for p in SearchPolicy if p <= SearchPolicy.VERIFIED)
_statuses: ContextVar[list[int]] = ContextVar("http_statuses")


async def capture_status(response: httpx.Response) -> None:
    _statuses.get().append(response.status_code)


def load_holdout() -> list[Row]:
    cases = json.loads((OUT / "cases.json").read_text("utf8"))
    if digest(cases) != FROZEN or digest(build()) != FROZEN:
        raise ValueError("M15 cases changed")
    return cases


def policy_source() -> str:
    root = Path(__file__).resolve().parents[1] / "src" / "creator_ops"
    return digest(
        {
            p.relative_to(root).as_posix(): p.read_text("utf8")
            for module, ext in [
                ("graphs", "py"),
                ("nodes", "py"),
                ("retrieval", "py"),
                ("guards", "py"),
                ("platform_kb", "py"),
                ("platform_skills", "md"),
            ]
            for p in sorted((root / module).rglob("*." + ext))
        }
    )


def load_rows(log: Path) -> list[Row]:
    if not log.exists():
        return []
    rows = [json.loads(line) for line in log.read_text("utf8").splitlines()]
    if len(rows) != len({(r["id"], r["policy"]) for r in rows}):
        raise ValueError("Duplicate case and policy")
    return rows


def write_once(path: Path, data: object) -> None:
    if path.exists():
        if digest(json.loads(path.read_text("utf8"))) != digest(data):
            raise ValueError(f"{path.name} differs from existing run")
        return
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


async def run(
    out: Path,
    workers: int,
    limit: int | None = None,
    dev: SearchPolicy | None = None,
    priority: bool = False,
    evidence: bool = False,
    challenge: bool = False,
    case_ids: list[str] | None = None,
    rewrite: bool = False,
) -> None:
    require_historical_runtime()
    if not 1 <= workers <= 20 or (limit is not None and limit < 1):
        raise ValueError("Use 1–20 workers and a positive limit")
    if dev is not None and out.resolve() == OUT.resolve():
        raise ValueError("Use a separate output directory for M14 regression")
    cases = load_holdout() if dev is None else read_cases()
    policies = list(M15_POLICIES) if dev is None else [dev]
    if case_ids:
        if dev is None or len(set(case_ids)) != len(case_ids):
            raise ValueError("Use unique case IDs with --m14-policy")
        cases = [q for q in cases if q["id"] in case_ids]
        if len(cases) != len(case_ids):
            raise ValueError("Unknown M14 case ID")
    if rewrite and (dev is not None or evidence or priority or out.resolve() == OUT.resolve()):
        raise ValueError("Use --rewrite alone or with --challenge, in a new output directory")
    if evidence or challenge:
        if (
            dev is not None
            or priority
            or out.resolve() == OUT.resolve()
            or (evidence and challenge)
        ):
            raise ValueError("Use a separate output directory and a single experiment mode")
        policies = [SearchPolicy.ABSTAIN]
        if challenge:
            from evals.m16_cases import challenge_cases

            cases = challenge_cases()
            policies = [SearchPolicy.VERIFIED, SearchPolicy.ABSTAIN]
    if rewrite:
        policies = [SearchPolicy.REWRITE]
    out.mkdir(parents=True, exist_ok=True)
    log = out / "paired.jsonl"
    manifest = out / "manifest.json"
    rows = load_rows(log)
    done = {(r["id"], r["policy"]) for r in rows}
    order = [(q, p) for q in cases for p in policies]
    if not done.issubset({(q["id"], p.name) for q, p in order}) or (done and not manifest.exists()):
        raise ValueError("Unexpected experiment records")
    random.Random(SEED).shuffle(order)
    if priority:
        # Stable sort preserves the seeded order within each phase.
        def phase(item: tuple[Row, SearchPolicy]) -> int:
            q, p = item
            if p == SearchPolicy.VERIFIED:
                return 0 if q["id"] in {"h028", "h045", "h047"} else 1
            return {SearchPolicy.LEGACY: 2, SearchPolicy.ORIGINAL_RETRY: 3}.get(p, 4)

        order.sort(key=phase)
    todo = [(q, p) for q, p in order if (q["id"], p.name) not in done][:limit]
    if not todo:
        print("Already complete", len(done))
        return
    write_once(out / "cases.json", cases)
    pending = iter(todo)
    lock = threading.Lock()
    async with httpx.AsyncClient(
        event_hooks={"response": [capture_status]},
        timeout=httpx.Timeout(180, connect=30),
        limits=httpx.Limits(
            max_connections=workers, max_keepalive_connections=workers, keepalive_expiry=60
        ),
    ) as pool:
        registry = Transport(pool)
        with live() as (pipe, info):
            mapping = accounts(pipe.conn, cases)
            parents = [
                tuple(r)
                for r in pipe.conn.execute(
                    "SELECT parent_id,doc_id,content FROM platform_kb_parents ORDER BY parent_id"
                )
            ]
            if any(
                not any(doc == d and phrase in content for _, d, content in parents)
                for q in cases
                for doc, phrase in q["expected"].items()
            ):
                raise ValueError("Reference not found in live knowledge base")
            if dev is None and any(item["device_override"] for item in mapping.values()):
                raise ValueError("Missing exact creator match")
            profiles = [
                tuple(r) for r in pipe.conn.execute("SELECT * FROM creators ORDER BY creator_id")
            ]
            rules = [
                tuple(r)
                for r in pipe.conn.execute(
                    "SELECT * FROM platform_eligibility_rules ORDER BY rule_id"
                )
            ]
            spec = dict(
                **info,
                corpus=digest(parents),
                cases=digest(cases),
                accounts=digest(mapping),
                profiles=digest(profiles),
                rules=digest(rules),
                policy_source=policy_source(),
                config=asdict(replace(pipe.default_config, use_cache=False)),
                adaptive=pipe.adaptive_rerank,
                verify_evidence=pipe.verify_evidence,
                model=get_settings().llm_model,
                workers=workers,
                order_seed=SEED,
                policies=[p.name for p in policies],
                dataset="m16_challenge" if challenge else ("m15" if dev is None else "m14"),
            )
            if priority:
                spec["priority"] = "E5 previous failures, E5 rest, E0, E1, E2-E4 interleaved"
            write_once(out / "accounts.json", mapping)
            write_once(manifest, spec)
            print("Starting", len(todo), "pending, model", spec["model"], flush=True)
            with log.open("a", encoding="utf8") as stream:

                async def worker() -> None:
                    with closing(readonly()) as db:
                        for q, p in pending:
                            request = {k: q[k] for k in ("query", "id", "filt")}
                            for attempt in range(2):
                                statuses: list[int] = []
                                _statuses.set(statuses)
                                try:
                                    async with asyncio.timeout(480):
                                        row = await run_one(
                                            request,
                                            mapping[q["id"]],
                                            db,
                                            pipe,
                                            lock,
                                            registry,
                                            policy=p,
                                        )
                                except (TimeoutError, httpx.HTTPError) as exc:
                                    print(
                                        "Transport failure",
                                        q["id"],
                                        p.name,
                                        type(exc).__name__,
                                        statuses,
                                        flush=True,
                                    )
                                    if attempt == 0:
                                        await asyncio.sleep(3)
                                    continue
                                finally:
                                    with (out / "http.jsonl").open("a", encoding="utf8") as audit:
                                        audit.write(
                                            json.dumps(
                                                dict(
                                                    id=q["id"],
                                                    policy=p.name,
                                                    attempt=attempt + 1,
                                                    statuses=statuses,
                                                )
                                            )
                                            + "\n"
                                        )
                                if 402 in statuses:
                                    raise RuntimeError("HTTP 402: resume after billing is restored")
                                row["http_statuses"] = statuses
                                if row["fallback"] and not row["usage"]["total_tokens"]:
                                    print(
                                        "No model response",
                                        q["id"],
                                        p.name,
                                        row["retry_reasons"],
                                        flush=True,
                                    )
                                    if attempt == 0 and row["retry_reasons"]:
                                        await asyncio.sleep(12)
                                        continue
                                    return
                                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                                stream.flush()
                                done.add((q["id"], p.name))
                                if len(done) < 5 or len(done) % 10 == 0:
                                    print(
                                        len(done),
                                        "/",
                                        len(order),
                                        q["id"],
                                        p.name,
                                        row["searches"],
                                        row["latency_ms"],
                                        flush=True,
                                    )
                                break

                async with asyncio.TaskGroup() as tg:
                    for _ in range(workers):
                        tg.create_task(worker())
    if {(q["id"], p.name) for q, p in todo} - done:
        raise RuntimeError("Incomplete requests, rerun to resume")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--prioritize-e5", action="store_true")
    parser.add_argument(
        "--case-ids", nargs="+", help="Targeted M14 follow-up in separate output directory"
    )
    parser.add_argument("--evidence", action="store_true", help="M16 E6 on the M15 regression set")
    parser.add_argument("--challenge", action="store_true", help="M16 E5/E6 on new paired cases")
    parser.add_argument("--rewrite", action="store_true", help="E7 on regression or challenge cases")
    parser.add_argument(
        "--m14-policy",
        choices=[p.name for p in SearchPolicy],
        help="Optional development-set regression in a separate --out directory",
    )
    args = parser.parse_args()
    asyncio.run(
        run(
            args.out,
            args.workers,
            args.limit,
            SearchPolicy[args.m14_policy] if args.m14_policy else None,
            args.prioritize_e5,
            args.evidence,
            args.challenge,
            args.case_ids,
            args.rewrite,
        )
    )
