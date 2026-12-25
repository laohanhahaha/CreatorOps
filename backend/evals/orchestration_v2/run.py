"""Freeze offline first. Paid requests require explicit --live and an explicit model."""

import argparse
import asyncio
import json
import re
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import httpx

from creator_ops.config import get_settings
from evals import orchestration_ablation as legacy
from evals.creatorops_bench import runtime
from evals.orchestration_cases import probes
from evals.orchestration_v2 import cases, scoring
from evals.unified import catalog, live_spec

HERE = Path(__file__).parent
DATA = HERE / "dataset"
OUT = HERE.parent / "results" / "orchestration_v2"
PILOT = [
    "simple_1_1",
    "specialist_2_2",
    "parallel_2_1",
    "dependency_1_3",
    "escalation_3_2",
    "recovery_1_2",
    "memory_1_1",
    "conflict_1_2",
    "isolation_1_1",
]


def validate(rows):
    if len(rows) != 200 or len({x["case_id"] for x in rows}) != 200:
        raise ValueError("Missing or duplicate cases")
    if len({x["preconditions"]["creator_id"] for x in rows}) != 200:
        raise ValueError("Repeated primary creator")
    if len({tuple(t["q"] for t in x["conversation_history"]) for x in rows}) != 200:
        raise ValueError("Duplicate conversation")
    if (
        len({x["family"] for x in rows}) != 45
        or len({(x["family"], x["split"]) for x in rows}) != 45
    ):
        raise ValueError("Overlapping scenario families")
    with closing(runtime.readonly(0)) as kb:
        docs = {
            r[0]
            for r in kb.execute(
                "SELECT doc_id FROM platform_kb_documents WHERE status='current' AND user_role IN ('all','creator')"
            )
        }
    for x in rows:
        for t in x["conversation_history"]:
            if set(t["docs"]) - docs or not (t["values"] or t["patterns"]):
                raise ValueError(x["case_id"])
            for pattern in t["patterns"] + t.get("forbidden", []):
                re.compile(pattern)
    info = {}
    for split, ratio in [("dev", 4), ("holdout", 1)]:
        group = [x for x in rows if x["split"] == split]
        counts = Counter(r["category"] for r in group)
        if counts != {k: v * ratio // 5 for k, v in cases.QUOTAS.items()}:
            raise ValueError("Incorrect stratification")
        ts = [t for x in group for t in x["conversation_history"]]
        info[split] = dict(
            cases=len(group),
            categories=counts,
            turns=len(ts),
            references=sum(len(t["values"]) for t in ts),
            digest=runtime.digest(group),
        )
    return info


def freeze(folder=DATA):
    with closing(runtime.readonly(1)) as db:
        old = probes(db) + [live_spec(k, c) for k, _, c in catalog()]
        banned = {
            int(cid[10:])
            for x in old
            if (cid := (x.get("preconditions") or {}).get("creator_id", "")).startswith(
                "kr_author_"
            )
            and cid[10:].isdigit()
        }
        rows = cases.build(db, banned)
    info = validate(rows)
    manifest = folder / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text("utf8")) != info:
            raise ValueError("Frozen cases changed. Use a new version.")
        for split in info:
            load(split, folder)
    else:
        for split in info:
            path = folder / f"{split}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf8") as f:
                for row in rows:
                    if row["split"] == split:
                        print(json.dumps(row, ensure_ascii=False), file=f)
        runtime.save(manifest, info)
    print(info)


def load(split, folder=DATA):
    info = json.loads((folder / "manifest.json").read_text("utf8"))
    rows = runtime.load_rows(folder / f"{split}.jsonl")
    if runtime.digest(rows) != info[split]["digest"] or any(x["split"] != split for x in rows):
        raise ValueError("Unexpected dataset changes")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--complete-first",
        action="store_true",
        help="Resume in batches ordered by remaining arms per case",
    )
    parser.add_argument(
        "--check", action="store_true", help="One short provider availability check with --live"
    )
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--arms", default="ABCDEFGH")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument(
        "--repeat", type=int, default=1, help="Independent repetition index, starting at 1"
    )
    parser.add_argument("--mode", choices=["exact", "bm25"], default="exact")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    if (
        not args.arms
        or len(set(args.arms)) != len(args.arms)
        or set(args.arms) - legacy.ARMS.keys()
        or min(args.workers, args.repeat) < 1
        or args.retries < 0
    ):
        parser.error("Invalid arms, workers, retries or repeat index")
    if args.pilot and (args.split != "dev" or "F" not in args.arms):
        parser.error("Pilot requires F and development cases")
    rows = load(args.split)
    only = {("F", "OR2_" + cid) for cid in PILOT} if args.pilot else None
    args.out = args.out / args.split / args.arms / f"repeat_{args.repeat:02d}"
    config = get_settings()
    print(
        config.llm_model,
        args.out,
        len(only) if only else len(args.arms) * len(rows),
        "scheduled before resume",
    )
    if not args.live:
        return
    if (
        config.llm_model != "openai/gpt-6.1-sol"
        or not config.llm_base_url
        or not config.provider_key("OPENAI_API_KEY")
    ):
        parser.error(
            "Configure CREATOR_OPS_LLM_MODEL=openai/gpt-6.1-sol, CREATOR_OPS_LLM_BASE_URL and OPENAI_API_KEY"
        )
    if args.check:
        key = config.provider_key("OPENAI_API_KEY")
        try:
            with httpx.Client(timeout=35, limits=httpx.Limits(keepalive_expiry=60)) as client:
                for attempt in range(4):
                    try:
                        resp = client.post(
                            config.llm_base_url.rstrip("/") + "/chat/completions",
                            headers={"Authorization": "Bearer " + key},
                            timeout=35,
                            json={
                                "model": "gpt-6.1-sol",
                                "messages": [{"role": "user", "content": "Reply OK"}],
                                "max_tokens": 32,
                                "stream": True,
                                "stream_options": {"include_usage": True},
                            },
                        )
                        break
                    except (httpx.ConnectError, httpx.ConnectTimeout):
                        if attempt == 3:
                            raise
                        time.sleep(3)
                else:
                    return
                print("HTTP", resp.status_code, "retry-after", resp.headers.get("retry-after"))
                if resp.is_success:
                    print("Valid stream:", any("choices" in line for line in resp.iter_lines()))
                else:
                    error = resp.read().decode(errors="replace").replace(key, "[redacted]")
                    print(re.sub(r"sk-[a-zA-Z0-9-]+", "[redacted]", error[:250]))
        except httpx.HTTPError as exc:
            print(type(exc).__name__)
        return
    protocol = dict(
        dataset=runtime.digest(rows),
        split=args.split,
        scorer=runtime.digest(Path(scoring.__file__).read_text("utf8")),
        runner=runtime.digest(Path(legacy.__file__).read_text("utf8")),
        snapshot=runtime.snapshot(),
    )

    async def execute():
        batches = [only]
        path = args.out / "paired_runs.jsonl"
        if args.complete_first and not args.pilot:
            existing = legacy.canonical(runtime.load_rows(path))
            counts = Counter(i for (_, i), r in existing.items() if not legacy.interrupted(r))
            order = sorted(
                (r["case_id"] for r in rows if counts[r["case_id"]] < len(args.arms)),
                key=lambda i: -counts[i],
            )
            batches = [
                {(a, i) for a in args.arms for i in order[j : j + 40]}
                for j in range(0, len(order), 40)
            ]
        for batch in batches:
            before = path.stat().st_size if path.exists() else 0
            await legacy.run(
                args,
                selected=rows,
                arms=args.arms,
                scorer=scoring.grade,
                repeat=args.repeat,
                protocol=protocol,
                only=batch,
            )
            if not path.exists() or path.stat().st_size == before:
                break
            last = runtime.load_rows(path)[-max(12, args.workers * 2) :]
            if any(
                code in (401, 402, 403) for r in last for code in r.get("provider_errors", [])
            ) or all(legacy.interrupted(r) for r in last):
                break

    asyncio.run(execute())


if __name__ == "__main__":
    main()
