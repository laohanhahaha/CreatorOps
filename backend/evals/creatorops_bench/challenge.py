"""Replay paired drafts through production comparison and verification, offline."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
from contextlib import closing
from pathlib import Path

from creator_ops.data_sources import KuaiRecRepository
from creator_ops.graphs import CreatorAssistantService
from creator_ops.graphs.verification_subgraph import get_verification_subgraph
from creator_ops.models import MockChatClient
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from creator_ops.state import extract_integers
from evals.creatorops_bench.challenge_set import ROOT, SPLITS
from evals.creatorops_bench.runtime import Row, cases, digest, readonly, save, snapshot
from evals.creatorops_bench.scoring import supported


def wilson(success: int, n: int) -> list[float]:
    """Approximate 95% interval, one observation per author for each reported rate."""
    z = 1.959963984540054
    center = (success + z * z / 2) / (n + z * z)
    half = z * math.sqrt(success * (n - success) / n + z * z / 4) / (n + z * z)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def summarize(rows: list[Row]) -> Row:
    n = len(rows)
    if not n or len({x["creator"] for x in rows}) != n:
        raise ValueError("Expected one independent pair per distinct author")
    allow = [r["valid"]["outcome"] == "approved" for r in rows]
    block = [r["invalid"]["outcome"] == "revise" for r in rows]
    both = sum(a and b for a, b in zip(allow, block, strict=True))
    return dict(
        pairs=n,
        correct=sum(allow) + sum(block),
        drafts=2 * n,
        pair_pass=both,
        pair_pass_ci95=wilson(both, n),
        missed=n - sum(block),
        false_block=n - sum(allow),
        block_both=sum(not a and b for a, b in zip(allow, block, strict=True)),
        allow_both=sum(a and not b for a, b in zip(allow, block, strict=True)),
    )


def grouped(rows: list[Row]) -> Row:
    return {
        **summarize(rows),
        **{
            key: {
                v: summarize([r for r in rows if r[key] == v])
                for v in sorted({r[key] for r in rows})
            }
            for key in ("family", "metric", "style")
        },
    }


def read_pairs() -> Row:
    fixture = json.loads((ROOT / "pairs.json").read_text("utf8"))
    rows = fixture["pairs"]
    if digest(rows) != fixture["fingerprint"]:
        raise ValueError("Edited fixture")
    if len({r["creator"] for r in rows}) != len(rows) or {c["creator"] for c in cases()} & {
        r["creator"] for r in rows
    }:
        raise ValueError("Overlapping authors")
    if len({r["id"] for r in rows}) != len(rows) or any(r["valid"] == r["invalid"] for r in rows):
        raise ValueError("Duplicate items")
    return fixture


async def measure(service: CreatorAssistantService, row: Row) -> Row:
    creator = row["creator"]
    ctx, _, _ = service._prepare_runtime(
        row["question"], creator_id=creator, as_of_date="2020-09-05"
    )
    resolved = service.data_router.resolve_creator(creator, as_of_date=ctx.as_of_date)
    evidences = []
    for ref in [row["ref"], row["alternative"]]:
        if not ref:
            continue
        window = ref["current"]
        args = dict(
            metrics=[row["turn"]["metric"]],
            time_range=dict(
                type="absolute", start_date=window["start_date"], end_date=window["end_date"]
            ),
        )
        _, ev, _ = service.analytics_engine.compare_periods(
            args, resolved, evidence_seq=len(evidences) + 1
        )
        if not supported([ev.to_dict()], creator, row["turn"], ref):
            raise ValueError(
                f"Evidence disagrees with independent SQL at {row['id']}, {ev.evidence_id}"
            )
        evidences.append(ev.to_dict())
    result = {k: row[k] for k in ("id", "creator", "family", "style", "split")}
    result["metric"] = row["turn"]["metric"]
    result["evidence"] = digest(
        [
            [
                e["time_range"],
                e["summary"]["sample_videos"],
                e["summary"]["comparison"]["metric_changes"],
            ]
            for e in evidences
        ]
    )
    # A pair differs only in the submitted claim/binding. No labels or future turns in verifier input.
    for key in ("valid", "invalid"):
        text = row[key]
        sub = dict(
            intent="data_analysis",
            answer_markdown=text,
            evidence_ids=sorted(set(re.findall(r"\[(E\d+)\]", text))),
        )
        state = await get_verification_subgraph().ainvoke(
            dict(
                question=row["question"],
                submission=sub,
                data_evidences=evidences,
                analytics_counters={"data_query_called": len(evidences)},
                verified_numbers=sorted(
                    extract_integers(
                        json.dumps([e["summary"] for e in evidences], ensure_ascii=False)
                    )
                ),
            ),
            context=ctx,
        )
        v = state["verdict"]
        if v["outcome"] not in {"approved", "revise"}:
            raise ValueError(f"Unexpected verdict {v['outcome']} at {row['id']}")
        result[key] = dict(outcome=v["outcome"], rules=[i["rule"] for i in v["violations"]])
    return result


def paired(before: Row, after: Row, split: str) -> Row:
    if before["fixture"] != after["fixture"]:
        raise ValueError("Mismatched fixtures")

    def index(run: Row) -> dict[str, Row]:
        rows = [r for r in run["results"] if r["split"] == split]
        keyed = {r["id"]: r for r in rows}
        if len(rows) != len(keyed):
            raise ValueError("Duplicate pair IDs")
        return keyed

    a, b = index(before), index(after)
    if (
        not a
        or a.keys() != b.keys()
        or any(
            a[i]["evidence"] != b[i]["evidence"] or a[i]["creator"] != b[i]["creator"] for i in a
        )
    ):
        raise ValueError("Different authors, evidence or pair IDs")

    def passes(r: Row) -> bool:
        return r["valid"]["outcome"] == "approved" and r["invalid"]["outcome"] == "revise"

    return dict(
        before=grouped(list(a.values())),
        after=grouped(list(b.values())),
        improved=[i for i in a if not passes(a[i]) and passes(b[i])],
        regressed=[i for i in a if passes(a[i]) and not passes(b[i])],
        remaining=[i for i in b if not passes(b[i])],
    )


async def run(stage: str, out: Path) -> None:
    fixture = read_pairs()
    current = snapshot()
    if any(fixture[k] != current[k] for k in ("db", "cases")):
        raise ValueError("Inputs changed")
    target = out / f"{stage}.json"
    if target.exists() and stage in ("before", "after"):
        raise FileExistsError("Do not overwrite frozen results. Use --stage replay or a new --out.")
    splits = ["dev"] if stage == "dev" else list(SPLITS)
    with closing(readonly(0)) as p, closing(readonly(1)) as k:
        llm = MockChatClient([])
        service = CreatorAssistantService(
            PlatformRepository(p),
            PlatformRAGPipeline(p),
            llm_client=llm,
            kuairec_repo=KuaiRecRepository(k),
        )
        results = [
            await measure(service, row) for row in fixture["pairs"] if row["split"] in splits
        ]
        if llm.requests or snapshot() != current:
            raise RuntimeError("Unexpected model dependency or code/data change while evaluating")
    log = dict(
        snapshot=current,
        fixture=fixture["fingerprint"],
        runner=digest(Path(__file__).read_text("utf8")),
        results=results,
    )
    save(target, log)
    if stage in ("before", "dev"):
        print("dev", summarize([r for r in results if r["split"] == "dev"]))
        return
    source = out / "before.json"
    if not source.exists():
        source = ROOT / "before.json"
    before = json.loads(source.read_text("utf8"))
    report = dict(
        before=before["snapshot"],
        after=current,
        fixture=fixture["fingerprint"],
        **{s: paired(before, log, s) for s in splits},
    )
    save(out / f"{stage}_summary.json", report)
    for s in splits:
        print(
            s,
            {
                arm: {k: v for k, v in report[s][arm].items() if not isinstance(v, dict)}
                for arm in ("before", "after")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["before", "dev", "after", "replay"], default="replay")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    asyncio.run(run(args.stage, args.out))
