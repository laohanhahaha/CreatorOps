"""Paired live retrieval with alternating order, actual reranked counts, no category oracle or cache."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

from creator_ops.platform_kb import PlatformChunkFilter, PlatformRAGPipeline
from creator_ops.platform_kb.types import PlatformCitation, expand_role_scopes, version_to_code
from evals.m13_runtime import OUT, Row, digest, live


def allowed(ref: PlatformCitation, f: PlatformChunkFilter) -> bool:
    v = version_to_code(f.client_version, default=0)
    return (
        ref.status == "current"
        and ref.client_platform in ("all", f.client_platform)
        and ref.user_role in expand_role_scopes(f.user_role)
        and version_to_code(ref.min_client_version, default=0)
        <= v
        <= version_to_code(ref.max_client_version, default=999999999)
        and ref.effective_from <= (f.effective_on or "") <= (ref.effective_to or "9999-12-31")
    )


def evaluate(q: Row, pipe: PlatformRAGPipeline) -> Row:
    gold = q["expected"]
    filt = PlatformChunkFilter(**q["filt"])
    t0 = time.perf_counter()
    r = pipe.retrieve(
        q["query"], chunk_filter=filt, config=replace(pipe.default_config, use_cache=False)
    )
    ms = round((time.perf_counter() - t0) * 1000, 2)
    found = {
        c.doc_id for c in r.citations if c.doc_id in gold and gold[c.doc_id] in c.parent_content
    }
    hits = [
        i
        for i, c in enumerate(r.citations, 1)
        if c.doc_id in gold and gold[c.doc_id] in c.parent_content
    ]
    return dict(
        id=q["id"],
        group=q["group"],
        ms=ms,
        accepted=r.has_sufficient_evidence,
        gold=list(gold),
        found=sorted(found),
        complete=bool(gold) and set(gold) == found,
        hit1=1 in hits,
        rr=1 / hits[0] if hits else 0,
        docs=[c.doc_id for c in r.citations],
        parents=[c.parent_id for c in r.citations],
        wrong=[c.doc_id for c in r.citations if not allowed(c, filt)],
        timings=r.trace.timings_ms,
        evidence=r.evidence,
    )


def run(out: Path = OUT) -> None:
    cases = json.loads((out / "retrieval_cases.json").read_text(encoding="utf8"))
    meta = out / "retrieval_meta.json"
    log = out / "retrieval.jsonl"
    done = (
        {(r["id"], r["arm"]) for r in map(json.loads, log.read_text(encoding="utf8").splitlines())}
        if log.exists()
        else set()
    )
    with live() as (pipe, info), log.open("a", encoding="utf8") as f:
        manifest = dict(
            **info,
            cases=digest(cases),
            config=asdict(replace(pipe.default_config, use_cache=False)),
            order_seed=1312,
        )
        if meta.exists() and json.loads(meta.read_text(encoding="utf8")) != manifest:
            raise ValueError("Manifest changed, use fresh output directory")
        meta.write_text(json.dumps(manifest, indent=2), encoding="utf8")
        fixed = PlatformRAGPipeline(
            pipe.conn,
            vector_store=pipe.vector_store,
            embedder=pipe.embedder,
            reranker=pipe.reranker,
            adaptive_rerank=False,
            verify_evidence=False,
        )
        arms = [("fixed30", fixed), ("adaptive", pipe)]
        random.Random(1312).shuffle(cases)
        for i, q in enumerate(cases):
            for label, p in arms[:: 1 if i % 2 else -1]:
                if (q["id"], label) in done:
                    continue
                r = evaluate(q, p)
                f.write(json.dumps(dict(**r, arm=label), ensure_ascii=False) + "\n")
                f.flush()
            if (i + 1) % 25 == 0:
                print(i + 1, flush=True)


if __name__ == "__main__":
    run()
