"""Interleave local retrieval configurations on frozen questions, with no generation."""

from __future__ import annotations

import argparse
import json
import random
import time
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path

from creator_ops.config import get_settings
from creator_ops.platform_kb import PlatformChunkFilter, PlatformRAGPipeline
from evals.creatorops_bench.runtime import (
    Row,
    digest,
    load_rows,
    pipeline,
    readonly,
    save,
    snapshot,
)
from evals.m13_runtime import RESULTS
from evals.run_m13_retrieval import allowed

OUT = RESULTS / "creatorops_rag"
M13 = RESULTS / "creatorops_m13"
M14 = RESULTS / "creatorops_m14"
M15 = RESULTS / "creatorops_m15"
SEED = 21573
ARMS = {
    "bm25": dict(enable_dense=False, enable_rerank=False),
    "dense": dict(enable_sparse=False, enable_rerank=False),
    "rrf_unscoped": dict(enable_rerank=False),
    "rrf": dict(enable_rerank=False),
    "rank30": dict(min_rerank_score=0.0),
    "fixed30": {},
    "fixed8": dict(rrf_top_k=8),
    "expand": {},
    "full": {},
}


def read(path: Path):
    return json.loads(path.read_text("utf8"))


def cases() -> dict[str, Row]:
    a, b = read(M13 / "retrieval_cases.json"), read(M15 / "cases.json")
    if (
        digest(a) != read(M13 / "retrieval_meta.json")["cases"]
        or digest(b) != read(M15 / "manifest.json")["cases"]
    ):
        raise ValueError("Frozen case digest mismatch")
    rows = a + b
    if len({q["id"] for q in rows}) != len({q["query"] for q in rows}) or len(rows) != len(
        {q["id"] for q in rows}
    ):
        raise ValueError("Repeated id or query")
    if any(q["filt"]["category"] or q["filt"]["categories"] for q in rows):
        raise ValueError("Do not supply oracle categories")
    return {q["id"]: q for q in rows}


def protocol(db, data: dict[str, Row]) -> Row:
    import torch

    cfg = get_settings()
    parent_rows = list(
        db.execute("SELECT parent_id,doc_id,content FROM platform_kb_parents ORDER BY parent_id")
    )
    children = [
        tuple(r)
        for r in db.execute(
            "SELECT child_id,status,text FROM platform_kb_children ORDER BY child_id"
        )
    ]
    if any(
        digest(children) != read(p)["children_sha256"]
        for p in (M13 / "retrieval_meta.json", M14 / "manifest.json", M15 / "manifest.json")
    ):
        raise ValueError("Platform KB drift")
    for q in data.values():
        for doc, text in q["expected"].items():
            if sum(d == doc and text in passage for _, d, passage in parent_rows) != 1:
                raise ValueError(f"Expected a unique evidence parent for {q['id']} {doc}")
    return dict(
        cases=digest(data),
        question_count=len(data),
        seed=SEED,
        documents=db.execute("SELECT count(*) FROM platform_kb_documents").fetchone()[0],
        parents=len(parent_rows),
        parents_hash=digest([tuple(r) for r in parent_rows]),
        children_sha256=digest(children),
        children=len(children),
        store="Exact cosine over local embeddings + SQLite FTS5",
        service=snapshot()["service"],
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        models=[cfg.embedding_model, cfg.reranker_model],
        dtype=cfg.model_dtype,
        torch=torch.__version__,
        config=asdict(replace(PlatformRAGPipeline(db).default_config, use_cache=False)),
        arms={
            k: dict(
                overrides=v,
                filtered=k != "rrf_unscoped",
                adaptive=k in ("expand", "full"),
                verify=k in ("expand", "full"),
                allow_retry=k == "full",
            )
            for k, v in ARMS.items()
        },
    )


def schedule(data: dict[str, Row]):
    rng = random.Random(SEED)
    keys = list(data)
    rng.shuffle(keys)
    for key in keys:
        order = list(ARMS)
        rng.shuffle(order)
        for arm in order:
            yield key, arm


def measure(q, arm, pipe) -> Row:
    scope = PlatformChunkFilter(**q["filt"])
    filt = scope if arm != "rrf_unscoped" else PlatformChunkFilter()
    config = replace(pipe.default_config, use_cache=False, **ARMS[arm])
    start = time.perf_counter()
    result = pipe.retrieve(q["query"], chunk_filter=filt, config=config, allow_retry=arm == "full")
    ms = round((time.perf_counter() - start) * 1000, 3)
    if (result.trace.dense_enabled, result.trace.sparse_enabled, result.trace.rerank_enabled) != (
        config.enable_dense,
        config.enable_sparse,
        config.enable_rerank,
    ):
        raise RuntimeError("Unexpected model fallback")
    return dict(
        id=q["id"],
        arm=arm,
        ms=ms,
        gate=result.has_sufficient_evidence,
        pairs=result.evidence["pairs"],
        expanded=result.evidence["expanded"],
        retried=result.evidence["retried"],
        parents=[r.parent_id for r in result.citations],
        outside=[r.parent_id for r in result.citations if not allowed(r, scope)],
        rerank=[r.rerank_score for r in result.citations],
    )


def run(out: Path):
    data = cases()
    path, log = out / "retrieval_manifest.json", out / "retrieval.jsonl"
    with closing(readonly(0)) as db:
        meta = protocol(db, data)
        if path.exists():
            if meta != read(path):
                raise ValueError("Different retrieval protocol, choose another --out")
        elif log.exists():
            raise ValueError("Missing manifest")
        else:
            save(path, meta)
        jobs = list(schedule(data))
        done = [(r["id"], r["arm"]) for r in load_rows(log)]
        if jobs[: len(done)] != done:
            raise ValueError("Long, incomplete or misordered retrieval history")
        if len(done) == len(jobs):
            return
        adaptive = pipeline(db, "exact")
        fixed = PlatformRAGPipeline(
            db,
            vector_store=adaptive.vector_store,
            embedder=adaptive.embedder,
            reranker=adaptive.reranker,
            adaptive_rerank=False,
            verify_evidence=False,
        )
        pipes = {a: adaptive if a in ("expand", "full") else fixed for a in ARMS}
        for a, p in pipes.items():
            measure(dict(query="创作中心", filt=dict(user_role="creator"), id="warmup"), a, p)
        print("Warmed", meta["device"], meta["models"], len(jobs), flush=True)
        with log.open("a", encoding="utf8") as f:
            for n, (key, arm) in enumerate(jobs[len(done) :], len(done) + 1):
                r = measure(data[key], arm, pipes[arm])
                f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
                f.flush()
                if n % 90 == 0:
                    print(n, len(jobs), flush=True)
        if protocol(db, data) != meta:
            raise ValueError("Changed runtime or corpus")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
