"""Frozen retrieval benchmark. Run from backend with python -m evals.run_holdout_v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from creator_ops.config import get_settings
from creator_ops.db.schema import init_db
from creator_ops.rag.ingestion import KnowledgeIndexer
from creator_ops.rag.ingestion.chunker import chunk_document
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker
from creator_ops.rag.pipeline import RAGPipeline
from creator_ops.rag.query import IdentityQueryPlanner, SynonymExpansionQueryPlanner
from creator_ops.rag.storage import ChunkFilter, MilvusChunkStore
from creator_ops.rag.types import DocumentInput, VideoMeta
from evals.datasets import EVAL_QUERIES
from evals.run_ablation import ABLATION_SPECS
from evals.run_holdout import dataset as previous_dataset

ROOT = Path(__file__).parent
DATA = ROOT / "datasets/holdout_v2.json"
SHA = "3cee9e5bac1bb9bafdb35fad69ae45cc411be4f3ff895e2b9180027137512705"
OUT = ROOT / "results" / "m6" / "holdout_v2"
SPECS = tuple(replace(s, config=replace(s.config, use_cache=False)) for s in ABLATION_SPECS)


def dataset() -> tuple[list[VideoMeta], list[DocumentInput], list[dict[str, Any]]]:
    raw = DATA.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Frozen v2 changed")
    videos, docs, prior = previous_dataset()
    seen = {q.query for q in EVAL_QUERIES} | {q["question"] for q in prior}
    cases = []
    for ep in json.loads(raw):
        v = ep["id"]
        src = ep["src"]
        videos.append(VideoMeta(v, ep["title"]))
        srt = "\n\n".join(
            f"{i}\n00:{i * 3:02}:00,000 --> 00:{i * 3:02}:20,000\n{src[k]}"
            for i, k in enumerate("ABCD", 1)
        )
        docs.extend(
            [
                DocumentInput(v + "_sub", v, "subtitle", srt, content_format="srt"),
                DocumentInput(v + "_qa", v, "approved_qa", src["Q"]),
                DocumentInput(v + "_note", v, "doc_note", src["N"]),
                DocumentInput(v + "_old", v, "resource_link", src["O"]),
                DocumentInput(
                    v + "_fix", v, "pinned_errata", src["F"], supersedes_doc_id=v + "_old"
                ),
            ]
        )
        mapping = {
            key: parent.parent_id
            for key, parent in zip(
                "ABCDQNOF", [p for doc in docs[-5:] for p in chunk_document(doc)[0]], strict=True
            )
        }
        for case in ep["questions"]:
            if case["text"] in seen or "O" in case["required"]:
                raise ValueError(case["id"])
            seen.add(case["text"])
            cases.append(
                dict(
                    id=case["id"],
                    episode=v,
                    scope=None if case["global"] else v,
                    question=case["text"],
                    gold=[mapping[k] for k in case["required"]],
                    errata="F" in case["required"],
                )
            )
    if len({q["id"] for q in cases}) != 192 or sum(bool(q["gold"]) for q in cases) != 144:
        raise ValueError("Wrong sample size")
    return videos, docs, cases


def score(q: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    gold = set(q["gold"])
    hits = row["parents"][:5]
    ranks = [i for i, p in enumerate(hits, 1) if p in gold]
    return dict(
        hit1=1 in ranks,
        rr5=1 / ranks[0] if ranks else 0.0,
        complete=bool(gold) and gold.issubset(hits),
        accepted=row["accepted"],
        mixed=q["scope"] is not None and any(v != q["scope"] for v in row["videos"][:5]),
        stale=any(d in row["stale_docs"] for d in row["docs"][:5]),
    )


def run(out: Path) -> None:
    import torch

    cfg = get_settings()
    videos, docs, cases = dataset()
    out.mkdir(exist_ok=False, parents=True)
    name = "holdout_v2_" + uuid4().hex
    store = MilvusChunkStore(
        uri=cfg.milvus_uri, collection_name=name, dim=cfg.embedding_dim, token=cfg.milvus_token
    )
    emb = Qwen3Embedder(
        cfg.embedding_model, dim=cfg.embedding_dim, device=cfg.model_device, dtype=cfg.model_dtype
    )
    rank = Qwen3Reranker(cfg.reranker_model, device=cfg.model_device, dtype=cfg.model_dtype)
    client = store._get_client()
    with tempfile.TemporaryDirectory() as tmp:
        conn = init_db(Path(tmp) / "test.sqlite")
        try:
            index = KnowledgeIndexer(conn, vector_store=store, embedder=emb)
            for video in videos:
                index.upsert_video(video)
            sizes = [index.index_document(d) for d in docs]
            client.flush(name)
            stale = sorted(
                {d.supersedes_doc_id for d in docs if d.supersedes_doc_id}
                | {d.doc_id for d in docs if d.status != "current"}
            )
            pipe = RAGPipeline(conn, vector_store=store, embedder=emb, reranker=rank)
            pipe.retrieve("warmup")
            meta = dict(
                utc=datetime.now(UTC).isoformat(),
                device=torch.cuda.get_device_name(),
                milvus=client.get_server_version(),
                videos=len(videos),
                documents=len(docs),
                parents=sum(x.parent_count for x in sizes),
                children=sum(x.child_count for x in sizes),
                sha256=SHA,
                embedding=emb.active_device,
                reranker=rank.active_device,
                torch=str(torch.__version__),
                models=[cfg.embedding_model, cfg.reranker_model],
                dtype=cfg.model_dtype,
                specs=[asdict(s) for s in SPECS],
            )
            print({k: v for k, v in meta.items() if k != "specs"}, flush=True)
            (out / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8"
            )
            with (out / "rows.jsonl").open("x", encoding="utf8") as log:
                for spec in SPECS:
                    planner = (
                        SynonymExpansionQueryPlanner()
                        if spec.use_synonym_expansion
                        else IdentityQueryPlanner()
                    )
                    pipe = RAGPipeline(
                        conn, vector_store=store, embedder=emb, reranker=rank, query_planner=planner
                    )
                    for q in cases:
                        filt = ChunkFilter(
                            video_id=q["scope"] if spec.use_video_filter else None,
                            status="current" if spec.use_status_filter else None,
                        )
                        res = pipe.retrieve(q["question"], chunk_filter=filt, config=spec.config)
                        row = dict(
                            mode=spec.name[:2],
                            id=q["id"],
                            accepted=res.has_sufficient_evidence,
                            parents=[c.parent_id for c in res.citations],
                            docs=[c.doc_id for c in res.citations],
                            videos=[c.video_id for c in res.citations],
                            stale_docs=stale,
                            scores=[c.rerank_score for c in res.citations],
                            queries=res.trace.executed_queries,
                            ms=res.trace.timings_ms,
                            channels=[
                                res.trace.dense_enabled,
                                res.trace.sparse_enabled,
                                res.trace.rerank_enabled,
                            ],
                        )
                        log.write(json.dumps(row, ensure_ascii=False) + "\n")
                        log.flush()
                    print(spec.name, flush=True)
        finally:
            conn.close()
            if client.has_collection(name):
                client.drop_collection(name)
            store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT if not OUT.exists() else OUT.parent / ("v2_" + uuid4().hex[:8]),
    )
    args = parser.parse_args()
    print(args.out, flush=True)
    run(args.out)
