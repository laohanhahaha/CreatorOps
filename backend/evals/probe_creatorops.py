"""Read-only CreatorOps retrieval experiment. Run from backend via python -m evals.probe_creatorops."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

from creator_ops.config import get_settings
from creator_ops.platform_kb import PlatformChunkFilter, PlatformMilvusStore, PlatformRAGPipeline
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker
from evals.creatorops_datasets import PLATFORM_KB_EVAL_QUERIES
from evals.run_creatorops_ablation import ABLATION_CONFIGS, _build_filter

ROOT = Path(__file__).parent / "results" / "creatorops_probe"
Row = dict[str, Any]


def cases() -> list[Row]:
    # M12 gold is at document level. New diagnostics require an excerpt from each labeled source.
    items: list[Row] = [
        dict(
            id=q.query_id,
            query=q.query,
            expected=dict.fromkeys(q.expected_doc_ids, ""),
            forbidden=list(q.forbidden_doc_ids),
            filt=asdict(_build_filter(q, use_meta=True)),
            group="M12",
        )
        for q in PLATFORM_KB_EVAL_QUERIES
    ]
    for q in json.loads((ROOT / "questions.json").read_text(encoding="utf8")):
        filt = PlatformChunkFilter(
            client_platform=q["client"],
            client_version=q["version"],
            user_role=q["role"],
            effective_on="2026-12-18",
        )
        items.append(
            dict(
                id=q["id"],
                query=q["query"],
                expected=q["expected"],
                forbidden=[],
                filt=asdict(filt),
                group="probe",
            )
        )
    assert len({item["id"] for item in items}) == len(items)
    return items


def summary(rows: list[Row]) -> Row:
    yes = [r for r in rows if r["gold"]]
    no = [r for r in rows if not r["gold"]]
    multi = [r for r in rows if len(r["gold"]) > 1]
    return dict(
        n=len(rows),
        answerable=len(yes),
        doc_hit1=sum(r["hit"] for r in yes),
        all_found=sum(r["complete"] for r in yes),
        all_found_accepted=sum(r["complete"] and r["accepted"] for r in yes),
        multi_full=sum(r["complete"] and r["accepted"] for r in multi),
        multi=len(multi),
        unanswerable=len(no),
        false_accept=sum(r["accepted"] for r in no),
        forbidden=sum(r["wrong"] for r in rows),
        p50_ms=round(median(r["ms"] for r in rows), 2),
        median_pool=median(r["pool"] for r in rows),
    )


def run(out: Path) -> None:
    import torch

    current = cases()
    cfg = get_settings()
    conn = sqlite3.connect(cfg.resolved_sqlite_path().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    store = PlatformMilvusStore(
        uri=cfg.milvus_uri,
        collection_name=cfg.platform_milvus_collection,
        dim=cfg.embedding_dim,
        token=cfg.milvus_token,
    )
    try:
        sql_rows = list(
            conn.execute("SELECT child_id,status,text FROM platform_kb_children ORDER BY child_id")
        )
        milvus = store._get_client()
        ids = milvus.query(
            collection_name=cfg.platform_milvus_collection,
            filter="",
            output_fields=["child_id", "status"],
            limit=4096,
        )
        if {(r["child_id"], r["status"]) for r in ids} != {(r[0], r[1]) for r in sql_rows}:
            raise ValueError("Local KB mismatch")
        emb = Qwen3Embedder(
            cfg.embedding_model,
            dim=cfg.embedding_dim,
            device=cfg.model_device,
            dtype=cfg.model_dtype,
            max_length=cfg.embedding_max_length,
        )
        rr = Qwen3Reranker(
            cfg.reranker_model,
            device=cfg.model_device,
            dtype=cfg.model_dtype,
            max_length=cfg.reranker_max_length,
        )
        pipe = PlatformRAGPipeline(conn, adaptive_rerank=False, verify_evidence=False, vector_store=store, embedder=emb, reranker=rr)
        base = ABLATION_CONFIGS[-1].retrieval
        configs = {
            "bm25": ABLATION_CONFIGS[0].retrieval,
            "dense": ABLATION_CONFIGS[1].retrieval,
            "rrf": ABLATION_CONFIGS[2].retrieval,
            "full": base,
            "small": replace(base, rrf_top_k=8),
        }
        pipe.retrieve(
            "预热查询 创作中心", chunk_filter=PlatformChunkFilter(user_role="creator"), config=base
        )
        out.mkdir(parents=True, exist_ok=True)
        info = dict(
            utc=datetime.now(UTC).isoformat(),
            device=torch.cuda.get_device_name(),
            embedding=emb.active_device,
            reranker=rr.active_device,
            milvus=milvus.get_server_version(),
            models=[cfg.embedding_model, cfg.reranker_model],
            children=len(ids),
            children_sha256=hashlib.sha256(
                json.dumps([tuple(r) for r in sql_rows]).encode()
            ).hexdigest(),
            cases_sha256=hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest(),
            configs={k: asdict(v) for k, v in configs.items()},
        )
        results: dict[str, Row] = {}
        with (out / "retrieval.jsonl").open("x", encoding="utf8") as f:
            (out / "metadata.json").write_text(json.dumps(info, indent=2), encoding="utf8")
            for group in ("M12", "probe"):
                # Same trust boundaries in all arms. Only the pre-labeled category is toggled.
                arms = ["bm25_labeled", "full_labeled"] if group == "M12" else []
                arms += [*configs, "split"] if group == "probe" else list(configs)
                for arm in arms:
                    rows = []
                    rc = configs.get(arm.removesuffix("_labeled"), base)
                    for q in current:
                        if q["group"] != group:
                            continue
                        filt = PlatformChunkFilter(**q["filt"])
                        if not arm.endswith("_labeled"):
                            filt = replace(filt, category=None)
                        text = q["query"]
                        parts = (
                            [s + "？" for s in text.split("？") if s] if arm == "split" else [text]
                        )
                        # Split obvious two-question inputs, give each part two slots, total <=5.
                        hits = [pipe.retrieve(part, chunk_filter=filt, config=rc) for part in parts]
                        citations = []
                        seen = set()
                        for rank in range(5):
                            for h in hits:
                                if rank < len(h.citations) and len(citations) < 5:
                                    c = h.citations[rank]
                                    if c.parent_id not in seen:
                                        citations.append(c)
                                        seen.add(c.parent_id)
                        docs = [c.doc_id for c in citations]
                        expected = q["expected"]
                        matched = [
                            doc
                            for doc, phrase in expected.items()
                            if any(
                                c.doc_id == doc and phrase in c.parent_content for c in citations
                            )
                        ]
                        row = dict(
                            group=group,
                            arm=arm,
                            id=q["id"],
                            gold=list(expected),
                            docs=docs,
                            matched=matched,
                            parents=[c.parent_id for c in citations],
                            hit=bool(docs and docs[0] in expected),
                            complete=bool(expected and len(matched) == len(expected)),
                            wrong=bool(set(docs) & set(q["forbidden"])),
                            accepted=all(h.has_sufficient_evidence for h in hits),
                            ms=round(sum(h.trace.timings_ms["total"] for h in hits), 2),
                            pool=sum(h.trace.fused_candidates for h in hits),
                            searches=len(hits),
                            top=[h.top_score for h in hits],
                        )
                        rows.append(row)
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    results[group + "_" + arm] = summary(rows)
                    print(group, arm, results[group + "_" + arm], flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    finally:
        conn.close()
        store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=ROOT / datetime.now(UTC).strftime("run_%Y%m%d_%H%M%S")
    )
    run(parser.parse_args().out)
