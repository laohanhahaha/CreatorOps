"""M6 frozen synthetic video holdout. Default run never calls a cloud LLM."""

from __future__ import annotations

import argparse
import asyncio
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
from creator_ops.graphs import CreatorAgentService
from creator_ops.rag.ingestion import KnowledgeIndexer
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker
from creator_ops.rag.pipeline import RAGPipeline
from creator_ops.rag.storage import ChunkFilter, MilvusChunkStore
from creator_ops.rag.types import DocumentInput, VideoMeta
from evals.datasets import DOCUMENTS, EVAL_QUERIES, VIDEOS
from evals.run_ablation import ABLATION_SPECS

ROOT = Path(__file__).parent
DATA = ROOT / "datasets/holdout_v1.json"
SHA = "b6c27db8bda18200271f522b25754b2f30f9474c4956ec0c5c7e01154f1782ec"
REPLY = "reply_with_citation"


def dataset() -> tuple[list[VideoMeta], list[DocumentInput], list[dict[str, Any]]]:
    source = DATA.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != SHA:
        raise ValueError("Holdout changed. Freeze a new version before testing.")
    videos, docs = list(VIDEOS), list(DOCUMENTS)
    cases = []
    for ep in json.loads(source):
        v = ep["video_id"]
        videos.append(
            VideoMeta(v, ep["title"], software_name=ep["name"], software_version=ep["version"])
        )
        srt = "\n\n".join(
            f"{i}\n00:{i * 3:02}:00,000 --> 00:{i * 3:02}:19,000\n{t}"
            for i, t in enumerate(ep["subtitles"], 1)
        )
        docs.extend(
            [
                DocumentInput(v + "_sub", v, "subtitle", srt, content_format="srt"),
                DocumentInput(
                    v + "_old", v, "resource_link", ep["resource"] + "请下载 " + ep["old"]
                ),
                DocumentInput(
                    v + "_fix",
                    v,
                    "pinned_errata",
                    ep["resource"] + "现已换成 " + ep["current"] + "，旧版停止维护。",
                    supersedes_doc_id=v + "_old",
                ),
                DocumentInput(v + "_qa", v, "approved_qa", ep["qa"]),
            ]
        )
        cases.extend(dict(q, video_id=None if q["global"] else v) for q in ep["cases"])
    if {q["question"] for q in cases} & {x.query for x in EVAL_QUERIES}:
        raise ValueError("Repeated development question")
    return videos, docs, cases


def grade(q: dict[str, Any], result: dict[str, Any], agent: bool = False) -> dict[str, bool]:
    gold = set(q["parents"])
    parents = [c["parent_id"] for c in result["citations"]]
    accepted = result["action"] == REPLY if agent else result["has_sufficient_evidence"]
    return dict(
        hit1=bool(gold.intersection(parents[:1])),
        complete=bool(gold) and gold.issubset(parents),
        accepted=accepted,
        stale=any("_old::" in p for p in parents),
        strict=bool(gold) and set(parents) == gold,
        action_ok=agent and not result["used_fallback"] and result["action"] == q["expected"],
        facts=agent
        and bool(gold)
        and all(f.casefold() in result["draft_text"].casefold() for f in q["facts"]),
    )


def report(rows: list[dict[str, Any]], meta: dict[str, Any], out: Path) -> None:
    lines = [
        "# M6 按视频留出复验",
        "",
        f"采集于 {meta['utc']}，使用 {meta['device']}、Milvus {meta['milvus']}。",
        f"共 {meta['videos']} 期、{meta['documents']} 篇文档，前六期作干扰项。仅对四期新编模拟教程提问。每期 6 道可答、1 道缺资料、1 道商务转人工。",
        "",
        "| 配置 | 首位命中 /24 | 证据找全 /24 | 可答放行 /24 | 无答案拦截 /8 | 命中过期文档 /32 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in dict.fromkeys(r["mode"] for r in rows):
        subset = [r for r in rows if r["mode"] == mode]
        if len(subset) != 32 or len({r["case"]["id"] for r in subset}) != 32:
            raise ValueError("incomplete experiment")
        yes = [r["grade"] for r in subset if r["case"]["parents"]]
        no = [r["grade"] for r in subset if not r["case"]["parents"]]
        lines.append(
            f"| {mode} | {sum(g['hit1'] for g in yes)} | {sum(g['complete'] for g in yes)} | {sum(g['accepted'] for g in yes)} | {sum(not g['accepted'] for g in no)} | {sum(g['stale'] for g in yes + no)} |"
        )
    lines.extend(
        [
            "",
            "检索取前五个父块，放行表示通过证据门控。商务题和缺资料题均不应直接答复。用四个相似结构的合成场景测迁移能力，结果不代表真实用户采纳率。",
        ]
    )
    agents = [r for r in rows if r["mode"] == "Agent"]
    if agents:
        lines.extend(
            [
                "",
                "Agent 行按提交的引用计分。严格引用要求父块集合与标注完全一致，额外引文也会扣分。事实词匹配只检查字面，不能证明全部陈述为真。",
                f"{meta['model']} 完整动作命中 {sum(r['grade']['action_ok'] for r in agents)}/32，严格引用 {sum(r['grade']['strict'] for r in agents)}/24，事实词齐全 {sum(r['grade']['facts'] for r in agents)}/24。",
                f"回退 {sum(r['result']['used_fallback'] for r in agents)} 次，平均耗时 {sum(r['result']['latency_ms'] for r in agents) / 32000:.1f} 秒，平均用量 {sum(r['result']['usage']['total_tokens'] for r in agents) / 32:.0f} tokens。",
            ]
        )
    else:
        lines.append("本次只运行检索，未调用云端模型。")
    lines += ["", "## 逐题核对", "", "| 题号 | 问题 | 预期 | 结果与父块 |", "|---|---|---|---|"]
    for row in rows:
        if row["mode"] not in ("E4", "Agent"):
            continue
        q = row["case"]
        res = row["result"]
        action = res.get("action", "放行" if row["grade"]["accepted"] else "拦截")
        lines.append(
            f"| {row['mode']} {q['id']} | {q['question']} | {', '.join(q['parents']) or q['expected']} | {action} {', '.join(c['parent_id'] for c in res['citations'])} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


async def run(agent: bool) -> None:
    import torch

    cfg = get_settings()
    videos, docs, cases = dataset()
    out = ROOT / "results" / "m6" / ("agent" if agent else "retrieval")
    out.mkdir(exist_ok=True, parents=True)
    name = "holdout_" + uuid4().hex
    store = MilvusChunkStore(
        uri=cfg.milvus_uri, collection_name=name, dim=cfg.embedding_dim, token=cfg.milvus_token
    )
    emb = Qwen3Embedder(
        cfg.embedding_model, dim=cfg.embedding_dim, device=cfg.model_device, dtype=cfg.model_dtype
    )
    rank = Qwen3Reranker(cfg.reranker_model, device=cfg.model_device, dtype=cfg.model_dtype)
    rows = []
    client = store._get_client()
    with tempfile.TemporaryDirectory() as tmp:
        conn = init_db(Path(tmp) / "test.sqlite")
        try:
            index = KnowledgeIndexer(conn, vector_store=store, embedder=emb)
            for video in videos:
                index.upsert_video(video)
            for doc in docs:
                index.index_document(doc)
            client.flush(name)
            pipe = RAGPipeline(conn, vector_store=store, embedder=emb, reranker=rank)
            pipe.retrieve("warmup")
            meta = dict(
                utc=datetime.now(UTC).isoformat(),
                device=torch.cuda.get_device_name(),
                milvus=client.get_server_version(),
                videos=len(videos),
                documents=len(docs),
                sha256=SHA,
                embedding=emb.active_device,
                reranker=rank.active_device,
                model=cfg.llm_model if agent else None,
                specs=[asdict(s) for s in ABLATION_SPECS[:5]],
            )
            print(meta["device"], meta["milvus"], meta["embedding"], meta["reranker"], flush=True)
            (out / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8"
            )
            with (out / "rows.jsonl").open("w", encoding="utf8") as log:

                def record(mode: str, q: dict[str, Any], result: dict[str, Any]) -> None:
                    row = dict(
                        mode=mode, case=q, result=result, grade=grade(q, result, mode == "Agent")
                    )
                    rows.append(row)
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    log.flush()

                for spec in ABLATION_SPECS[:5]:
                    for q in cases:
                        filt = ChunkFilter(
                            video_id=q["video_id"] if spec.use_video_filter else None,
                            status="current" if spec.use_status_filter else None,
                        )
                        res = pipe.retrieve(
                            q["question"],
                            chunk_filter=filt,
                            config=replace(spec.config, use_cache=False),
                        )
                        record(spec.name[:2], q, res.to_dict())
                    print(spec.name, flush=True)
                if agent:
                    service = CreatorAgentService(
                        conn, pipe, model=cfg.llm_model, base_url=cfg.llm_base_url
                    )
                    sem = asyncio.Semaphore(4)

                    async def triage(q: dict[str, Any]) -> None:
                        async with sem:
                            item = await service.triage_comment(
                                q["question"],
                                video_id=q["video_id"],
                                comment_id=q["id"],
                                persist=False,
                            )
                            record("Agent", q, item.to_dict())
                            print(q["id"], item.action, flush=True)

                    await asyncio.gather(*(triage(q) for q in cases))
            report(rows, meta, out)
        finally:
            conn.close()
            if client.has_collection(name):
                client.drop_collection(name)
            store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", action="store_true", help="Also run 32 paid DeepSeek tasks")
    asyncio.run(run(parser.parse_args().agent))
