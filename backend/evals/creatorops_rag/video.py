"""Field holdout: use a withheld KuaiRec cover to retrieve the original video ID."""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from creator_ops.config import get_settings
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker
from creator_ops.video_index.retriever import _fts_query_terms, build_video_document_text
from evals.creatorops_bench.runtime import digest, load_rows, readonly, save

from .retrieve import OUT, read

VIDEO = OUT / "video"
SEED = 62704
ARMS = ("bm25", "bigram", "dense", "rrf", "rrf_bigram", "rerank")


def clean(value):
    return "".join(x for x in unicodedata.normalize("NFKC", value or "").lower() if x.isalnum())


def grams(value):
    parts = re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", unicodedata.normalize("NFKC", value).lower())
    return list(
        dict.fromkeys(
            g
            for w in parts
            for g in (
                [w] if w.isascii() or len(w) < 2 else [w[i : i + 2] for i in range(len(w) - 1)]
            )
        )
    )


def corpus():
    with closing(readonly(1)) as db:
        rows = [dict(r) for r in db.execute("SELECT * FROM kr_videos ORDER BY video_id")]
    covers = Counter(clean(r["manual_cover_text"]) for r in rows)
    captions = Counter(clean(r["caption"]) for r in rows)
    texts = {}
    fields = {}
    queries = []
    for r in rows:
        vid = r["video_id"]
        cover = r.pop("manual_cover_text") or ""
        r["topic_tags"] = json.loads(r.pop("topic_tags_json"))
        texts[vid] = build_video_document_text(r)
        fields[vid] = [
            r["caption"] or "",
            "",
            " ".join(r["topic_tags"]),
            r["video_tag_name"] or "",
            " ".join(
                r[k]
                for k in (
                    "first_level_category_name",
                    "second_level_category_name",
                    "third_level_category_name",
                )
                if r[k]
            ),
        ]
        q, cap = clean(cover), clean(r["caption"])
        if (
            len(q) < 6
            or len(cap) < 8
            or covers[q] != 1
            or captions[cap] != 1
            or q in clean(texts[vid])
            or q in clean(" ".join(fields[vid]))
            or cap in q
        ):
            continue
        if difflib.SequenceMatcher(None, q, cap, autojunk=False).ratio() >= 0.8:
            continue
        queries.append(
            dict(
                id=vid,
                author=r["author_id"],
                query=cover,
                overlap=bool(set(grams(cover)) & set(grams(texts[vid]))),
            )
        )
    random.Random(SEED).shuffle(queries)
    sample = {}
    for record in queries:
        sample.setdefault(record["author"], record)
    return texts, fields, list(sample.values()), len(queries)


def sparse_index(db, fields):
    db.execute(
        "CREATE VIRTUAL TABLE v USING fts5(id UNINDEXED,caption,cover,tags,tag,category,tokenize='unicode61')"
    )
    db.execute("CREATE VIRTUAL TABLE g USING fts5(id UNINDEXED,body,tokenize='unicode61')")
    db.executemany("INSERT INTO v VALUES(?,?,?,?,?,?)", [(k, *v) for k, v in fields.items()])
    db.executemany(
        "INSERT INTO g VALUES(?,?)", [(k, " ".join(grams(" ".join(v)))) for k, v in fields.items()]
    )


def search(db, query, *, bigram=False):
    table = "g" if bigram else "v"
    terms = grams(query)[:32] if bigram else _fts_query_terms(query)
    expr = " OR ".join('"' + t + '"' for t in terms)
    if not expr:
        return []
    return [
        r[0]
        for r in db.execute(
            f"SELECT id FROM {table} WHERE {table} MATCH ? ORDER BY bm25({table}),id LIMIT 50",
            (expr,),
        )
    ]


def fuse(a, b):
    scores: dict[int, float] = {}
    for results in (a, b):
        for rank, key in enumerate(results, 1):
            scores[key] = scores.get(key, 0.0) + 1 / (60 + rank)
    return sorted(scores, key=lambda k: (-scores[k], k))[:50]


def recall(texts, fields, queries, cfg):
    index = list(texts)
    model = Qwen3Embedder(
        cfg.embedding_model,
        dim=cfg.embedding_dim,
        device=cfg.model_device,
        dtype=cfg.model_dtype,
        max_length=256,
        batch_size=16,
    )
    docs = np.asarray(model.embed_documents(list(texts.values())), dtype=np.float32)
    probe = np.asarray(model.embed_queries([q["query"] for q in queries]), dtype=np.float32)
    print("Embedded", docs.shape, probe.shape, flush=True)
    with closing(sqlite3.connect(":memory:")) as db:
        sparse_index(db, fields)
        for i in range(0, len(queries), 64):
            sim = probe[i : i + 64] @ docs.T
            for q, values in zip(queries[i : i + 64], sim, strict=True):
                dense = [index[j] for j in np.argsort(-values, kind="stable")[:50]]
                bm25 = search(db, q["query"])
                bg = search(db, q["query"], bigram=True)
                yield dict(
                    id=q["id"],
                    bm25=bm25,
                    bigram=bg,
                    dense=dense,
                    rrf=fuse(dense, bm25),
                    rrf_bigram=fuse(dense, bg),
                )


def run(out: Path):
    import torch

    cfg = get_settings()
    texts, fields, queries, eligible = corpus()
    meta = dict(
        seed=SEED,
        corpus=digest([texts, fields]),
        queries=digest(queries),
        n=len(queries),
        eligible=eligible,
        documents=len(texts),
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        models=[cfg.embedding_model, cfg.reranker_model],
        dtype=cfg.model_dtype,
        torch=torch.__version__,
        sqlite=sqlite3.sqlite_version,
        query="manual_cover_text held out globally; unique normalized cover >=6 and caption >=8, no containment, SequenceMatcher ratio <0.8. One random video per author.",
        task="Find the original video ID, no operational features. Primary Hit@10. Secondary Hit@1/5, MRR@10, Hit@20.",
        arms=list(ARMS),
        rrf_k=60,
        recall_k=50,
        rerank_k=20,
        max_lengths=[256, 512],
        rerank_batch=8,
        sparse="unicode61 with project terms, vs unique overlapping CJK bigrams + ASCII tokens, first 32 query terms. Tie break by ascending video ID.",
    )
    path, pool, log = out / "manifest.json", out / "candidates.json", out / "rerank.jsonl"
    if path.exists():
        if read(path) != meta:
            raise ValueError("Different video test protocol")
    elif log.exists() or pool.exists():
        raise ValueError("Missing video manifest")
    else:
        save(path, meta)
    print(len(texts), eligible, len(queries), flush=True)
    if not pool.exists():
        rows = list(recall(texts, fields, queries, cfg))
        save(pool, rows)
        torch.cuda.empty_cache()
    rows = read(pool)
    if [r["id"] for r in rows] != [q["id"] for q in queries]:
        raise ValueError("Missing candidates")
    done = load_rows(log)
    if [r["id"] for r in done] != [r["id"] for r in rows[: len(done)]]:
        raise ValueError("Mismatched reranking history")
    start = len(done)
    rr = Qwen3Reranker(
        cfg.reranker_model,
        device=cfg.model_device,
        dtype=cfg.model_dtype,
        max_length=512,
        batch_size=8,
    )
    with log.open("a", encoding="utf8") as f:
        for j in range(start, len(rows), 16):
            batch = rows[j : j + 16]
            pairs = [
                (i, k, queries[j + i]["query"], texts[k])
                for i, r in enumerate(batch)
                for k in r["rrf"][:20]
            ]
            pairs.sort(key=lambda t: len(t[2]) + len(t[3]))
            values = rr.score_pairs([(q, d) for _, _, q, d in pairs])
            scores = {(i, k): v for (i, k, _, _), v in zip(pairs, values, strict=True)}
            for i, r in enumerate(batch):
                ranked = sorted(r["rrf"][:20], key=lambda k: -scores[i, k])
                f.write(
                    json.dumps(
                        dict(id=r["id"], rerank=ranked, scores=[scores[i, k] for k in ranked])
                    )
                    + "\n"
                )
            f.flush()
            print(j + len(batch), len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=VIDEO)
    run(parser.parse_args().out)
