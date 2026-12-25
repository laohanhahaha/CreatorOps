"""Read-only evaluation fixtures and optional in-memory exact cosine retrieval."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from creator_ops.config import get_settings
from creator_ops.platform_kb import PlatformChunkFilter, PlatformRAGPipeline
from creator_ops.platform_kb.types import date_to_int, expand_role_scopes, version_to_code
from creator_ops.platform_kb.vector_store import PlatformDenseHit, PlatformMilvusStore
from creator_ops.rag.models import Qwen3Embedder, Qwen3Reranker

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data"
DBS = [DATA / f"{name}.sqlite" for name in ("creator_ops", "kuairec_analytics")]
OUT = HERE.parent / "results" / "creatorops_bench_v1"
Row = dict[str, Any]


def cases() -> list[Row]:
    return json.loads((HERE / "cases.json").read_text("utf8"))


def run_cases(meta: Row) -> list[Row]:
    """Apply the frozen wording of the single-turn analysis probe, keeping SQL inputs intact."""
    tasks = cases()
    if "wording" not in meta:
        return tasks
    selected = [c for c in tasks if c["id"][0] in {"A", "D"}]
    questions = meta["wording"]
    if not isinstance(questions, dict) or set(questions) != {c["id"] for c in selected}:
        raise ValueError("Question map must cover exactly the A and D groups")
    for c in selected:
        q = questions[c["id"]]
        if not isinstance(q, str) or not q.strip() or len(c["turns"]) != 1:
            raise ValueError(f"Invalid single-turn question for {c['id']}")
        c["turns"][0]["q"] = q
    if digest(questions) != meta.get("wording_hash"):
        raise ValueError("Question or task changed since scheduling")
    return selected


def load_rows(path: Path) -> list[Row]:
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text("utf8").splitlines() if s.strip()]


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def snapshot() -> Row:
    src = ROOT / "backend/src/creator_ops"
    files = sorted(p for p in src.rglob("*") if p.suffix in {".py", ".yaml", ".md"})
    db_hashes = {}
    for db in DBS:
        for filename in [db, Path(str(db) + "-wal")]:
            if filename.is_file() and filename.stat().st_size:
                with filename.open("rb") as f:
                    db_hashes[filename.name] = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        cases=digest(cases()),
        db=db_hashes,
        service=digest(
            [
                (p.relative_to(src).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
                for p in files
            ]
        ),
    )


def save(path: Path, value: object) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def readonly(index: int) -> sqlite3.Connection:
    db = sqlite3.connect(DBS[index].as_uri() + "?mode=ro", uri=True, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    return db


def allowed(row: Row, f: PlatformChunkFilter | None) -> bool:
    if f is None:
        return True
    version = version_to_code(f.client_version, default=-1)
    date = date_to_int(f.effective_on, default=-1)
    return all(
        (
            not f.effective_status() or row["status"] == f.effective_status(),
            not f.category or row["category"] == f.category,
            not f.categories or row["category"] in f.categories,
            not f.source_types or row["source_type"] in f.source_types,
            f.client_platform in (None, "", "all")
            or row["client_platform"] in ("all", f.client_platform),
            version < 0 or row["min_version_code"] <= version <= row["max_version_code"],
            not f.user_role or row["user_role"] in expand_role_scopes(f.user_role),
            date <= 0 or row["effective_from_int"] <= date <= row["effective_to_int"],
        )
    )


class ExactStore:
    def __init__(self, db: sqlite3.Connection, emb: Qwen3Embedder):
        self.rows = [
            {k: r[k] for k in PlatformMilvusStore.OUTPUT_FIELDS}
            for r in db.execute("SELECT * FROM platform_kb_children ORDER BY child_id")
        ]
        v = np.asarray(emb.embed_documents([r["text"] for r in self.rows]), dtype=np.float32)
        self.vectors = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 50,
        chunk_filter: PlatformChunkFilter | None = None,
        consistency_level: str | None = None,
    ) -> list[PlatformDenseHit]:
        q = np.asarray(query_vector, dtype=np.float32)
        ids = [i for i, r in enumerate(self.rows) if allowed(r, chunk_filter)]
        scores = self.vectors[ids] @ (q / max(float(np.linalg.norm(q)), 1e-12))
        return [
            PlatformDenseHit(**self.rows[ids[j]], score=float(scores[j]), rank=n)
            for n, j in enumerate(np.argsort(-scores, kind="stable")[:top_k], 1)
        ]

    def upsert(self, records: Any) -> int:
        raise PermissionError("Read-only evaluation index")

    def delete_by_doc_id(self, doc_id: str) -> None:
        raise PermissionError("Read-only evaluation index")

    def update_doc_status(self, doc_id: str, status: str) -> int:
        raise PermissionError("Read-only evaluation index")


class LockedPipeline(PlatformRAGPipeline):
    lock = threading.Lock()

    def retrieve(self, query: str, **kwargs: Any) -> Any:
        with self.lock:
            return super().retrieve(query, **kwargs)


def pipeline(db: sqlite3.Connection, mode: str) -> PlatformRAGPipeline:
    if mode == "bm25":
        return LockedPipeline(db)
    cfg = get_settings()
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
    pipe = LockedPipeline(db, vector_store=ExactStore(db, emb), embedder=emb, reranker=rr)
    pipe.retrieve("创作中心", chunk_filter=PlatformChunkFilter(user_role="creator"))
    return pipe
