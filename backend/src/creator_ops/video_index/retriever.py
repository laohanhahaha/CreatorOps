"""Hybrid KuaiRec video semantic retrieval (Milvus + FTS5 BM25 + RRF + Qwen3) & unbiased peer baseline."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from creator_ops.analytics.anomalies import compute_robust_stats
from creator_ops.analytics.chart_builder import (
    build_scatter_chart_spec,
    build_table_chart_spec,
)
from creator_ops.analytics.evidence import DataEvidence, make_evidence_id
from creator_ops.data_sources import KuaiRecRepository
from creator_ops.metrics import AnalyticsQueryCache, get_metric_registry
from creator_ops.rag.models.base import Embedder, Reranker, RerankItem

from .vector_store import VideoVectorStore

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}")


def build_video_document_text(video: dict[str, Any]) -> str:
    """Compose clean semantic representation from caption, cover text, tags, and 3-level taxonomy."""
    parts: list[str] = []
    cat_bits = [
        str(video.get(k) or "").strip()
        for k in ("first_level_category_name", "second_level_category_name", "third_level_category_name")
        if str(video.get(k) or "").strip() and str(video.get(k) or "").strip() != "未知"
    ]
    if cat_bits:
        parts.append("分类:" + "/".join(cat_bits))
    cover = str(video.get("manual_cover_text") or "").strip()
    if cover:
        parts.append(f"封面:{cover}")
    caption = str(video.get("caption") or "").strip()
    if caption:
        parts.append(f"标题:{caption}")
    tags = video.get("topic_tags")
    if isinstance(tags, str):
        try:
            tags = json.loads(tags)
        except Exception:
            tags = []
    if isinstance(tags, list) and tags:
        parts.append("标签:" + " ".join(str(t) for t in tags[:10]))
    vtag = str(video.get("video_tag_name") or "").strip()
    if vtag:
        parts.append(f"主题词:{vtag}")
    return " | ".join(parts)


def _fts_query_terms(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text)
    expanded: list[str] = []
    for tok in tokens:
        if len(tok) <= 4:
            expanded.append(tok)
        elif all("\u4e00" <= ch <= "\u9fff" for ch in tok):
            # Split long Chinese clauses into overlapping bigrams for unicode61 FTS recall
            expanded.extend(tok[i : i + 2] for i in range(0, min(len(tok) - 1, 16), 2))
        else:
            expanded.append(tok)
    return list(dict.fromkeys(expanded))[:12]


class VideoSemanticRetriever:
    """
    Hybrid video content similarity engine:
      1. Computes content similarity strictly via Dense (Qwen3+Milvus) + Sparse (SQLite FTS5 BM25) + RRF + optional Qwen3 Reranker.
      2. NEVER treats high play counts as semantic relevance.
      3. Joins real operational metrics from `v_kr_video_summary` by `video_id`.
      4. Builds an UNBIASED comparable peer baseline across ALL matched comparable peers before highlighting higher-performing peers.
    """

    def __init__(
        self,
        kuairec_repo: KuaiRecRepository,
        *,
        vector_store: VideoVectorStore | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        cache: AnalyticsQueryCache | None = None,
    ) -> None:
        self.repo = kuairec_repo
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker
        self.cache = cache or AnalyticsQueryCache(max_entries=512, ttl_sec=1800.0)

    def _bm25_search(
        self,
        query_text: str,
        *,
        top_k: int = 40,
        category: str | None = None,
        duration_bucket: str | None = None,
        exclude_video_id: str | None = None,
    ) -> list[tuple[str, float, int]]:
        terms = _fts_query_terms(query_text)
        if not terms:
            return []
        fts_expr = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in terms if t.strip())
        if not fts_expr:
            return []
        where = ["kr_video_content_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if category:
            where.append("v.first_level_category_name = ?")
            params.append(category)
        if duration_bucket:
            where.append("v.duration_bucket = ?")
            params.append(duration_bucket)
        if exclude_video_id and str(exclude_video_id).isdigit():
            where.append("v.video_id != ?")
            params.append(int(exclude_video_id))
        sql = f"""
            SELECT CAST(f.video_id AS TEXT) AS vid, bm25(kr_video_content_fts) AS bm25_score
            FROM kr_video_content_fts f
            JOIN kr_videos v ON v.video_id = f.video_id
            WHERE {' AND '.join(where)}
            ORDER BY bm25_score ASC
            LIMIT ?
        """
        params.append(top_k)
        try:
            rows = self.repo.conn.execute(sql, params).fetchall()
        except Exception:
            return []
        return [
            (str(r["vid"]), float(r["bm25_score"]), idx)
            for idx, r in enumerate(rows, start=1)
        ]

    def find_similar_and_compare(
        self,
        *,
        video_id: str | None = None,
        query_text: str | None = None,
        same_category_only: bool = False,
        match_duration_bucket: bool = False,
        top_k: int = 10,
        better_performing_only: bool = False,
        target_metric: str = "plays",
        min_obs_days: int = 3,
        evidence_seq: int | None = None,
    ) -> tuple[dict[str, Any], DataEvidence, list[dict[str, Any]]]:
        reg = get_metric_registry()
        metric_spec = reg.resolve_metric(target_metric)
        data_ver = self.repo.get_data_version()

        target_detail: dict[str, Any] | None = None
        target_video: dict[str, Any] | None = None
        target_summary: dict[str, Any] | None = None
        eff_query = (query_text or "").strip()
        cat_filter: str | None = None
        dur_filter: str | None = None

        if video_id and str(video_id).strip().isdigit():
            target_detail = self.repo.get_video_detail(int(str(video_id).strip()))
            if target_detail is None:
                raise KeyError(f"KuaiRec video '{video_id}' not found.")
            target_video = target_detail.get("video")
            target_summary = target_detail.get("summary")
            if target_video is not None:
                if not eff_query:
                    eff_query = build_video_document_text(target_video)
                if same_category_only:
                    cat_filter = str(target_video.get("first_level_category_name") or "") or None
                if match_duration_bucket:
                    dur_filter = str(target_video.get("duration_bucket") or "") or None

        if not eff_query:
            raise ValueError("Provide either 'video_id' or 'query_text' to search similar videos.")

        fp_raw = json.dumps(
            {
                "video_id": video_id,
                "query": eff_query,
                "cat": cat_filter,
                "dur": dur_filter,
                "top_k": top_k,
                "better": better_performing_only,
                "metric": metric_spec.metric_id,
                "min_obs_days": min_obs_days,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        fp = hashlib.sha256(fp_raw.encode("utf-8")).hexdigest()
        cached = self.cache.get(fp, data_version=data_ver, metric_version=reg.version)
        if cached is not None:
            cached["cached"] = True
            ev = DataEvidence(
                evidence_id=make_evidence_id(evidence_seq),
                data_source="kuairec_real",
                data_version=data_ver,
                query_id=f"sim_{fp[:10]}",
                operator="find_similar_videos",
                metric_definitions={
                    "semantic_score": "内容语义相似度（独立于播放表现计算）",
                    metric_spec.metric_id: f"{metric_spec.name} ({metric_spec.formula})",
                },
                time_range={"type": "all", "is_historical_dataset": True},
                dimensions=["video"],
                filters=[],
                sample_size=int(cached.get("comparable_peer_count") or 0),
                calculation_method="hybrid_semantic_rrf_plus_unbiased_peer_baseline_cached",
                summary=cached,
                cached=True,
            )
            return cached, ev, list(cached.get("_charts") or [])

        # 1. Dense + Sparse candidate recall strictly by CONTENT similarity
        dense_ranks: dict[str, tuple[int, float]] = {}
        sparse_ranks: dict[str, int] = {}
        retrieval_mode = "bm25_only"

        if (
            self.vector_store is not None
            and self.embedder is not None
            and self.vector_store.count() > 0
        ):
            try:
                q_vec = self.embedder.embed_queries([eff_query])[0]
                d_hits = self.vector_store.search(
                    q_vec,
                    top_k=max(40, top_k * 5),
                    category=cat_filter,
                    duration_bucket=dur_filter,
                    exclude_video_id=str(video_id) if video_id else None,
                )
                for h in d_hits:
                    dense_ranks[h.video_id] = (h.rank, h.score)
                retrieval_mode = "hybrid_dense_bm25_rrf"
            except Exception:
                dense_ranks = {}

        b_hits = self._bm25_search(
            eff_query,
            top_k=max(40, top_k * 5),
            category=cat_filter,
            duration_bucket=dur_filter,
            exclude_video_id=str(video_id) if video_id else None,
        )
        for vid, _bscore, rk in b_hits:
            sparse_ranks[vid] = rk

        # RRF fusion (k=60) purely over semantic ranks
        all_cands = set(dense_ranks) | set(sparse_ranks)
        rrf_scores: dict[str, float] = {}
        for vid in all_cands:
            score = 0.0
            if vid in dense_ranks:
                score += 1.0 / (60.0 + dense_ranks[vid][0])
            if vid in sparse_ranks:
                score += 1.0 / (60.0 + sparse_ranks[vid])
            rrf_scores[vid] = score

        ranked_vids = sorted(all_cands, key=lambda v: rrf_scores[v], reverse=True)[: max(30, top_k * 3)]
        if not ranked_vids and cat_filter:
            # Fallback to same-category peers if text overlap was empty
            rows = self.repo.conn.execute(
                "SELECT CAST(video_id AS TEXT) AS vid FROM kr_videos WHERE first_level_category_name = ? LIMIT ?",
                (cat_filter, max(20, top_k * 2)),
            ).fetchall()
            ranked_vids = [str(r["vid"]) for r in rows if str(r["vid"]) != str(video_id or "")]
            retrieval_mode = "category_fallback"

        # 2. Fetch structured metrics from v_kr_video_summary by video_id
        peers: list[dict[str, Any]] = []
        if ranked_vids:
            ph = ",".join("?" for _ in ranked_vids)
            rows = self.repo.conn.execute(
                f"""
                SELECT s.*, v.topic_tags_json, v.video_tag_name
                FROM v_kr_video_summary s
                JOIN kr_videos v ON v.video_id = s.video_id
                WHERE s.video_id IN ({ph}) AND s.obs_days >= ?
                """,
                [*[int(x) for x in ranked_vids if x.isdigit()], min_obs_days],
            ).fetchall()
            by_vid = {str(r["video_id"]): dict(r) for r in rows}

            # Optional Qwen3 Reranker strictly over content texts (top 20 candidates)
            rerank_scores: dict[str, float] = {}
            if self.reranker is not None and by_vid:
                rr_vids = [v for v in ranked_vids if v in by_vid][:20]
                rr_items = [
                    RerankItem(item_id=v, text=build_video_document_text(by_vid[v]))
                    for v in rr_vids
                ]
                try:
                    rr_results = self.reranker.rerank(eff_query, rr_items)
                    for r_item in rr_results:
                        rerank_scores[r_item.item_id] = round(float(r_item.score), 4)
                    retrieval_mode += "+qwen3_rerank"
                except Exception:
                    rerank_scores = {}

            for vid in ranked_vids:
                row = by_vid.get(vid)
                if row is None:
                    continue
                sem_score = (
                    rerank_scores[vid]
                    if vid in rerank_scores
                    else (dense_ranks[vid][1] if vid in dense_ranks else round(rrf_scores.get(vid, 0.0) * 60.0, 4))
                )
                peers.append(
                    {
                        "video_id": vid,
                        "author_id": int(row["author_id"]),
                        "caption": str(row.get("caption") or "")[:80],
                        "category": str(row.get("category") or "未知"),
                        "category_l2": row.get("category_l2"),
                        "duration_sec": row.get("video_duration_sec"),
                        "duration_bucket": str(row.get("duration_bucket") or "unknown"),
                        "obs_days": int(row.get("obs_days") or 0),
                        "semantic_score": round(float(sem_score), 4),
                        "dense_rank": dense_ranks[vid][0] if vid in dense_ranks else None,
                        "bm25_rank": sparse_ranks.get(vid),
                        "plays": int(row.get("plays") or 0),
                        "shows": int(row.get("shows") or 0),
                        "completion_rate": round(float(row["completion_rate"]), 4) if row.get("completion_rate") is not None else None,
                        "valid_play_rate": round(float(row["valid_play_rate"]), 4) if row.get("valid_play_rate") is not None else None,
                        "like_rate": round(float(row["like_rate"]), 4) if row.get("like_rate") is not None else None,
                        "collect_rate": round(float(row["collect_rate"]), 4) if row.get("collect_rate") is not None else None,
                        "follows_per_1000_plays": round(float(row["follows_per_1000_plays"]), 4) if row.get("follows_per_1000_plays") is not None else None,
                    }
                )

        # Sort strictly by content semantic_score FIRST to form an UNBIASED comparable peer pool
        peers.sort(key=lambda x: float(x["semantic_score"]), reverse=True)
        comparable_pool = peers[: max(top_k, 15)]

        # 3. Build UNBIASED comparable peer baseline across the ENTIRE comparable pool (no selection bias!)
        tot_plays = sum(int(p["plays"]) for p in comparable_pool)
        baseline = {
            "sample_size": len(comparable_pool),
            "selection_bias_guard": "基线基于全部内容语义最相似的可比作品计算（非仅筛选高表现作品），避免幸存者/选择偏差。",
            "plays_median": compute_robust_stats([float(p["plays"]) for p in comparable_pool]).get("median"),
            "completion_rate_median": compute_robust_stats(
                [float(p["completion_rate"]) for p in comparable_pool if p["completion_rate"] is not None]
            ).get("median"),
            "like_rate_median": compute_robust_stats(
                [float(p["like_rate"]) for p in comparable_pool if p["like_rate"] is not None]
            ).get("median"),
            "follows_per_1000_plays_median": compute_robust_stats(
                [float(p["follows_per_1000_plays"]) for p in comparable_pool if p["follows_per_1000_plays"] is not None]
            ).get("median"),
            "total_pool_plays": tot_plays,
        }

        # 4. Separately identify higher-performing similar peers relative to target video or peer median
        ref_val: float | None = None
        if target_summary is not None and target_summary.get(metric_spec.metric_id) is not None:
            ref_val = float(target_summary[metric_spec.metric_id])
        else:
            vals = [float(p[metric_spec.metric_id]) for p in comparable_pool if p.get(metric_spec.metric_id) is not None]
            med = compute_robust_stats(vals).get("median")
            ref_val = float(med) if med is not None else None

        better_peers = [
            p
            for p in comparable_pool
            if ref_val is not None
            and p.get(metric_spec.metric_id) is not None
            and float(p[metric_spec.metric_id]) > ref_val
        ]
        better_peers.sort(key=lambda x: float(x.get(metric_spec.metric_id) or 0.0), reverse=True)

        display_peers = (better_peers if better_performing_only else comparable_pool)[:top_k]

        target_gap: dict[str, Any] | None = None
        if target_summary is not None:
            target_gap = {}
            for mid in ("plays", "completion_rate", "like_rate", "follows_per_1000_plays"):
                ms = reg.resolve_metric(mid)
                tv = target_summary.get(mid)
                bv = baseline.get(f"{mid}_median")
                target_gap[mid] = {
                    "label": ms.name,
                    "target": tv,
                    "peer_median": bv,
                    **ms.compute_delta(
                        float(tv) if tv is not None else None,
                        float(bv) if bv is not None else None,
                    ),
                }

        ev_id = make_evidence_id(evidence_seq)
        charts: list[dict[str, Any]] = []
        if comparable_pool:
            pts = [
                {
                    "label": f"#{p['video_id']} {p['caption'][:14]}",
                    "x": p["semantic_score"],
                    "y": round(float(p[metric_spec.metric_id]) * (100.0 if metric_spec.is_percentage else 1.0), 3),
                    "group": p["category"],
                }
                for p in comparable_pool
                if p.get(metric_spec.metric_id) is not None
            ]
            if pts:
                charts.append(
                    build_scatter_chart_spec(
                        chart_id=f"sim_scatter_{fp[:8]}",
                        title=f"相似作品：内容语义相似度 vs {metric_spec.name}",
                        x_label="内容语义相似度",
                        y_label=metric_spec.name,
                        y_unit=metric_spec.unit,
                        points=pts,
                        data_source="kuairec_real",
                        sample_info=f"可比相似作品 {len(comparable_pool)} 条",
                        evidence_id=ev_id,
                    )
                )
            t_rows = [
                {
                    "video": f"#{p['video_id']} {p['caption'][:18]}",
                    "category": p["category"],
                    "duration": f"{p['duration_sec']}s" if p["duration_sec"] else "未知",
                    "semantic": f"{p['semantic_score']:.3f}",
                    "plays": f"{p['plays']:,}",
                    "completion": f"{p['completion_rate'] * 100:.1f}%" if p["completion_rate"] is not None else "N/A",
                    "follows_1k": f"{p['follows_per_1000_plays']:.3f}" if p["follows_per_1000_plays"] is not None else "N/A",
                }
                for p in display_peers[:10]
            ]
            charts.append(
                build_table_chart_spec(
                    chart_id=f"sim_table_{fp[:8]}",
                    title="语义相似作品对比明细（相似度与业务表现独立列示）",
                    columns=[
                        {"key": "video", "label": "视频"},
                        {"key": "category", "label": "分类"},
                        {"key": "duration", "label": "时长"},
                        {"key": "semantic", "label": "语义相似度"},
                        {"key": "plays", "label": "播放量"},
                        {"key": "completion", "label": "完播率"},
                        {"key": "follows_1k", "label": "千播涨粉"},
                    ],
                    rows=t_rows,
                    data_source="kuairec_real",
                    sample_info=f"展示 {len(t_rows)} / 共 {len(comparable_pool)} 条相似作品",
                    evidence_id=ev_id,
                )
            )

        payload: dict[str, Any] = {
            "data_source": "kuairec_real",
            "data_version": data_ver,
            "retrieval_mode": retrieval_mode,
            "query_text": eff_query[:240],
            "target_video": (
                {
                    "video_id": str(target_video["video_id"]),
                    "caption": target_video.get("caption"),
                    "category": target_video.get("first_level_category_name"),
                    "duration_sec": target_video.get("video_duration_sec"),
                    "duration_bucket": target_video.get("duration_bucket"),
                    "plays": target_summary.get("plays") if target_summary else None,
                    "completion_rate": target_summary.get("completion_rate") if target_summary else None,
                    "follows_per_1000_plays": target_summary.get("follows_per_1000_plays") if target_summary else None,
                }
                if target_video
                else None
            ),
            "target_vs_unbiased_baseline": target_gap,
            "unbiased_peer_baseline": baseline,
            "comparable_peer_count": len(comparable_pool),
            "higher_performing_count": len(better_peers),
            "similar_videos": display_peers,
            "higher_performing_peers": better_peers[:5],
            "caveats": [
                "内容语义相似度与业务表现分别计算，高播放量不代表更高语义相关性。",
                "对照基线基于全部内容相似可比作品（中位数）计算，避免仅选爆款造成选择偏差。",
                "KuaiRec 为 2020-07-05 至 2020-09-05 公开历史样本数据。",
            ],
            "cached": False,
        }
        self.cache.put(fp, {**payload, "_charts": charts}, data_version=data_ver, metric_version=reg.version)

        ev = DataEvidence(
            evidence_id=ev_id,
            data_source="kuairec_real",
            data_version=data_ver,
            query_id=f"sim_{fp[:10]}",
            operator="find_similar_videos",
            metric_definitions={
                "semantic_score": "内容语义相似度（Milvus+BM25+RRF+Qwen3，独立于播放量）",
                metric_spec.metric_id: f"{metric_spec.name} ({metric_spec.formula})",
            },
            time_range={"type": "all", "start_date": "2020-07-05", "end_date": "2020-09-05", "is_historical_dataset": True},
            dimensions=["video"],
            filters=[
                x
                for x in [
                    {"field": "category", "operator": "eq", "value": cat_filter} if cat_filter else None,
                    {"field": "duration_bucket", "operator": "eq", "value": dur_filter} if dur_filter else None,
                ]
                if x
            ],
            sample_size=len(comparable_pool),
            calculation_method=f"video_content_{retrieval_mode}_plus_unbiased_peer_baseline",
            summary=payload,
            caveats=payload["caveats"],
            chart_ids=[c["chart_id"] for c in charts],
            cached=False,
        )
        return payload, ev, charts
