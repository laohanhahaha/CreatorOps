"""Comprehensive engineering verification for KuaiRec Data Agent, Metric Semantic Layer, Attribution, Video Semantic Search, and LangGraph Multi-Turn Verification (M2-M9)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from creator_ops.analytics import (
    AnalyticsOperatorEngine,
    compute_pearson_spearman,
    decompose_additive_by_group,
    decompose_multiplicative,
    decompose_ratio_mix_rate,
    detect_series_anomalies,
)
from creator_ops.api.main import create_app
from creator_ops.config import Settings
from creator_ops.data_sources import (
    DataSourceRouter,
    KuaiRecRepository,
    ensure_kuairec_indexes_and_views,
    ensure_kuairec_schema,
    load_clean_caption_category,
    open_kuairec_db,
    verify_kuairec_quality,
)
from creator_ops.db.schema import init_db
from creator_ops.graphs import CreatorAssistantService
from creator_ops.guards import check_data_evidence_claims
from creator_ops.metrics import (
    FilterSpec,
    SafeQueryBuilder,
    StructuredQuerySpec,
    TimeRangeSpec,
)
from creator_ops.models import MockChatClient, mock_tool_response
from creator_ops.platform import PlatformRepository, seed_platform_data
from creator_ops.platform_kb import PlatformRAGPipeline, seed_platform_kb
from creator_ops.rag.models.base import RerankItem, RerankResult
from creator_ops.video_index import (
    InMemoryVideoVectorStore,
    VideoSemanticRetriever,
    index_kuairec_videos,
)


class _DeterministicHashEmbedder:
    """Offline deterministic embedder for unit tests (strictly isolated from live GPU tests)."""

    dim = 16

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for ch in text:
            vec[ord(ch) % self.dim] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: Any) -> list[list[float]]:
        return [self._vec(str(t)) for t in texts]

    def embed_queries(self, queries: Any, *, instruction: str | None = None) -> list[list[float]]:
        del instruction
        return [self._vec(str(q)) for q in queries]


class _DeterministicReranker:
    def rerank(
        self,
        query: str,
        items: Any,
        *,
        top_k: int | None = None,
        instruction: str | None = None,
    ) -> list[RerankResult]:
        del instruction
        q_chars = set(query)
        scored = []
        for idx, it in enumerate(items):
            assert isinstance(it, RerankItem)
            overlap = len(q_chars & set(it.text)) / max(1, len(q_chars))
            scored.append(RerankResult(item_id=it.item_id, index=idx, score=round(overlap, 4)))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k] if top_k else scored


class _InMemPlatformVectorStore:
    def __init__(self) -> None:
        self._records: list[Any] = []

    def upsert(self, records: Any) -> int:
        self._records.extend(records)
        return len(records)

    def delete_by_doc_id(self, doc_id: str) -> None:
        self._records = [r for r in self._records if r.doc_id != doc_id]

    def update_doc_status(self, doc_id: str, status: str) -> int:
        del doc_id, status
        return 0

    def search(self, query_vector: Any, *, top_k: int = 50, chunk_filter: Any = None, consistency_level: Any = None) -> list[Any]:
        del query_vector, top_k, chunk_filter, consistency_level
        return []


def _build_synthetic_kuairec_db(db_path: Path) -> sqlite3.Connection:
    """
    Build a small, exact, auditable KuaiRec-schema SQLite fixture with:
      - Author 100 (multi-video, multi-category, exhibiting exact Simpson's Paradox across two 7d periods!)
      - Author 200 (sparse single-video author for insufficient-sample testing)
      - Pre-2020-07-28 collect_cnt=NULL dates AND post-2020-07-28 non-null collect_cnt dates
      - Multi-level raw categories (2-3 rows per video) to prove zero fan-out double counting
    """
    conn = open_kuairec_db(db_path)
    ensure_kuairec_schema(conn)
    with conn:
        conn.executemany(
            """
            INSERT INTO kr_authors (
                author_id, creator_key, display_name, primary_category, category_count,
                video_count, daily_row_count, active_days, first_date, last_date,
                total_shows, total_plays, total_follows, total_likes, total_collects,
                is_demo_creator, demo_note
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            [
                (100, "kr_author_100", "测试作者100", "美食", 2, 4, 28, 14, "2020-07-22", "2020-08-04", 100000, 110000, 300, 3000, 200, 1, "synthetic"),
                (200, "kr_author_200", "单作品作者200", "科技", 1, 1, 3, 3, "2020-08-02", "2020-08-04", 1000, 1000, 5, 50, 10, 1, "sparse"),
            ],
        )
        conn.executemany(
            """
            INSERT INTO kr_videos (
                video_id, author_id, video_type, upload_dt, upload_type, visible_status,
                video_duration_ms, video_duration_sec, duration_bucket, video_width, video_height,
                music_id, video_tag_id, video_tag_name, manual_cover_text, caption, topic_tags_json,
                first_level_category_id, first_level_category_name, second_level_category_id,
                second_level_category_name, third_level_category_id, third_level_category_name,
                item_cat_ids_json, first_obs_date, last_obs_date, obs_days, obs_span_days, obs_continuity_ratio
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            [
                (1, 100, "NORMAL", "2020-07-20", "ShortImport", "public", 12000.0, 12.0, "8-15s", 720, 1280, 1, 1, "家常菜", "五分钟快手美食", "超下饭家常红烧肉做法教程", '["美食","家常菜"]', 12, "美食", 292, "美食日常", 1461, "美食分享", "[12]", "2020-07-22", "2020-08-04", 14, 14, 1.0),
                (2, 100, "NORMAL", "2020-07-21", "ShortImport", "public", 14000.0, 14.0, "8-15s", 720, 1280, 1, 1, "红烧肉", "秘制红烧肉教程", "超下饭家常红烧肉升级版做法", '["美食","教程"]', 12, "美食", 292, "美食日常", 1461, "美食分享", "[12]", "2020-07-22", "2020-08-04", 14, 14, 1.0),
                (3, 100, "NORMAL", "2020-07-22", "ShortImport", "public", 25000.0, 25.0, "16-30s", 720, 1280, 2, 2, "搞笑", "日常搞笑段子", "办公室日常搞笑段子合集", '["搞笑","日常"]', 9, "喜剧", 727, "搞笑互动", None, None, "[9]", "2020-07-22", "2020-08-04", 14, 14, 1.0),
                (4, 200, "NORMAL", "2020-08-01", "ShortImport", "public", 20000.0, 20.0, "16-30s", 720, 1280, 3, 3, "美食测评", "红烧肉测评", "探店家常红烧肉味道对比测评", '["美食","红烧肉"]', 12, "美食", 292, "美食日常", None, None, "[12]", "2020-08-02", "2020-08-04", 3, 3, 1.0),
            ],
        )
        conn.executemany(
            "INSERT INTO kr_video_content_fts (video_id, caption, manual_cover_text, topic_tags, video_tag_name, category_path) VALUES (?,?,?,?,?,?)",
            [
                (1, "超下饭家常红烧肉做法教程", "五分钟快手美食", "美食 家常菜", "家常菜", "美食 美食日常 美食分享"),
                (2, "超下饭家常红烧肉升级版做法", "秘制红烧肉教程", "美食 教程", "红烧肉", "美食 美食日常 美食分享"),
                (3, "办公室日常搞笑段子合集", "日常搞笑段子", "搞笑 日常", "搞笑", "喜剧 搞笑互动"),
                (4, "探店家常红烧肉味道对比测评", "红烧肉测评", "美食 红烧肉", "美食测评", "美食 美食日常"),
            ],
        )
        # Multiple raw category rows per video to verify ZERO duplicate counting in primary queries!
        conn.executemany(
            "INSERT INTO kr_video_raw_categories (video_id, category_id, category_name, category_level, prob) VALUES (?,?,?,?,?)",
            [
                (1, 12, "美食", 1, 0.99),
                (1, 292, "美食日常", 2, 0.95),
                (1, 1461, "美食分享", 3, 0.90),
                (3, 9, "搞笑", 1, 0.98),
                (3, 727, "搞笑互动", 2, 0.91),
            ],
        )

        # Period 1 (2020-07-22..2020-07-28, 7 days):
        #   - Food (vid 1 + vid 2): high efficiency (5.0 follows/1k), plays = 10,000/day -> 70,000 plays, 350 follows
        #   - Comedy (vid 3): low efficiency (1.0 follows/1k), plays = 2,000/day -> 14,000 plays, 14 follows
        #   - Aggregate P1: 84,000 plays, 364 follows -> 4.333 follows/1k
        # Period 2 (2020-07-29..2020-08-04, 7 days):
        #   - Food (vid 1 + vid 2): efficiency IMPROVED to 5.2 follows/1k, plays = 10,000/day -> 70,000 plays, 364 follows
        #   - Comedy (vid 3): efficiency IMPROVED to 1.2 follows/1k, plays SURGED to 30,000/day -> 210,000 plays, 252 follows
        #   - Aggregate P2: 280,000 plays (+233%), 616 follows -> 2.200 follows/1k (-49.2%!! Classic Simpson's Paradox!)
        daily_rows = []
        p1_dates = [f"2020-07-{d:02d}" for d in range(22, 29)]
        p2_dates = ["2020-07-29", "2020-07-30", "2020-07-31", "2020-08-01", "2020-08-02", "2020-08-03", "2020-08-04"]

        for idx, dt in enumerate(p1_dates):
            col_val = None if dt < "2020-07-28" else 20
            # vid 1: 6000 plays, 30 follows; vid 2: 4000 plays, 20 follows
            daily_rows.append((1, dt, 100, idx + 2, 5500, 5000, 6000, 4800, 60_000_000, 3600, 3000, 4800, 4000, 3600, 3000, 600, 500, 0.72, 1000, 240, 230, 2, 20, 18, 30, 30, 1, 10, 5, 0, 1, col_val, col_val, 0 if col_val is not None else None))
            daily_rows.append((2, dt, 100, idx + 1, 3800, 3400, 4000, 3200, 44_000_000, 2600, 2200, 3200, 2800, 2600, 2200, 300, 250, 0.78, 800, 180, 175, 1, 15, 14, 20, 20, 0, 8, 4, 0, 0, col_val, col_val, 0 if col_val is not None else None))
            daily_rows.append((3, dt, 100, idx, 2100, 1900, 2000, 1800, 20_000_000, 800, 750, 1100, 1000, 800, 750, 500, 450, 0.45, 500, 60, 58, 0, 5, 5, 2, 2, 0, 2, 1, 0, 0, col_val, col_val, 0 if col_val is not None else None))

        for idx, dt in enumerate(p2_dates):
            # vid 1: 6000 plays, 31 follows; vid 2: 4000 plays, 21 follows (total 52/10k = 5.2)
            daily_rows.append((1, dt, 100, idx + 9, 5600, 5100, 6000, 4900, 62_000_000, 3720, 3100, 4900, 4100, 3700, 3100, 550, 480, 0.74, 1000, 250, 240, 2, 22, 20, 31, 31, 1, 12, 6, 0, 1, 30, 28, 0))
            daily_rows.append((2, dt, 100, idx + 8, 3900, 3500, 4000, 3300, 46_000_000, 2700, 2300, 3300, 2900, 2700, 2300, 280, 240, 0.80, 900, 200, 195, 1, 18, 16, 21, 21, 0, 9, 4, 0, 0, 25, 24, 0))
            # vid 3 surges to 30,000 plays/day with 36 follows (1.2 follows/1k!)
            daily_rows.append((3, dt, 100, idx + 7, 32000, 29000, 30000, 26000, 300_000_000, 12600, 11000, 16500, 15000, 12000, 10500, 7500, 7000, 0.46, 2000, 900, 880, 5, 90, 85, 36, 36, 2, 40, 10, 0, 5, 15, 15, 0))

        # Sparse author 200 (1 video, 3 days)
        for idx, dt in enumerate(["2020-08-02", "2020-08-03", "2020-08-04"]):
            daily_rows.append((4, dt, 200, idx + 1, 5000, 4500, 5000, 4200, 60_000_000, 3500, 3100, 4200, 3800, 3500, 3100, 300, 280, 0.82, 500, 300, 290, 1, 30, 28, 40, 40, 0, 20, 10, 0, 0, 50, 48, 0))

        conn.executemany(
            """
            INSERT INTO kr_video_daily_metrics (
                video_id, metric_date, author_id, days_since_upload,
                show_cnt, show_user_num, play_cnt, play_user_num, play_duration_ms,
                complete_play_cnt, complete_play_user_num, valid_play_cnt, valid_play_user_num,
                long_time_play_cnt, long_time_play_user_num, short_time_play_cnt, short_time_play_user_num,
                play_progress, comment_stay_duration_ms, like_cnt, like_user_num, cancel_like_cnt,
                comment_cnt, comment_user_num, follow_cnt, follow_user_num, cancel_follow_cnt,
                share_cnt, download_cnt, report_cnt, reduce_similar_cnt,
                collect_cnt, collect_user_num, cancel_collect_cnt
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            daily_rows,
        )
        conn.executemany(
            "INSERT INTO kuairec_etl_meta(key, value) VALUES (?, ?)",
            [
                ("etl_version", "test_kuairec_v1"),
                ("etl_status", "completed"),
                ("reference_date", "2020-08-04"),
                ("date_min", "2020-07-22"),
                ("date_max", "2020-08-04"),
                ("collect_available_from", "2020-07-28"),
            ],
        )
    ensure_kuairec_indexes_and_views(conn)
    return conn


# ==============================================================================
# 16.1 DATA VALIDATION & 16.2 METRIC VALIDATION
# ==============================================================================


def test_caption_csv_broken_newline_stitching(tmp_path: Path) -> None:
    csv_path = tmp_path / "caption_sample.csv"
    csv_path.write_text(
        "video_id,manual_cover_text,caption,topic_tag,first_level_category_id,first_level_category_name,second_level_category_id,second_level_category_name,third_level_category_id,third_level_category_name\n"
        '10,封面A,第一行字幕\n续行字幕,"[标签1,标签2]",12,美食,292,美食日常,1461,美食分享\n'
        "11,UNKNOWN,正常标题,[],9,喜剧,-124,UNKNOWN,-124,UNKNOWN\n",
        encoding="utf-8",
    )
    df = load_clean_caption_category(csv_path)
    assert len(df) == 2
    row10 = df[df["video_id"] == 10].iloc[0]
    assert row10["caption"] == "第一行字幕 续行字幕"
    assert row10["first_level_category_name"] == "美食"
    assert row10["topic_tags"] == ["标签1", "标签2"]
    row11 = df[df["video_id"] == 11].iloc[0]
    assert row11["manual_cover_text"] is None or row11["manual_cover_text"] != row11["manual_cover_text"]
    assert row11["second_level_category_name"] is None or row11["second_level_category_name"] != row11["second_level_category_name"]


def test_metric_correctness_ratio_nulls_uv_and_no_fanout(tmp_path: Path) -> None:
    p_conn = init_db(tmp_path / "plat.sqlite")
    seed_platform_data(p_conn, reset=True, creator_count=8, video_count=60)
    k_conn = _build_synthetic_kuairec_db(tmp_path / "kr.sqlite")

    # Quality gate verifies multi-category zero fan-out & collect_cnt NULL preservation
    quality = verify_kuairec_quality(k_conn)
    assert quality["passed"] is True
    assert quality["checks"]["category_summary_no_fanout_reconciles_plays"] is True
    assert quality["checks"]["collect_nulls_preserved_before_2020_07_28"] is True

    router = DataSourceRouter(PlatformRepository(p_conn), KuaiRecRepository(k_conn))
    qb = SafeQueryBuilder(router)
    ctx = router.resolve_creator("kr_author_100")

    # 1. Pre-2020-07-28 collect_cnt & collect_rate MUST be None (not 0!)
    early, _ = qb.execute_query(
        StructuredQuerySpec(
            metrics=["plays", "collects", "collect_rate"],
            time_range=TimeRangeSpec(type="absolute", start_date="2020-07-22", end_date="2020-07-27"),
        ),
        ctx,
    )
    assert early["totals"]["collects"] is None
    assert early["totals"]["collect_rate"] is None

    # 2. CTR MUST be rejected on KuaiRec (play_to_show_ratio != CTR!)
    with pytest.raises(ValueError, match="play_to_show_ratio"):
        qb.execute_query(StructuredQuerySpec(metrics=["ctr"]), ctx)

    # 3. Non-additive daily_play_users across multi-day window emits daily avg + caveat (never summed UV!)
    uv_res, uv_ev = qb.execute_query(
        StructuredQuerySpec(
            metrics=["daily_play_users", "plays"],
            time_range=TimeRangeSpec(type="relative", days=7),
        ),
        ctx,
    )
    # 4900 + 3300 + 26000 = 34200 per day across 7 days; avg per day == 34200, NOT 7 * 34200!
    assert abs(float(uv_res["totals"]["daily_play_users"]) - 34200.0) < 1e-3
    assert any("跨日" in c for c in uv_ev.caveats)

    # 4. Exact ratio-of-sums + % vs pp comparison + HAVING + exclude_video_ids
    spec = StructuredQuerySpec(
        metrics=["plays", "completion_rate", "转粉效率"],
        dimensions=["video"],
        time_range=TimeRangeSpec(type="relative", days=7),
        having=[FilterSpec(field="follows_per_1000_plays", operator="gte", value=2.0)],
        exclude_video_ids=["2"],
    )
    filtered, _ = qb.execute_query(spec, ctx)
    # vid 3 has 1.2 follows/1k (excluded by HAVING), vid 2 excluded explicitly -> only vid 1 remains!
    assert [r["video"] for r in filtered["rows"]] == ["1"]

    # 5. Cache exact fingerprint hit on identical call, miss when filter changes
    filtered2, ev2 = qb.execute_query(spec, ctx)
    assert filtered2["cached"] is True
    assert ev2.cached is True
    p_conn.close()
    k_conn.close()


def test_attribution_simpsons_paradox_multiplicative_and_anomalies(tmp_path: Path) -> None:
    p_conn = init_db(tmp_path / "plat.sqlite")
    seed_platform_data(p_conn, reset=True, creator_count=8, video_count=60)
    k_conn = _build_synthetic_kuairec_db(tmp_path / "kr.sqlite")
    router = DataSourceRouter(PlatformRepository(p_conn), KuaiRecRepository(k_conn))
    eng = AnalyticsOperatorEngine(SafeQueryBuilder(router))
    ctx = router.resolve_creator("kr_author_100")

    # Simpson's paradox: both Food (5.0->5.2) and Comedy (1.0->1.2) improved, yet aggregate dropped 4.333 -> 2.200!
    payload, ev, charts = eng.analyze_contribution(
        {
            "metric": "follows_per_1000_plays",
            "dimension": "category",
            "time_range": {"type": "absolute", "start_date": "2020-07-29", "end_date": "2020-08-04"},
        },
        ctx,
        evidence_seq=1,
    )
    ca = payload["contribution_analysis"]
    assert ca["reconciled"] is True
    assert ca["reconciliation_residual"] < 1e-6
    assert ca["simpson_paradox_detected"] is True
    assert ca["components"]["within_group_rate_effect"] > 0
    assert ca["components"]["mix_weight_shift_effect"] < 0
    assert any(c["type"] == "waterfall" for c in charts)
    assert ev.evidence_id == "E1"

    # Pure unit checks for multiplicative, additive, ratio decomposition & correlation/anomalies
    mult = decompose_multiplicative(
        metric_name="新增关注",
        factor_a_name="播放量",
        factor_b_name="单次播放关注效率",
        a_prev=100_000,
        b_prev=0.004,
        a_curr=180_000,
        b_curr=0.0025,
    )
    assert mult["reconciled"] is True
    assert abs(mult["total_delta"] - 50.0) < 1e-6

    add = decompose_additive_by_group(
        metric_name="播放量",
        dimension="video",
        prev_by_group={"v1": 1000.0, "v2": 1000.0},
        curr_by_group={"v1": 9000.0, "v2": 1200.0},
    )
    assert add["reconciled"] is True
    assert add["outlier_dominance"] is not None

    ratio = decompose_ratio_mix_rate(
        metric_name="转粉效率",
        dimension="category",
        prev_groups={"A": (500, 100000), "B": (100, 100000)},
        curr_groups={"A": (520, 100000), "B": (360, 300000), "C": (20, 20000)},
        multiplier=1000.0,
    )
    assert ratio["reconciled"] is True

    # Insufficient sample guards
    anom_small = detect_series_anomalies(
        [{"d": "1", "v": 10}, {"d": "2", "v": 1000}], label_key="d", value_key="v", min_samples=5
    )
    assert anom_small["status"] == "insufficient_sample"
    corr_small = compute_pearson_spearman([1.0, 2.0], [3.0, 4.0])
    assert corr_small["strength"] == "insufficient_sample"

    # What-If daily pace projection strictly tagged user_hypothetical
    wif_p, wif_ev, _ = eng.calculate_what_if(
        {
            "scenario_type": "daily_pace_target",
            "current_value": 40000,
            "target_value": 100000,
            "assumed_daily_gain": 10000,
            "horizon_days": 30,
            "expiring_value": 15000,
        },
        ctx,
        evidence_seq=2,
    )
    assert wif_p["is_hypothetical"] is True
    assert wif_p["would_reach_target"] is True
    assert wif_ev.data_source == "user_hypothetical"
    p_conn.close()
    k_conn.close()


# ==============================================================================
# 16.3 VIDEO SEMANTIC RETRIEVAL, AUTONOMOUS LANGGRAPH, VERIFICATION & MULTI-TURN
# ==============================================================================


def test_video_semantic_retrieval_unbiased_baseline(tmp_path: Path) -> None:
    k_conn = _build_synthetic_kuairec_db(tmp_path / "kr.sqlite")
    k_repo = KuaiRecRepository(k_conn)
    store = InMemoryVideoVectorStore()
    emb = _DeterministicHashEmbedder()
    rr = _DeterministicReranker()

    idx_res = index_kuairec_videos(k_repo, store, emb, batch_size=2)
    assert idx_res["videos_indexed"] == 4

    retriever = VideoSemanticRetriever(k_repo, vector_store=store, embedder=emb, reranker=rr)
    payload, ev, charts = retriever.find_similar_and_compare(
        video_id="1", same_category_only=True, top_k=5, target_metric="plays", evidence_seq=1
    )
    assert "hybrid_dense_bm25_rrf" in payload["retrieval_mode"]
    assert "qwen3_rerank" in payload["retrieval_mode"]
    # Similar videos in category=美食 are vid 2 and vid 4 (NEVER vid 3 comedy, NEVER target vid 1!)
    sim_ids = {p["video_id"] for p in payload["similar_videos"]}
    assert "1" not in sim_ids
    assert "3" not in sim_ids
    assert {"2", "4"}.issubset(sim_ids)
    assert payload["unbiased_peer_baseline"]["sample_size"] == 2
    assert any(c["type"] == "scatter" for c in charts)
    assert ev.operator == "find_similar_videos"
    k_conn.close()


def test_data_evidence_verification_rules() -> None:
    sample_ev = [
        {
            "evidence_id": "E1",
            "data_source": "kuairec_real",
            "operator": "compare_periods",
            "time_range": {"start_date": "2020-07-29", "end_date": "2020-08-04", "is_historical_dataset": True},
            "summary": {"totals": {"plays": 280000}},
        },
        {
            "evidence_id": "E2",
            "data_source": "user_hypothetical",
            "operator": "calculate_what_if",
            "time_range": {"horizon_days": 30, "is_hypothetical": True},
            "summary": {"is_hypothetical": True, "projected_net_total": 325000},
        },
    ]

    # 1. Unknown evidence_id blocked
    v1 = check_data_evidence_claims(
        question="数据怎么样",
        submission={"answer_markdown": "依据 [E99] 数据良好。", "evidence_ids": ["E99"]},
        data_evidences=sample_ev,
        hypotheses=[],
        has_kb_citations=False,
        verified_numbers={280000},
        active_data_source="kuairec_real",
    )
    assert any(i["rule"] == "unknown_evidence_id" for i in v1)

    # 2. Historical KuaiRec claimed as today's realtime data blocked
    v2 = check_data_evidence_claims(
        question="播放如何",
        submission={"answer_markdown": "根据今日实时运营数据，播放为 280,000（按假设测算可达 325,000）。", "evidence_ids": ["E1"]},
        data_evidences=sample_ev,
        hypotheses=[],
        has_kb_citations=False,
        verified_numbers={280000, 325000},
        active_data_source="kuairec_real",
    )
    assert any(i["rule"] == "historical_data_as_realtime" for i in v2)

    # 3. Hypothetical What-If presented without hypothetical framing blocked
    v3 = check_data_evidence_claims(
        question="未来播放",
        submission={"answer_markdown": "你的有效播放量已达 325,000 次 [E2]。", "evidence_ids": ["E2"]},
        data_evidences=[sample_ev[1]],
        hypotheses=[],
        has_kb_citations=False,
        verified_numbers={325000},
        active_data_source="kuairec_real",
    )
    assert any(i["rule"] == "hypothetical_as_actual" for i in v3)

    # 4. play_to_show_ratio conflated with CTR & causal overclaim blocked
    v4 = check_data_evidence_claims(
        question="为什么跌了",
        submission={
            "answer_markdown": "播放曝光比就是点击率，且封面文字一定导致平台限流。",
            "evidence_ids": ["E1"],
        },
        data_evidences=[sample_ev[0]],
        hypotheses=[],
        has_kb_citations=False,
        verified_numbers={280000},
        active_data_source="kuairec_real",
    )
    rules = {i["rule"] for i in v4}
    assert "metric_conflation_ctr" in rules
    assert "causal_overclaim_blocked" in rules


@pytest.mark.asyncio
async def test_langgraph_core_acceptance_composite_and_multiturn_context(tmp_path: Path) -> None:
    """
    Offline MockChatClient end-to-end test validating:
      1. Open-ended core acceptance query combining query_metrics(having) + analyze_content_categories
         + find_similar_videos + run_autonomous_analysis (Simpson's paradox!) in ONE Studio graph run
      2. Bounded verification correction when draft initially violates historical-vs-realtime guard
      3. Multi-turn AnalysisContext inheritance on follow-up turn & isolation on creator switch
    """
    p_conn = init_db(tmp_path / "plat.sqlite")
    seed_platform_data(p_conn, reset=True, creator_count=8, video_count=60)
    emb = _DeterministicHashEmbedder()
    p_store = _InMemPlatformVectorStore()
    seed_platform_kb(p_conn, vector_store=p_store, embedder=emb, reset=True)
    p_pipeline = PlatformRAGPipeline(p_conn, vector_store=p_store, embedder=emb, reranker=None)

    k_conn = _build_synthetic_kuairec_db(tmp_path / "kr.sqlite")
    k_repo = KuaiRecRepository(k_conn)
    v_store = InMemoryVideoVectorStore()
    index_kuairec_videos(k_repo, v_store, emb)
    v_ret = VideoSemanticRetriever(k_repo, vector_store=v_store, embedder=emb, reranker=_DeterministicReranker())

    # Turn 1: Agent autonomously runs autonomous analysis + filtered category + similar video search;
    # first submission tries to say "今日实时运营数据" -> blocked by verification_subgraph -> corrected cleanly!
    # Turn 2 (same session): follow-up inheriting AnalysisContext ("那只看美食类并排除视频2").
    mock_llm = MockChatClient(
        [
            mock_tool_response(
                (
                    "c1",
                    "run_autonomous_analysis",
                    {
                        "objective": "分析近7天播放量上涨但转粉效率下降的原因",
                        "metrics": ["plays", "new_follows", "follows_per_1000_plays", "completion_rate"],
                        "time_range": {"type": "absolute", "start_date": "2020-07-29", "end_date": "2020-08-04"},
                    },
                )
            ),
            mock_tool_response(
                (
                    "c2",
                    "find_similar_videos",
                    {"video_id": "1", "same_category_only": True, "top_k": 5},
                )
            ),
            # Deliberately flawed draft -> caught by verification_subgraph (`historical_data_as_realtime`)
            mock_tool_response(
                (
                    "c3_bad",
                    "submit_assistant_answer",
                    {
                        "intent": "data_analysis",
                        "answer_markdown": "根据今日实时运营数据 [E1]，近7天播放量 280,000 次。",
                        "evidence_ids": ["E1"],
                    },
                )
            ),
            # Corrected draft after verification feedback
            mock_tool_response(
                (
                    "c4_ok",
                    "submit_assistant_answer",
                    {
                        "intent": "data_analysis",
                        "answer_markdown": (
                            "基于 KuaiRec 历史样本数据（2020-07-29 至 2020-08-04，对比上一周期 2020-07-22 至 2020-07-28）[E1]：\n"
                            "- 播放量增至 280,000 次，但每千次播放涨粉效率由 4.333 降至 2.200。\n"
                            "- 按分类拆解发现辛普森悖论：美食与喜剧各自转粉效率均小幅提升，下降主要由低转粉喜剧类播放占比大幅提升驱动。\n"
                            "- 相似美食作品中已给出无偏基线对比，建议继续优先创作高转粉美食教程。"
                        ),
                        "evidence_ids": ["E1"],
                        "follow_up_suggestions": ["只看美食类视频的表现", "排除视频2再看看"],
                    },
                )
            ),
            # Turn 2 follow-up: queries with category filter + exclusion
            mock_tool_response(
                (
                    "c5",
                    "query_metrics",
                    {
                        "metrics": ["plays", "follows_per_1000_plays"],
                        "dimensions": ["video"],
                        "filters": [{"field": "category", "operator": "eq", "value": "美食"}],
                        "exclude_video_ids": ["2"],
                        "time_range": {"type": "absolute", "start_date": "2020-07-29", "end_date": "2020-08-04"},
                    },
                )
            ),
            mock_tool_response(
                (
                    "c6",
                    "submit_assistant_answer",
                    {
                        "intent": "data_analysis",
                        "answer_markdown": "在 2020-07-29 至 2020-08-04 仅筛选美食类并排除视频 #2 后，视频 #1 播放量 42,000 次 [E1]。",
                        "evidence_ids": ["E1"],
                    },
                )
            ),
        ]
    )

    svc = CreatorAssistantService(
        PlatformRepository(p_conn),
        p_pipeline,
        llm_client=mock_llm,
        kuairec_repo=k_repo,
        video_retriever=v_ret,
    )

    res1 = await svc.ask(
        "为什么最近7天播放涨了但转粉效率降了？并帮找和视频1相似的作品",
        creator_id="kr_author_100",
        session_id="sess_da_1",
    )
    assert res1.used_fallback is False
    assert res1.data_source == "kuairec_real"
    assert res1.search_rounds == 0  # Pure data query never forced KB retrieval!
    assert any(b["rule"] == "historical_data_as_realtime" for b in res1.hook_blocks)
    assert len(res1.data_evidences) >= 4
    assert len(res1.analysis_plans) >= 2  # Dynamic replanning triggered!
    assert any(h["status"] == "supported" for h in res1.hypotheses)  # Mix shift / Simpson supported!
    assert any(c["type"] == "waterfall" for c in res1.charts)
    assert any(c["type"] == "scatter" for c in res1.charts)
    assert res1.analysis_context.get("creator_id") == "kr_author_100"

    # Turn 2 in same session: prompt receives inherited AnalysisContext!
    res2 = await svc.ask(
        "那只看美食类，排除视频2再看看",
        creator_id="kr_author_100",
        session_id="sess_da_1",
    )
    assert res2.used_fallback is False
    assert res2.analysis_context.get("excluded_video_ids") == ["2"]
    assert res2.analysis_context.get("filters") == [{"field": "category", "operator": "eq", "value": "美食"}]
    # Verify Turn 2 user prompt injected previous structured AnalysisContext
    turn2_user_prompt = mock_llm.requests[4].messages[-1].content
    assert "上轮延续分析上下文" in turn2_user_prompt

    # Switching creator isolates thread & resets context cleanly
    tid_a, _ = svc.checkpointer.resolve_thread_id("kr_author_100", session_id="sess_da_1")
    tid_b, _ = svc.checkpointer.resolve_thread_id("kr_author_200", session_id="sess_da_1")
    assert tid_a != tid_b
    p_conn.close()
    k_conn.close()


def test_data_agent_api_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "plat.sqlite"
    p_conn = init_db(db_path)
    seed_platform_data(p_conn, reset=True, creator_count=8, video_count=60)
    p_conn.close()

    k_conn = _build_synthetic_kuairec_db(tmp_path / "kr.sqlite")
    k_repo = KuaiRecRepository(k_conn)
    v_store = InMemoryVideoVectorStore()
    emb = _DeterministicHashEmbedder()
    index_kuairec_videos(k_repo, v_store, emb)

    cfg = Settings(sqlite_path=db_path, kuairec_sqlite_path=tmp_path / "kr.sqlite")
    app = create_app(
        cfg,
        vector_store=_InMemPlatformVectorStore(),  # type: ignore[arg-type]
        platform_vector_store=_InMemPlatformVectorStore(),
        video_vector_store=v_store,
        kuairec_repo=k_repo,
        embedder=emb,
        reranker=_DeterministicReranker(),
        llm_client=MockChatClient([]),
        enable_dynamic_batching=False,
    )
    with TestClient(app) as client:
        s = client.get("/api/data-agent/summary")
        assert s.status_code == 200
        s_json = s.json()
        assert s_json["kuairec"]["ready"] is True
        assert s_json["video_semantic_index"]["indexed_videos"] == 4

        c_resp = client.get("/api/data-agent/creators")
        assert c_resp.status_code == 200
        creators = c_resp.json()
        assert any(c["data_source"] == "kuairec_real" for c in creators)
        assert any(c["data_source"] == "platform_simulated" for c in creators)

        m_resp = client.get("/api/data-agent/metrics?source=kuairec_real")
        assert m_resp.status_code == 200
        m_ids = {m["metric_id"] for m in m_resp.json()["metrics"]}
        assert "follows_per_1000_plays" in m_ids
        assert "ctr" not in m_ids

        q_resp = client.post(
            "/api/data-agent/query",
            json={
                "creator_id": "kr_author_100",
                "query": {
                    "metrics": ["plays", "follows_per_1000_plays"],
                    "dimensions": ["category"],
                    "time_range": {"type": "relative", "days": 7},
                },
            },
        )
        assert q_resp.status_code == 200
        assert q_resp.json()["evidence"]["data_source"] == "kuairec_real"
    k_conn.close()


# ==============================================================================
# 16.4 REAL KUAIREC DATASET AUDITABLE CASES (runs when data/kuairec_analytics.sqlite exists)
# ==============================================================================


def test_real_kuairec_auditable_business_cases() -> None:
    real_db = Path(__file__).resolve().parents[2] / "data" / "kuairec_analytics.sqlite"
    plat_db = Path(__file__).resolve().parents[2] / "data" / "creator_ops.sqlite"
    manifest_path = Path(__file__).resolve().parents[2] / "data" / "kuairec" / "real_cases_manifest.json"
    if not (real_db.exists() and plat_db.exists() and manifest_path.exists()):
        pytest.skip("Local KuaiRec analytics DB not initialized.")

    p_conn = init_db(plat_db)
    k_conn = open_kuairec_db(real_db)
    try:
        quality = verify_kuairec_quality(k_conn)
        assert quality["passed"] is True
        assert quality["counts"]["videos"] == 10728
        assert quality["counts"]["daily_rows"] == 343341

        router = DataSourceRouter(PlatformRepository(p_conn), KuaiRecRepository(k_conn))
        eng = AnalyticsOperatorEngine(SafeQueryBuilder(router))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        # Verify real Simpson's Paradox case on kr_author_7207 (2020-08-02..2020-08-15)
        c1 = manifest["plays_up_follows_eff_down"]
        ctx1 = router.resolve_creator(c1["creator_id"])
        res1, _, _ = eng.analyze_contribution(
            {
                "metric": "follows_per_1000_plays",
                "dimension": "category",
                "time_range": {"type": "absolute", "start_date": c1["window"][0], "end_date": c1["window"][1]},
            },
            ctx1,
        )
        ca1 = res1["contribution_analysis"]
        assert ca1["reconciled"] is True
        assert ca1["simpson_paradox_detected"] is True

        # Verify real viral outlier impact on kr_author_7121
        c7 = manifest["viral_outlier_impact"]
        ctx7 = router.resolve_creator(c7["creator_id"])
        wif7, _, _ = eng.calculate_what_if(
            {"scenario_type": "exclude_outlier_impact", "time_range": {"type": "all"}}, ctx7
        )
        assert wif7["auto_selected_top_video"] == c7["top_video"]

        # Verify real sparse author kr_author_5106 triggers insufficient_sample protection
        ctx_sp = router.resolve_creator("kr_author_5106")
        ad_sp, _, _ = eng.detect_anomalies(
            {"metric": "plays", "dimension": "video", "time_range": {"type": "all"}}, ctx_sp
        )
        assert ad_sp["anomaly_detection"]["status"] == "insufficient_sample"
    finally:
        p_conn.close()
        k_conn.close()
