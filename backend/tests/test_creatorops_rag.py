"""Offline checks of programmatic decisions, judge pairing and the video field holdout."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing

import pytest

from creator_ops.platform_kb import PLATFORM_KB_CORPUS
from evals.creatorops_bench.runtime import Row, digest, save
from evals.creatorops_rag import judge, metrics, report, video


def test_partial_recall_repeated_hits_and_unanswerable() -> None:
    score = metrics.rank_metrics({"a", "b"}, ["x", "a", "a", "y", "z", "b"])
    assert not score["hit1"] and score["hit3"] and score["hit5"]
    assert score["rr5"] == score["recall5"] == 0.5
    assert score["hits"] == 1 and not score["all5"]
    assert score["ndcg5"] == pytest.approx(1 / (math.log2(3) + 1))
    perfect = metrics.rank_metrics({"a", "b"}, ["b", "a"])
    assert perfect["ndcg5"] == 1 and perfect["all5"]
    assert metrics.rank_metrics({"a"}, [])["rr5"] == 0
    assert all(v is None for v in metrics.rank_metrics(set(), ["a"]).values())


def _trace() -> tuple[Row, Row, Row]:
    gold = dict(doc_id="d", status="current", client_platform="web", content="答复限时三天")
    outside = dict(gold, client_platform="ios", doc_id="other")
    lookup = {"a": gold, "b": outside}
    q = dict(
        id="test",
        query="多久？",
        group="single",
        family=1,
        filt={"client_platform": "web"},
        expected={"d": "限时三天"},
        patterns=["三天"],
    )
    citations = [
        dict(parent=k, doc=row["doc_id"], text=row["content"], allowed=k == "a", ref=f"P1-C{i}")
        for i, (k, row) in enumerate(lookup.items(), 1)
    ]
    r = dict(
        id="test",
        direct=dict(query=q["query"], filters=q["filt"], refs=[]),
        rounds=[dict(refs=citations, gate=True, evidence={"pairs": 2})],
        searches=1,
        final=["P1-C1"],
        answer="三天 [P1-C1]",
        fallback=False,
        usage={"total_tokens": 7},
        latency_ms=10,
        llm_calls=1,
        retries=0,
    )
    return q, r, lookup


def test_scope_text_and_citation_provenance():
    q, r, lookup = _trace()
    assert metrics.agent_score(q, r, lookup, {})["auto_pass"]
    r["final"].append("P1-C2")
    score = metrics.agent_score(q, r, lookup, {})
    assert score["final_all"] and score["outside"] == ["b"] and not score["auto_pass"]
    r["final"] = ["P1-C2"]
    score = metrics.agent_score(q, r, lookup, {})
    assert score["all5"] and not score["final_all"] and score["unsubmitted"] == ["P1-C1"]
    r["final"] = ["P2-C1"]
    with pytest.raises(ValueError, match="structured reference"):
        metrics.resolve(q, r, lookup)
    r["rounds"][0]["refs"][0]["text"] = "答复限时四天"
    with pytest.raises(ValueError, match="Invalid document"):
        metrics.resolve(q, r, lookup)
    with pytest.raises(ValueError, match="unique"):
        metrics.targets(q, dict(lookup, duplicate=lookup["a"]))
    with pytest.raises(ValueError, match="unique"):
        metrics.targets(dict(q, filt={"client_platform": "ios"}), lookup)


@pytest.mark.parametrize(
    "change",
    [
        dict(fallback=True),
        dict(answer="两天"),
        dict(answer="三天[P2-C1]"),
        dict(answer="三天，2+2=3"),
    ],
)
def test_complete_retrieval_does_not_imply_correct_answer(change):
    q, r, lookup = _trace()
    score = metrics.agent_score(q, dict(r, **change), lookup, {})
    assert score["all5"] and score["final_all"] and not score["auto_pass"]


def test_no_gold_never_earns_automatic_pass():
    q, r, lookup = _trace()
    q.update(expected={}, patterns=[], group="unknown")
    r.update(final=[], answer="没有查到所需规则，无法确认。")
    result = metrics.agent_score(q, r, lookup, {})
    assert result["refusal"]["marker"] and result["gate_any"]
    assert result["auto_pass"] is result["all5"] is result["final_all"] is None
    assert not metrics.refusal_check(q, r["answer"], True, [])["marker"]
    assert not metrics.refusal_check(q, "答复限时三天。", False, [])["marker"]


def test_eligibility_from_rule_table_and_equation_from_text():
    q = dict(id="t", query="假定粉丝数为9800人，仅就粉丝量来说，还差几人能申请星火商单？")
    rules = {"brand": [dict(metric="follower_count", threshold=10000, op=">=")]}
    lookup = {"a": dict(content="星火商单准入", rule_ref="brand")}
    result = metrics.condition_check(q, "9800人还差50人。", {"a"}, lookup, rules)
    assert result["gap"] == 200 and not result["meets"] and result["error"]
    eq = metrics.equations(
        "**10,000 − 9,800 = 50 人**。1＋2＝3，1-2=−1。1+2=3万。0.5+1=1.5。1+2=3%。"
    )
    assert [e["ok"] for e in eq] == [False, True, True]
    assert eq[0]["expected"] == 200


@pytest.mark.parametrize(("minutes", "meets"), [(29, False), (30, False), (31, True)])
def test_deadline_has_no_rounded_gap(minutes, meets):
    q = dict(id="t", query=f"定时还剩{minutes}分钟，能取消吗？")
    lookup = {"a": dict(content=PLATFORM_KB_CORPUS[4].content)}
    result = metrics.condition_check(q, f"剩{minutes}分钟可以取消。", {"a"}, lookup, {})
    assert result["operator"] == ">" and result["threshold"] == 30 and result["gap"] is None
    assert result["meets"] == meets and bool(result["error"]) != meets


def test_time_summary_and_paired_percentiles():
    def row(i, ms):
        return dict(id=i, latency_ms=ms, group="single", fallback=False, retries=0)

    before = [row(1, 100), row(2, 200), row(3, 800)]
    after = [row(1, 200), row(2, 300), dict(row(3, 400), retries=1, fallback=True)]
    assert report.latencies(after, "latency_ms") == dict(mean_ms=300, p50_ms=300, p95_ms=390)
    data = {
        (r["scope"], r["statistic"]): r for r in report.latency_impact(before, after, draws=100)
    }
    assert data["all", "mean"]["faster"] == 1
    assert data["all", "p50"]["delta_ms"] == 100
    assert data["all", "p95"]["delta_ms"] == pytest.approx(-350)
    assert data["no_retry", "mean"]["n"] == 2
    assert data["no_fallback", "mean"]["low_ms"] == 100
    with pytest.raises(ValueError, match="Unpaired"):
        list(report.latency_impact(before, after[::-1]))
    with pytest.raises(ValueError, match="invalid duration"):
        report.latencies([row(1, -2)], "latency_ms")


def test_paired_effect_direction_and_clusters():
    diff = report.paired([0, 0, 1], [1, 1, 0], [1, 1, 2], draws=500)
    assert (diff["clusters"], diff["up"], diff["down"], diff["delta"]) == (2, 2, 1, 1 / 3)
    assert (diff["low"], diff["high"]) == (-1, 1)
    assert report.paired([0, 0, 0], [1, 1, 1], test=True, draws=20)["p"] == 0.25
    with pytest.raises(ValueError, match="Unpaired"):
        report.paired([0], [])
    with pytest.raises(ValueError, match="integer"):
        report.paired([0, 1], [1, 1], [1, 1], test=True, draws=20)


RATING = dict(
    overall=47,
    context=73,
    relevance=91,
    faithfulness=None,
    completeness=85,
    reason="材料不够",
    conflict="",
)


@pytest.mark.parametrize("invalid", [-1, 100.01, 101, 1.0, True, "75", None])
def test_direct_score_validation(invalid):
    with pytest.raises(ValueError, match="direct score"):
        judge.require(dict(RATING, overall=invalid), {"标准依据": ["a"]})


def test_judge_ids_nulls_and_integrity(tmp_path):
    docs = {"q": {"标准依据": []}, "p": {"标准依据": ["a"]}}
    null = dict(RATING, context=None)
    assert judge.require(null, docs["q"]) == null
    with pytest.raises(ValueError, match="null"):
        judge.require(RATING, docs["q"])
    with pytest.raises(ValueError, match="direct score"):
        judge.require(null, docs["p"])
    with pytest.raises(ValueError, match="review IDs"):
        judge.unpack('{"R2":{}}', ["q"], docs)
    with pytest.raises(ValueError, match="Duplicate key"):
        judge.unpack('{"R1":{},"R1":{}}', ["q"], docs)
    meta = dict(batches={"carbon": [["q"], ["p"]]}, prompts={"carbon": ["a", "b"]})
    row = (
        json.dumps(
            dict(
                batch=0, model=judge.MODELS["carbon"], prompt="a", num_turns=1, ratings={"q": null}
            )
        )
        + "\n"
    )
    path = tmp_path / "carbon.jsonl"
    path.write_text(row, encoding="utf8")
    assert judge.checked(tmp_path, "carbon", meta, docs, complete=False) == {"q": null}
    with pytest.raises(ValueError, match="Missing"):
        judge.checked(tmp_path, "carbon", meta, docs)
    path.write_text(row * 2, encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        judge.checked(tmp_path, "carbon", meta, docs, complete=False)
    path.write_text(row.replace('"batch": 0', '"batch": 1'), encoding="utf8")
    with pytest.raises(ValueError, match="Changed judge"):
        judge.checked(tmp_path, "carbon", meta, docs, complete=False)


def test_cover_held_out_across_both_indexes_and_one_per_author(monkeypatch):
    def db(_):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE kr_videos(video_id,author_id,manual_cover_text,caption,topic_tags_json,video_tag_name,first_level_category_name,second_level_category_name,third_level_category_name)"
        )
        conn.executemany(
            "INSERT INTO kr_videos VALUES(?,?,?,?, '[]',NULL,NULL,NULL,NULL)",
            [
                (1, 1, "春季田野的颜色", "清晨散步路过这片稻田"),
                (2, 1, "黎明大山的景色", "清晨散步路过这片山谷"),
                (3, 2, "夏日天空云彩", "夏日天空云彩真漂亮"),
                (4, 3, "秋季田野的色彩", "秋季田野的色调好看"),
                (5, 4, "秋季，田野的色彩", "画画日记水彩一级入门"),
                (6, 5, "冬天到了小雪纷飞", "冬天到了小雪纷纷"),
            ],
        )
        return conn

    monkeypatch.setattr(video, "readonly", db)
    texts, fields, queries, eligible = video.corpus()
    assert len(texts) == len(fields) == 6 and len(queries) == 1 and eligible == 2
    assert all("封面:" not in value for value in texts.values())
    assert all(v[1] == "" for v in fields.values())
    assert video.grams("小熊猫，小熊ＡＢ12") == ["小熊", "熊猫", "ab12"]
    with closing(sqlite3.connect(":memory:")) as conn:
        video.sparse_index(conn, fields)
        assert set(video.search(conn, "路过", bigram=True)) == {1, 2}
    assert video.fuse([2, 1], [1, 2]) == [1, 2]


@pytest.mark.parametrize("defect", ["scores", "id", "repeat", "rrf"])
def test_reject_changed_candidates(tmp_path, monkeypatch, defect):
    texts, fields, qs = {1: "a", 2: "b"}, {1: [], 2: []}, [dict(id=1, author=3, overlap=False)]
    monkeypatch.setattr(video, "corpus", lambda: (texts, fields, qs, 1))
    save(
        tmp_path / "manifest.json",
        dict(
            corpus=digest([texts, fields]),
            queries=digest(qs),
            n=1,
            eligible=1,
            documents=2,
            arms=video.ARMS,
            rrf_k=60,
            recall_k=50,
            rerank_k=20,
        ),
    )
    dense = [1, 1] if defect == "repeat" else [1, 2]
    ranked = video.fuse(dense, [])
    save(
        tmp_path / "candidates.json",
        [
            dict(
                id=1,
                dense=dense,
                bm25=[],
                bigram=[],
                rrf=ranked,
                rrf_bigram=[] if defect == "rrf" else ranked,
            )
        ],
    )
    record = dict(
        id=2 if defect == "id" else 1,
        rerank=ranked,
        scores=[] if defect == "scores" else [0.7] * len(ranked),
    )
    (tmp_path / "rerank.jsonl").write_text(json.dumps(record), encoding="utf8")
    with pytest.raises(ValueError, match=r"Unpaired rerank|Changed RRF|Invalid video"):
        report.video_scores(tmp_path)
