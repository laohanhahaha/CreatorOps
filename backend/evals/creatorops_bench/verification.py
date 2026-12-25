"""只读复核 CreatorOps 的首次核验和多轮上下文，结果以 JSON 输出到标准输出。"""

import asyncio
import json
from contextlib import closing

from creator_ops.data_sources.kuairec_repo import KuaiRecRepository
from creator_ops.graphs import CreatorAssistantService
from creator_ops.models import MockChatClient, mock_tool_response
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from evals.creatorops_bench.runtime import Row, readonly

CREATOR = "kr_author_6687"
QUESTION = "2020年8月16日至29日与前14天相比，全部样本作品每千次播放新增关注的相对变化是多少？"
BASE_ANSWER = (
    "KuaiRec 历史样本，2020-08-16 至 08-29 对比前14天，每千次播放新增关注下降29.45% [E1]。"
)


def analyze(index, exclusions=None):
    args = dict(
        metric="follows_per_1000_plays",
        dimension="category",
        time_range={"type": "absolute", "start_date": "2020-08-16", "end_date": "2020-08-29"},
    )
    if exclusions is not None:
        args.update(exclude_video_ids=exclusions)
    return mock_tool_response(("op" + str(index), "analyze_contribution", args))


def submit(index, text):
    return mock_tool_response(
        (
            "submit" + str(index),
            "submit_assistant_answer",
            dict(intent="data_analysis", answer_markdown=text, evidence_ids=["E1"]),
        )
    )


def make_service(platform_db, analytics_db, script):
    return CreatorAssistantService(
        PlatformRepository(platform_db),
        PlatformRAGPipeline(platform_db),
        kuairec_repo=KuaiRecRepository(analytics_db),
        llm_client=MockChatClient(script),
    )


# 对照样例固定首轮证据，只测试一次提交。没有模拟模型的后续纠错。
CASES = [
    ("correct", True, BASE_ANSWER),
    ("reversed_direction", False, BASE_ANSWER.replace("下降", "上升")),
    ("different_population", False, BASE_ANSWER.replace("29.45", "5.50")),
    ("historical_disclaimer", True, BASE_ANSWER + "仅为历史样本，不代表当前实时运营数据。"),
    ("false_realtime", False, BASE_ANSWER + "这些数据是当前实时运营数据。"),
    ("quoted_numeric_arrow", True, BASE_ANSWER + "每千次播放新增关注为「1.813 → 1.279」。"),
    ("numeric_arrow", True, BASE_ANSWER + "每千次播放新增关注为 1.813 → 1.279。"),
    ("unsupported_path", False, BASE_ANSWER + "操作入口为「我的 → 设置」。"),
]


def reference(conn):
    """从日表直接聚合，独立于项目的指标算子和核验函数。"""

    def period(start, end, skip=None):
        videos, plays, follows = conn.execute(
            """SELECT COUNT(DISTINCT video_id), SUM(play_cnt), SUM(follow_cnt)
               FROM kr_video_daily_metrics WHERE author_id=6687
               AND metric_date BETWEEN ? AND ? AND (? IS NULL OR video_id <> ?)""",
            (start, end, skip, skip),
        ).fetchone()
        return dict(videos=videos, plays=plays, follows=follows, per_1000=1000 * follows / plays)

    prev = period("2020-08-02", "2020-08-15")
    full = period("2020-08-16", "2020-08-29")
    subset = period("2020-08-16", "2020-08-29", 9219)
    for row in (full, subset):
        row["delta_pct"] = round(100 * (row["per_1000"] / prev["per_1000"] - 1), 2)
    if (full["videos"], full["delta_pct"], subset["videos"], subset["delta_pct"]) != (
        6,
        -29.45,
        5,
        -5.50,
    ):
        raise ValueError("样本或日期口径已变化，须重新核对参考答案。")
    return dict(previous=prev, full=full, excluding_9219=subset)


def observed(result):
    (evidence,) = result.data_evidences
    first_check = next(t for t in result.timing["events"] if t["kind"] == "verification")
    summary = evidence["summary"]
    return dict(
        first_verdict=first_check["verdict"],
        rules=[b["rule"] for b in result.hook_blocks],
        evidence_id=evidence["evidence_id"],
        sample_videos=summary["sample_videos"],
        delta_pct=summary["contribution_analysis"]["total_delta_pct"],
        evidence_exclusions=summary["excluded_video_ids"],
        saved_exclusions=result.analysis_context.get("excluded_video_ids", []),
    )


async def run(platform_db, analytics_db) -> Row:
    gold = reference(analytics_db)
    checks = []
    for name, expected, answer in CASES:
        service = make_service(platform_db, analytics_db, [analyze(1), submit(1, answer)])
        result = await service.ask(QUESTION, creator_id=CREATOR)
        observation = observed(result)
        if (
            observation["evidence_id"],
            observation["sample_videos"],
            observation["delta_pct"],
            observation["evidence_exclusions"],
        ) != ("E1", 6, -29.45, []):
            raise ValueError("工具证据发生变化，无法做同证据对照。")
        approved = observation["first_verdict"] == "approved"
        checks.append(
            dict(
                case=name,
                text=answer,
                expected_approve=expected,
                matches_expected=expected == approved,
                delivered_verbatim=result.answer_markdown == answer,
                **observation,
            )
        )
    branches = []
    subset_answer = BASE_ANSWER.replace("29.45", "5.50").replace(
        "历史样本", "历史样本，剔除视频 #9219"
    )
    for label, second in [("omitted", None), ("empty_list", [])]:
        calls = [
            analyze(1, ["9219"]),
            submit(1, subset_answer),
            analyze(2, second),
            submit(2, BASE_ANSWER),
            analyze(3, []),
            submit(3, BASE_ANSWER),
        ]
        service = make_service(platform_db, analytics_db, calls)
        assert isinstance(service.llm, MockChatClient)
        steps = []
        for index, question in enumerate(
            [
                "排除视频 #9219 后再算，" + QUESTION.replace("全部样本作品", "其余作品"),
                "两段时间不变，恢复全部作品，不排除任何视频。",
                "继续看全部作品，再核对一次。",
            ]
        ):
            request_index = len(service.llm.requests)
            result = await service.ask(question, creator_id=CREATOR, session_id="test-" + label)
            prompt = service.llm.requests[request_index].messages[-1].content
            observation = observed(result)
            expected = ["9219"] if index == 0 else []
            steps.append(
                dict(
                    question=question,
                    expected_exclusions=expected,
                    stale_exclusion_in_turn_3_prompt=(
                        "excluded_video_ids" in prompt and "9219" in prompt
                    )
                    if index == 2
                    else None,
                    scope_matches=observation["saved_exclusions"]
                    == observation["evidence_exclusions"]
                    == expected,
                    **observation,
                )
            )
        branches.append(dict(turn_2_exclude_video_ids=label, turns=steps))
    return dict(
        model="MockChatClient",
        creator=CREATOR,
        question=QUESTION,
        sql_reference=gold,
        first_submissions=checks,
        context_branches=branches,
    )


if __name__ == "__main__":
    with (
        closing(readonly(0)) as platform_db,
        closing(readonly(1)) as analytics_db,
    ):
        print(json.dumps(asyncio.run(run(platform_db, analytics_db)), ensure_ascii=False, indent=2))
