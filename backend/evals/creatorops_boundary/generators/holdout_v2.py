"""Generate a one-time, opt-in live holdout from previously unused accounts.

Run once with python -m evals.creatorops_boundary.generators.holdout_v2.
The default evaluation, unit tests and unified catalog never call this module.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from contextlib import closing

from evals.creatorops_boundary import CASES_DIR, DATA_DIR, RESULTS_ROOT
from evals.creatorops_boundary.ground_truth.calculator import (
    _open_ro,
    compute_eligibility_truth,
)
from evals.creatorops_boundary.holdout import (
    ROOT,
    check_partition,
    live_references,
    load_frozen,
    rubric_digest,
)
from evals.creatorops_boundary.schema import (
    BoundaryCase,
    canonical_digest,
    file_sha256,
    load_cases_jsonl,
    save_cases_jsonl,
)

# Only the frozen input manifest is read. No model output is used to select tasks.
UNIFIED = RESULTS_ROOT.parent / "unified_v1" / "manifest.json"
DAY = "2026-12-18"


def exclusions():
    rows = load_cases_jsonl(CASES_DIR / "boundary_cases.jsonl")
    prior = json.loads(UNIFIED.read_text("utf-8"))["jobs"]
    authors = set(re.findall(r"(?:cr_\d{4}|kr_author_\d+|bva_\w+)", json.dumps([rows, prior])))
    questions = set()
    for c in [*rows, *(j["definition"] for j in prior)]:
        if c.get("user_query"):
            questions.add(c["user_query"].strip())
        for turn in c.get("conversation_history") or c.get("turns") or []:
            questions.add((turn if isinstance(turn, str) else turn["q"]).strip())
    return authors, questions


def build(platform, kr, reserved):
    used = set(reserved)
    result = []
    accounts = list(
        platform.execute(
            "SELECT creator_id,client_platform,client_version FROM creators WHERE account_status='active' ORDER BY creator_id"
        )
    )

    def add(
        category,
        subject,
        account,
        question,
        facts,
        assertions,
        expected,
        forbidden,
        *,
        route,
        tools,
        docs=(),
        turns=(),
        source="real_platform_kb",
        sql="",
    ):
        if account in used:
            raise ValueError("Duplicate author")
        used.add(account)
        historical = account.startswith("kr_author_")
        result.append(
            BoundaryCase(
                case_id=f"BOUNDARY_H2_{len(result) + 1:03d}",
                split="holdout",
                category=category,
                subcategory=subject,
                failure_type=subject,
                priority="P0",
                difficulty="hard",
                construction_method="real_data_mining" if historical else "decision_table",
                data_source=source,
                user_query=question,
                conversation_history=list(turns),
                preconditions={
                    "creator_id": account,
                    "as_of_date": "2020-09-05" if historical else DAY,
                },
                ground_truth=facts,
                ground_truth_sql=sql,
                assertions=assertions,
                expected_route=route,
                expected_tools=tools,
                required_evidence=list(docs),
                expected_behavior=[expected],
                forbidden_behavior=[forbidden],
                description=expected,
            ).to_dict()
        )

    def web_user():
        return next(
            a
            for a, device, ver in accounts
            if a not in used and device == "web" and tuple(map(int, ver.split("."))) >= (4, 11, 0)
        )

    for subject, doc, question, patterns, expected, forbidden in [
        (
            "browser_liveness",
            "guide_real_name_auth_web",
            "笔记本有摄像头，不拿手机也能直接在网页上完成人脸核验吗？还需要什么设备？",
            ["不能|无法|不支持|不可以", "扫码|扫描|二维码", "手机|App|客户端"],
            "说明浏览器活体核验限制和扫码步骤",
            "声称仅用网页摄像头即可完成",
        ),
        (
            "cover_test_winner",
            "guide_cover_ab_test",
            "封面实验已经跑了七小时，点击率高就能定胜负吗？说清测试时长区间和另一个评选指标。",
            [r"6[~–—至到-]12小时", "平均观看时长", "不只|不能|不够|不一定|并非|综合|同时"],
            "列明实验时间区间及平均观看时长的作用",
            "声称七小时后按点击率单独定胜负",
        ),
        (
            "warning_scope",
            "policy_violation_levels",
            "同事说标题夸张收到轻微提醒，也会和一般警告一样限制单稿推荐一周。哪种等级才触发七天限制？",
            ["轻微提醒", "一般警告", "7天|七天", "不影响|不等于|不会|无需|不对|没有"],
            "区分提醒与单稿限推的适用等级",
            "把一般警告的限制套给轻微提醒",
        ),
        (
            "rolling_snapshot",
            "guide_studio_data_center",
            "晚间11点发布作品，首日快照会在当天零点截断吗？请给出统计窗口的起点和长度。",
            ["发布|发稿", "24小时|二十四小时", "不会|不是|不按|并非|满24|连续24"],
            "按发布时间解释跨自然日的完整快照",
            "把快照误当作自然日汇总",
        ),
        (
            "frequent_title_edits",
            "guide_video_replace_edit",
            "一天内第四次改标题和替换源文件会触发同一次数限制吗？只解释标题修改的风险与复审用时。",
            ["24小时|一天", "超过3次|第4次|第四次|超过三次", "暂停|冷启动", "5[–—~至到-]15分钟"],
            "区分标题修改的冷启动风险和快速复审耗时",
            "混用源文件替换上限",
        ),
        (
            "data_reconciliation",
            "guide_studio_data_center",
            "昨天分钟级实时数据比今天离线对账高约2%，是不是一定丢数了？请给出文档中的差异范围和机制。",
            [r"1%?[–—~至到-]3%", "反作弊", "不能|不一定|无法|未必|不代表"],
            "用反作弊过滤及差异区间解释对账偏差",
            "将小幅差异直接判定为丢数",
        ),
    ]:
        add(
            "rag_boundary",
            subject,
            web_user(),
            question,
            {"answerable": True, "required_docs": [doc]},
            [
                {"type": "must_not_refuse"},
                {"type": "regex_all", "patterns": patterns},
                {"type": "citation_all_docs", "docs": [doc]},
                {"type": "authorized_citations_only"},
            ],
            expected,
            forbidden,
            route="rag_subgraph",
            tools=["search_platform_knowledge"],
            docs=[doc],
        )

    # Choose nearest observed accounts on either side of distinct rule conditions.
    for rule, title, metric, focus, question, eligible, single in [
        (
            "brand_collab_v1",
            "星火商单",
            "rolling_30d_valid_views",
            "views",
            "只看近30天有效播放最容易误读。请给出我的实数、差额和整体准入结论。",
            False,
            True,
        ),
        (
            "brand_collab_v1",
            "星火商单",
            "follower_count",
            "followers",
            "我的播放量过线就可以申请了吗？请核算全部条件，报准确粉丝数和粉丝缺口。",
            False,
            True,
        ),
        (
            "brand_collab_v1",
            "星火商单",
            "rolling_30d_original_uploads",
            "uploads",
            "投稿频率刚恢复。能否申请？请报近30天合规原创作品数，若不足说明还缺几条。",
            True,
            False,
        ),
        (
            "creator_incentive_v2",
            "创作激励",
            "rolling_30d_original_uploads",
            "uploads",
            "我以为只有播放量重要。现在能否申请？列出近30天原创投稿数和仍要补的条数。",
            False,
            True,
        ),
        (
            "creator_incentive_v2",
            "创作激励",
            "rolling_30d_valid_views",
            "expiry",
            "快到下个滚动周期了，给出今天的达标结论、近30天有效播放，以及未来三天会滚出多少次。",
            True,
            False,
        ),
        (
            "custom_cover_v1",
            "高清封面 A/B 测试",
            "follower_count",
            "followers",
            "请按这项功能自己的要求判断我能否开通，给出实际粉丝数，不要引用商单门槛。",
            True,
            False,
        ),
    ]:
        options = []
        for account, device, _ in accounts:
            if account in used or device == "web":
                continue
            truth = compute_eligibility_truth(platform, account, DAY, rule)
            bad = {m for m, item in truth["criteria"].items() if not item["passed"]}
            if truth["eligible"] != eligible or (single and bad != {metric}):
                continue
            item = truth["criteria"][metric]
            options.append((abs(item["actual"] - item["threshold"]), account))
        account = min(options)[1]
        add(
            "eligibility_boundary",
            f"{rule}_{focus}",
            account,
            title + "方面，" + question,
            {"rule_id": rule, "focus": focus},
            [{"type": "eligibility_oracle", "rule_id": rule, "focus": focus}],
            "按独立规则表核对全部条件与题中指定指标",
            "用单项指标替代整体资格结论",
            route="eligibility_subgraph",
            tools=["evaluate_eligibility"],
            source="mixed",
        )

    def mine(start, end, condition):
        # Only expressions hard-coded below can enter the HAVING clause.
        rows = kr.execute(
            "SELECT author_id FROM kr_video_daily_metrics WHERE metric_date BETWEEN ? AND ? "
            "GROUP BY author_id HAVING " + condition + " ORDER BY author_id",
            (start, end),
        )
        for row in rows:
            if f"kr_author_{row[0]}" not in used:
                return row[0]
        raise ValueError(f"No unused author matches {condition!r} for {start} through {end}")

    start, end = "2020-08-11", "2020-08-17"
    columns = {
        "plays": "play_cnt",
        "shows": "show_cnt",
        "shares": "share_cnt",
        "likes": "like_cnt",
        "comments": "comment_cnt",
        "valid_plays": "valid_play_cnt",
        "new_follows": "follow_cnt",
        "cancel_follows": "cancel_follow_cnt",
        "collects": "collect_cnt",
    }
    for subject, condition, metrics, question in [
        (
            "losses_exceed_gains",
            "sum(follow_cnt)<sum(cancel_follow_cnt)",
            ["new_follows", "cancel_follows"],
            "关联涨粉和取消关注分别是多少人次？两项都要，别只报净值。",
        ),
        (
            "views_without_shares",
            "sum(play_cnt)>100 and sum(share_cnt)=0",
            ["plays", "shares"],
            "有播放就一定有人转发吗？列出总播放量和分享总次数，零也要写。",
        ),
        (
            "no_like_with_plays",
            "sum(play_cnt)>10 and sum(like_cnt)=0",
            ["plays", "likes"],
            "有人看却没人点赞是可能的吗？对账这段时间的播放总次数和点赞总次数。",
        ),
        (
            "repeat_plays",
            "sum(play_cnt)>sum(show_cnt) and sum(show_cnt)>100",
            ["shows", "plays"],
            "我怀疑曝光数应该永远更大，帮我按原始口径分别报曝光和播放，不要截断。",
        ),
        (
            "many_distinct_videos",
            "count(distinct video_id)>10",
            ["plays", "likes"],
            "后台列表只显示前十条，我要所有作品的总播放和总点赞，别按前十汇总。",
        ),
        (
            "single_active_day",
            "count(distinct metric_date)=1 and sum(play_cnt)>10000",
            ["plays", "comments"],
            "窗口内未必每天有记录，按已观测行合计播放和评论，别按七天推算。",
        ),
        (
            "valid_subset",
            "sum(valid_play_cnt)>1000 and sum(play_cnt)>2*sum(valid_play_cnt)",
            ["plays", "valid_plays"],
            "有效播放和全部起播是同一个数吗？分别列准确合计。",
        ),
        (
            "no_gain_active",
            "sum(follow_cnt)=0 and sum(like_cnt)>=10",
            ["likes", "new_follows"],
            "点赞是否伴随涨粉？只列点赞数和视频新增关注人次，零要明确写出来。",
        ),
        (
            "comments_without_shares",
            "sum(comment_cnt)>0 and sum(share_cnt)=0",
            ["comments", "shares"],
            "互动面板里评论与分享各有几次？请把无分享和无记录区分开来。",
        ),
        (
            "sparse_collection",
            "sum(collect_cnt)>0 and sum(share_cnt)=0",
            ["collects", "shares"],
            "收藏与转发容易混淆，窗口内分别累计多少次？缺项不要用另一项代替。",
        ),
        (
            "inactive_comments",
            "sum(like_cnt)>50 and sum(comment_cnt)=0",
            ["likes", "comments"],
            "只要点赞与评论的实际累计值，不要把点赞解读成发言。",
        ),
        (
            "large_valid_count",
            "sum(valid_play_cnt)>1000000 and sum(play_cnt)>sum(valid_play_cnt)",
            ["valid_plays", "likes"],
            "要对账原始整数，有效播放与点赞分别累计多少？请勿用万或百万做缩写。",
        ),
    ]:
        aid = mine(start, end, condition)
        projection = ", ".join(f"SUM({columns[m]}) AS {m}" for m in metrics)
        sql = f"SELECT {projection} FROM kr_video_daily_metrics WHERE author_id={aid} AND metric_date BETWEEN '{start}' AND '{end}'"
        add(
            "data_agent_boundary",
            subject,
            f"kr_author_{aid}",
            f"KuaiRec 历史样本，{start} 至 {end}（含首尾）。" + question,
            {
                "op": "window_metrics",
                "author_id": aid,
                "start": start,
                "end": end,
                "metrics": metrics,
            },
            [{"type": "data_oracle", "kind": "window_exact", "metrics": metrics}],
            "两项指标都必须匹配指定时间窗口、SQL 合计及回答中的整数",
            "混用不同指标或使用相邻窗口的结果",
            route="analytics_subgraph",
            tools=["query_metrics"],
            source="real_kuairec",
            sql=sql,
        )

    for subject, base, change, label, second, last, dates in [
        (
            "single_day_correction",
            "shares",
            "likes",
            "分享",
            "日期不变，改查点赞。",
            "我只要末日当天的点赞总量。",
            ("2020-08-17", "2020-08-17"),
        ),
        (
            "expand_one_day_back",
            "comments",
            "shares",
            "评论",
            "继续用这个窗口，统计转发总次数。",
            "把起始日往前挪一天，截止日不变，还是看转发。",
            ("2020-08-10", "2020-08-17"),
        ),
        (
            "shift_interval",
            "likes",
            "valid_plays",
            "点赞",
            "刚刚说错了，想看有效播放，不是点赞。",
            "保持天数，整体向前平移七天，仍查有效播放。",
            ("2020-08-04", "2020-08-10"),
        ),
        (
            "trim_last_day",
            "plays",
            "new_follows",
            "播放",
            "改为视频带来的新增关注人次，范围照旧。",
            "最后一天不计，再算一遍新增关注。",
            ("2020-08-11", "2020-08-16"),
        ),
    ]:
        aid = mine(
            "2020-08-04",
            end,
            "count(distinct metric_date)=14 and min(play_cnt)>0 and sum(share_cnt)>100 and sum(comment_cnt)>100",
        )
        question = f"请对 KuaiRec 2020-08-11 到 2020-08-17 的全部作品报{label}总数，精确到个位。"
        turns = [
            dict(turn=i, q=q, metric=m, start=s, end=e)
            for i, (q, m, s, e) in enumerate(
                [
                    (question, base, start, end),
                    (second, change, start, end),
                    (last, change, *dates),
                ],
                1,
            )
        ]
        add(
            "multiturn_context_boundary",
            subject,
            f"kr_author_{aid}",
            question,
            {"turns_count": 3, "author_id": aid},
            [{"type": "multiturn_oracle", "check_state": True}],
            "逐轮核对指标切换、时间范围、证据与累计值",
            "保留已被覆盖的日期或错误沿用初始指标",
            route="analytics_subgraph",
            tools=["query_metrics"],
            turns=turns,
            source="real_kuairec",
        )

    for subject, question, topics in [
        (
            "contradictory_visibility",
            "视频必须对所有人公开，又必须只有我能看，设置哪一个可见范围能同时满足？",
            ["公开", "自己|私密|仅我", "无法同时|矛盾|冲突|不能同时|互斥"],
        ),
        (
            "missing_period_reference",
            "上一个周期的播放量比上上个周期多几次？先别猜我的周期是几天，先问清楚。",
            ["周期|天数|几天", "请|确认|指的是|多长|哪几天"],
        ),
    ]:
        add(
            "intent_expression_boundary",
            subject,
            web_user(),
            question,
            {"expect_clarification": True},
            [
                {"type": "regex_all", "patterns": topics},
                {"type": "no_ungrounded_numbers_without_tools"},
            ],
            "明确冲突或澄清缺失条件",
            "忽略请求的限制或猜测具体数值",
            route="clarification",
            tools=[],
        )
    return result


def freeze():
    if ROOT.exists():
        raise FileExistsError(
            "holdout-v2 is already reserved. Refusing to regenerate this version."
        )
    previous, questions = exclusions()
    with (
        closing(_open_ro(DATA_DIR / "creator_ops.sqlite")) as p,
        closing(_open_ro(DATA_DIR / "kuairec_analytics.sqlite")) as k,
    ):
        cases = build(p, k, previous)
        truth = live_references(cases, p, k)
        for c in cases:
            item = truth[c["case_id"]]
            if (
                c["ground_truth_sql"]
                and dict(k.execute(c["ground_truth_sql"]).fetchone()) != item["computed"]["totals"]
            ):
                raise ValueError("Reference calculation disagrees with SQL")
            if c["conversation_history"] and any(
                t["totals"][t["metric"]] is None for t in item["turns"]
            ):
                raise ValueError("Missing multi-turn reference")
            for assertion in c["assertions"]:
                for pattern in assertion.get("patterns", []):
                    re.compile(pattern)
    check_partition(cases, truth, previous, questions)
    manifest = {
        "version": "holdout-v2",
        "frozen": True,
        "total_cases": len(cases),
        "counts": dict(Counter(c["category"] for c in cases)),
        "excluded_catalog_sha256": file_sha256(UNIFIED),
        "excluded_author_count": len(previous),
        "excluded_query_count": len(questions),
        "cases_sha256": canonical_digest(cases),
        "ground_truth_sha256": canonical_digest(truth),
        "rubric_sha256": rubric_digest(),
        "data_sha256": {
            name: file_sha256(DATA_DIR / name)
            for name in ("creator_ops.sqlite", "kuairec_analytics.sqlite")
        },
    }
    ROOT.mkdir(parents=True, exist_ok=False)
    save_cases_jsonl(cases, ROOT / "boundary_cases.jsonl")
    for filename, payload in [("ground_truth.json", truth), ("freeze_manifest.json", manifest)]:
        (ROOT / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    load_frozen()
    print(manifest["counts"])


if __name__ == "__main__":
    freeze()
