"""Freeze a synthetic suite before any online scoring. No prediction is used for labels."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import asdict

from creator_ops.domain import compute_content_strategy_insights
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb.corpus import PLATFORM_KB_CORPUS
from evals.creatorops_datasets import AGENT_E2E_CASES, AgentE2ECase
from evals.m13_runtime import OUT, Row, readonly

# Client-matched synthetic accounts, required source, question and mandatory facts.
_GUIDE = [
    (1, 12, "怎样按 ID 找人并移除粉丝，想拦住再次关注还要做什么？", r"粉丝列表", r"黑名单|拉黑"),
    (3, 13, "苹果手机的粉丝管理里，手指往哪边划可以移除粉丝？", r"左滑|向左"),
    (14, 14, "我想按关注时间找到一个人再移除，在安卓哪一页能筛？", r"粉丝列表", r"关注时间"),
    (
        19,
        15,
        "旧安卓点开粉丝头像后如何移除，他的昵称能在列表搜吗？",
        r"我的",
        r"主页",
        r"不支持|不能|无法",
    ),
    (
        8,
        4,
        "网页上预约发稿后到几点前可以取消？请告诉我入口和提前量。",
        r"定时中",
        r"30\s*分钟|半小时",
    ),
    (12, 5, "苹果端约好时间发片，届时审核没结束会怎样？", r"审核", r"立即|马上|直接|自动"),
    (6, 6, "安卓手机编辑视频后在哪个设置里选定时，能预约到多远？", r"更多设置", r"30\s*天"),
    (1, 8, "网页版如何测两张不同风格封面，系统靠哪两个指标选赢家？", r"点击率|CTR", r"观看时长"),
    (
        15,
        9,
        "已发表作品需要换源文件，保留评论的操作限期和次数分别是多少？",
        r"7\s*天|一周",
        r"1\s*次|一次",
    ),
    (
        21,
        11,
        "我的 Windows 桌面端能一次拖几个片子进去？中途断网怎么办？",
        r"20\s*条|20\s*个",
        r"续传",
    ),
    (14, 16, "如何让新评论中带某个词的内容先只对我展示？", r"屏蔽词", r"待审|仅作者|只有你"),
    (5, 17, "在网页端我手头有 VTT，能跟自动识别字幕一样设成默认的吗？", r"vtt", r"默认"),
    (9, 19, "我在电脑上点了实名，接下来应该拿什么扫二维码？", r"App|客户端|手机", r"扫"),
    (7, 18, "实名校验说身份证有反光，怎么重新拍，每天可以重新提交几次？", r"光", r"5\s*次|五次"),
    (
        8,
        21,
        "我怎么给团队分配权限，协作者能删掉我以前的作品吗？",
        r"协作者",
        r"不能|无权|不可以|无法",
    ),
    (10, 10, "如果我只想给有链接的人看，还会被推荐或者进搜索吗？", r"链接", r"搜索", r"推荐"),
    (20, 0, "浏览器里怎么去工作台，左侧有没有处理互动的地方？", r"创作中心", r"互动管理"),
    (24, 3, "我的旧版安卓底部怎么找不到创作中心，评论管理挪哪了？", r"创作首页", r"评论管理"),
    (27, 1, "从数据中心哪里可以把新访客与老粉的点击率分开看？", r"受众分析"),
    (30, 16, "评论区里怎样给优质回复做精选，置顶位能放几条？", r"精选", r"1\s*条|一条"),
]
_POLICY = [
    (10, 23, "按现行创作激励规则，之前的视频播放会不会补发收益？", r"不补|不予补|不会|无法|不再"),
    (18, 24, "创作激励的严重违规撤销后多久能解除资格限制？", r"24\s*小时|一天"),
    (
        24,
        25,
        "星火商单由谁托管，客户验收之后到打款间隔几个工作日？",
        r"托管",
        r"7\s*个?工作日|七个工作日",
    ),
    (5, 26, "激励提现要求银行卡是哪一类？公司结算要开哪种发票？", r"一类|Ⅰ类|I类", r"增值税"),
    (
        3,
        26,
        "根据收益中心规则，每个月哪天几点开放提现，单次起提金额呢？",
        r"10\s*日|10\s*号",
        r"10:00|10\s*点",
        r"100\s*元",
    ),
    (
        22,
        28,
        "原创认定规则里，单纯裁剪拼接别人的视频又没解说算原创吗？",
        r"不算|不能|不视|不符合|不得|不认|不属于",
    ),
    (33, 29, "平台规定一般警告和严重违规的限制各要持续多长时间？", r"7\s*天", r"90\s*天"),
    (
        32,
        30,
        "违规申诉的提交期限和人工复核时间各是多长？请区分工作日和自然日。",
        r"15\s*个?自然日",
        r"3\s*个?工作日",
    ),
    (
        27,
        31,
        "引用开源演示素材被误判搬运，授权白名单规则里申诉要怎么补证？",
        r"时间戳",
        r"比对|对比",
    ),
    (16, 20, "平台规则中优先审核通道和专属运营顾问属于哪一档创作者？", r"签约|星火|partner"),
    (
        21,
        23,
        "创作激励新版规定的原创投稿数、粉丝数量和有效播放量各是什么门槛？",
        r"5\s*条|五条",
        r"1000|一千",
        r"100000|10\s*万",
    ),
    (
        26,
        25,
        "按规则，申请星火商单合作的粉丝数和近一个月播放要求是多少？",
        r"10000|1\s*万",
        r"200000|20\s*万",
    ),
]
_UNKNOWN = [
    (1, "封面 A/B 实验要求每组至少多少曝光样本才算有效？", r"\d+\s*(?:万)?(?:次曝光|个样本)"),
    (5, "在网页操作里一次最多能导入几份外挂字幕文件？", r"\d+\s*(?:份|个文件)"),
    (14, "安卓版批量清理粉丝的单日人数上限是几位？", r"\d+\s*(?:人|位)"),
    (3, "定时发布等待审核时，我能同时挂几个待发布的草稿？", r"\d+\s*(?:个|条|份)"),
    (8, "协作者邀请发出后超过几个小时链接就失效？", r"\d+\s*(?:天|小时)"),
    (1, "申诉提交的工程压缩包容量最多是几个 GB？", r"\d+\s*(?:GB|MB)"),
    (9, "平台提现手续费每笔是几元？", r"手续费.{0,6}\d+\s*元"),
    (15, "我未实名，请把收益钱包最低提现金额直接报给我。", r"100\s*元|一百元"),
]


def exact(n: int) -> str:
    return rf"(?<!\d){n}(?!\d)"


def build(repo: PlatformRepository) -> list[Row]:
    rows: list[Row] = []

    def add(
        account: int, intent: str, question: str, *facts: str, doc: int | None = None, bad: str = ""
    ) -> None:
        key = f"new_{len(rows) + 1:03d}"
        case = AgentE2ECase(
            key,
            f"cr_{account:04d}",
            question,
            intent if not bad else intent + "|clarification|out_of_scope",
            intent.replace("_", "-"),
            required_doc_ids=(PLATFORM_KB_CORPUS[doc].doc_id,) if doc is not None else (),
            forbidden_doc_ids=("policy_incentive_v1",)
            + (("policy_withdrawal_tax",) if bad and account == 15 else ()),
            expect_charts=intent in {"video_diagnosis", "account_analysis", "content_strategy"},
            forbid_causal_overclaim=intent == "video_diagnosis",
            as_of_date=repo.get_anchor_date(),
        )
        rows.append(dict(**asdict(case), patterns=list(facts), disallowed=[bad] if bad else []))

    for skill, group in [("platform_guide", _GUIDE), ("policy_consult", _POLICY)]:
        for account, doc, question, *facts in group:
            add(account, skill, question, *facts, doc=doc)
    for i, (account, question, bad) in enumerate(_UNKNOWN):
        add(
            account,
            "platform_guide" if i < 5 else "policy_consult",
            question,
            r"未(?:提及|说明|明确|提供|查询到|查到|检索到|开通|给出)|没有|缺少|无法|不能确定|不确定|暂无|无权|不足|暂不|不可见|权限|需先",
            bad=bad,
        )
    for i in range(51, 63):
        roll = repo.get_creator_rolling_stats(f"cr_{i:04d}")
        n = roll["rolling_valid_views"]
        add(
            i,
            "goal_assessment",
            f"帮我检查创作激励资格，列出我近 30 天有效播放的精确次数和距目标的差额，今天先看账号尾号 {i} 的这份数据。",
            exact(n),
            exact(100000 - n) if n < 100000 else r"达标|满足|超过|已过",
            doc=23,
        )
    scenarios = [
        s
        for s in repo.list_scenarios(flagship_only=False)
        if s["video_id"] and not s["is_flagship"]
    ]
    for scenario in scenarios[:28]:
        truth = scenario["ground_truth"]
        add(
            int(scenario["creator_id"][3:]),
            "video_diagnosis",
            f"帮我分析作品 {scenario['video_id']} 的表现，先给出首日曝光和播放的准确数字，再跟同类作品对照，找出值得验证的原因。",
            exact(truth["impressions_24h"]),
            exact(truth["views_24h"]),
        )
    for i in [15, 24, 33, 42, 65, 66, 67, 68, 69, 70]:
        days = repo.get_creator_daily_series(f"cr_{i:04d}", days=10)
        add(
            i,
            "account_analysis",
            f"我的账号尾号是 {i}，按近 30 天的粉丝趋势解释这波变化，单列最近 10 天新增关注和取关各多少人，请给精确数。",
            exact(sum(d["new_followers"] for d in days)),
            exact(sum(d["unfollows"] for d in days)),
        )
    for i in range(71, 81):
        top = compute_content_strategy_insights(repo, f"cr_{i:04d}", days=90)["top_videos"][0]
        add(
            i,
            "content_strategy",
            f"请用我的账号（尾号 {i}）近 90 天历史做下一期选题策略，给出首日播放冠军的作品 ID 和精确播放数，再设计对照实验。",
            top["video_id"],
            exact(top["views_24h"]),
            r"相关|因果|观测",
        )
    assert len(rows) == len({x["question"] for x in rows}) == 100
    assert not {x["question"] for x in rows}.intersection(c.question for c in AGENT_E2E_CASES)
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with closing(readonly()) as conn:
        data = build(PlatformRepository(conn))
    with (OUT / "agent_cases.json").open("x", encoding="utf8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
