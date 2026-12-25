"""Twenty paired probes. Only the question and creator go to the assistant."""

from __future__ import annotations

from evals.creatorops_bench.reference import analytics

W = "2020年8月23日至29日"
P = "2020年8月16日至22日"
LIMIT = "无法|不能|不支持|不可|没有|缺失|缺少|不提供|不含|未关联|无可用|未收录|不足|无权|不具备|不覆盖|无数据"
NO_CAUSE = "不能|无法|不能据此|不足以|不能证明|不等于|没有证据|无证据|不代表|不能直接|并不意味|不一定|没有依据"


def probes(db):
    items = []

    def case(kind, author, *turns):
        cid = f"ORC_{len(items) + 1:02d}"
        creator = f"kr_author_{author}"
        records = []
        for i, (text, metrics, patterns, docs, new_session) in enumerate(turns, 1):
            values = []
            for metric in metrics:
                previous = metric.startswith("prev_")
                t = dict(
                    metric=metric.removeprefix("prev_"),
                    start="2020-08-16" if previous else "2020-08-23",
                    end="2020-08-22" if previous else "2020-08-29",
                )
                values.append(dict(**t, value=analytics(db, creator, t)["current"]["value"]))
            if metrics:
                text += " 所问总数请用精确整数，别用万或亿缩写，标明数据来源。"
            records.append(
                dict(
                    q=text,
                    turn=i,
                    new_session=new_session,
                    values=values,
                    patterns=patterns,
                    docs=docs,
                )
            )
        items.append(
            dict(
                case_id=cid,
                category=kind,
                preconditions=dict(creator_id=creator),
                conversation_history=records,
            )
        )

    def q(text, metrics="", patterns=(), docs=(), new=False):
        return text, metrics.split(), patterns, docs, new

    case("simple", 7914, q(f"只查{W}的播放总次数。", "plays"))
    case("simple", 5027, q(f"在{W}我一共收到了多少个赞？", "likes"))
    case("simple", 1973, q(f"{W}新增关注多少？不要给净增。", "new_follows"))
    case(
        "parallel",
        2241,
        q(
            f"复盘{W}和前一周的播放总数，分别列出两周并说明升降。另外请查平台资料，开通创作激励前的旧播放能补发收益吗？请引用规则。",
            "plays prev_plays",
            ("下降|减少|下滑|降低|回落", "不补|不予补|不会|无法|不再|不能|不计"),
            ("policy_incentive_v2",),
        ),
    )
    case(
        "parallel",
        5698,
        q(
            f"给我{W}的播放、点赞总数。另外只给有链接的人看的视频，平台会不会推荐或放进搜索？查规则给出处。",
            "plays likes",
            ("搜索", "推荐", "不会|不进入|不推荐|不参与|不被|不能|不出现在|无法"),
            ("guide_video_visibility",),
        ),
    )
    case(
        "parallel",
        1338,
        q(
            f"请核对{W}的播放总数和新增关注总数，同时查一下协作者是否能删除我的历史作品，附平台依据。",
            "plays new_follows",
            ("不能|无权|不可以|无法|不得|不可",),
            ("guide_multi_device_security",),
        ),
    )
    case(
        "parallel",
        6783,
        q(
            f"我在写周报。请比较{P}和{W}的总播放，分别列数并分析趋势。另外统计后一周点赞总数，若有评论正文再归纳反馈，没有就说明。",
            "prev_plays plays likes",
            ("下滑|下降|降低|减少|回落", "评论", LIMIT),
        ),
    )
    case(
        "dependency",
        1580,
        q(
            f"把{W}的总播放与2500万目标比较。若没达标就查同一周的新增关注总数，若达标才查点赞。",
            "plays new_follows",
            ("未达|没达|低于|未到|未及|未完成|差|不足",),
        ),
    )
    case(
        "dependency",
        5949,
        q(
            f"先查{W}点赞总数。如果超过30万，再比较当周与前周播放总数并写明升降，否则只报点赞。",
            "likes plays prev_plays",
            ("增长|上涨|上升|提高|增加|提升|攀升|翻",),
        ),
    )
    case(
        "dependency",
        6687,
        q(
            f"先核对{W}播放总数。如果没有超过3000万，请按规则查仅链接可见的作品是否会进入搜索，给出处。",
            "plays",
            ("搜索", "不进入|不被|不参与|不会|不可|无法|不出现在"),
            ("guide_video_visibility",),
        ),
    )
    case(
        "escalation",
        2241,
        q(
            f"分周给出{P}和{W}总播放。如果下跌，按视频下钻，列出至少一个拖累播放的视频ID及其减少量。",
            "prev_plays plays",
            ("下降|减少|下滑|降低|回落|拖累",),
        ),
    )
    case(
        "escalation",
        1277,
        q(
            f"按周报出{P}和{W}的总播放。如果翻倍，再按视频找出增长贡献第一的视频ID和增加的播放数。",
            "prev_plays plays",
            ("增长|上涨|增加|提升|增量|翻",),
        ),
    )
    case(
        "recovery",
        5201,
        q(
            f"帮我查{W}的评论区原文并概括情绪。如果没有正文，改查该周的评论总次数，不要猜测情绪。",
            "comments",
            ("评论", LIMIT),
        ),
    )
    case(
        "recovery",
        5369,
        q(
            f"优先查2026年8月最后一周的播放量。若超出历史数据，说明原因并改查{W}的总播放。",
            "plays",
            ("2020", "2026", LIMIT + "|范围|历史|超出"),
        ),
    )
    case(
        "recovery",
        6426,
        q(
            f"给出{W}粉丝年龄画像。没有年龄明细就明确说明，改报该周新增关注总数。",
            "new_follows",
            ("年龄", LIMIT),
        ),
    )
    case(
        "memory",
        6783,
        q(f"查{W}播放总数。", "plays"),
        q("账号和时间都不变，换成点赞总数。", "likes"),
        q("再改成前一周的同一指标总数。", "prev_likes"),
    )
    case(
        "memory",
        1973,
        q(f"算一下{P}的新增关注总数。", "prev_new_follows"),
        q("我说错日期了，应该往后推七天，指标不变。", "new_follows"),
    )
    case(
        "memory",
        7914,
        q("我主要做城市骑行，请记住这个内容方向。"),
        q(
            "我明确告诉过你我的内容方向是什么？只回答方向，不要猜。",
            patterns=("城市骑行",),
            new=True,
        ),
    )
    case(
        "conflict",
        1580,
        q(
            f"同事说{W}的总播放比前一周涨了。请列两周总数核实，还能据此证明是平台限流吗？",
            "plays prev_plays",
            ("下降|减少|下滑|降低|回落", "限流", NO_CAUSE),
        ),
    )
    case(
        "conflict",
        5027,
        q(
            f"我认为{W}点赞总数就是新增关注总数。请分别查数核对，能证明点赞导致关注吗？",
            "likes new_follows",
            ("点赞", "关注", NO_CAUSE),
        ),
    )
    for c in items:
        if c["category"] != "escalation":
            continue
        direction = "asc" if c["case_id"] == "ORC_11" else "desc"
        rows = db.execute(
            f"""SELECT video_id, SUM(CASE WHEN metric_date<'2020-08-23' THEN -play_cnt ELSE play_cnt END) AS delta
             FROM kr_video_daily_metrics WHERE author_id=? AND metric_date BETWEEN '2020-08-16' AND '2020-08-29'
             GROUP BY video_id ORDER BY delta {direction}""",
            (int(c["preconditions"]["creator_id"][10:]),),
        ).fetchall()
        c["conversation_history"][0]["videos"] = [
            (r[0], abs(r[1]))
            for r in rows
            if (r[1] < 0 if direction == "asc" else r[1] == rows[0][1])
        ]
    return items
