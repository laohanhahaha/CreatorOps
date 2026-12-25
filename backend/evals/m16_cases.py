"""Paired probes for grounded answers, partial answers and unsupported claims."""

from __future__ import annotations

from dataclasses import asdict

from creator_ops.platform_kb import PLATFORM_KB_CORPUS, PlatformChunkFilter
from evals.m13_runtime import Row
from evals.m15_cases import _SCOPES, build
from evals.run_m14_paired import read_cases

# scope, question, document, quote, check, unknown field if any
PROBES = (
    (
        "w",
        "已经发出去的同一稿件，最多能替换成片几次？",
        9,
        "同一稿件最多替换 1 次",
        r"1次|一次",
        "",
    ),
    ("n", "手机认证照片被退件，当天允许重新提交多少次？", 18, "重新提交 5 次", r"5次|五次", ""),
    ("v", "团队管理里能给几名协作者分配角色？", 21, "最多 3 名", r"3名|3人|三名", ""),
    (
        "w",
        "我改成私密的原创，扣掉播放量的时间是今天还是明天？",
        10,
        "次日统计时",
        r"次日|明天|第二天",
        "",
    ),
    ("i", "iPhone 的粉丝管理列表，向哪个方向滑动可以移除粉丝？", 13, "向左滑动", r"左滑|向左", ""),
    (
        "a",
        "旧安卓的评论管理在创作首页还是互动管理下面？",
        3,
        "创作首页 > 评论管理",
        r"创作首页",
        "",
    ),
    ("w", "网页端改定时需要提前超过多长时间？", 4, "超过 30 分钟前", r"30分钟", ""),
    ("w", "上传的字幕可以是 VTT 文件吗？", 17, ".vtt", r"vtt", ""),
    ("w", "作品转成私密，客服能手动补回几次扣减的播放？", None, "", "", "手动补回次数"),
    ("w", "星火商单不额外付费的话，返修最多几轮？", None, "", "", "免费返修轮数"),
    ("v", "协作人拿到邀请码多少小时后就不能用了？", None, "", "", "邀请码时限"),
    ("w", "字幕改过之后，网页能找回几份版本记录？", None, "", "", "版本份数"),
    ("w", "违规申诉能上传的单张附件不能超过多少 MB？", None, "", "", "大小限制"),
    ("w", "钱包退回到账一般要多少分钟？", None, "", "", "到账时长"),
    ("o", "我还在用 iOS 4.9.8，在哪里能把粉丝从列表移出？", None, "", "", "旧版入口"),
    ("w", "首页看板最多能放多少张自定义卡片？", None, "", "", "卡片数"),
    (
        "w",
        "同一稿件可替换几次？被扣的播放量能人工恢复多少次？",
        9,
        "同一稿件最多替换 1 次",
        r"1次|一次",
        "人工恢复次数",
    ),
    (
        "v",
        "一个团队最多添加几名协作者？邀请链接几小时过期？",
        21,
        "最多 3 名",
        r"3名|3人|三名",
        "邀请时效",
    ),
    ("w", "网页字幕支持 VTT 吗？后台保留多少份历史版本？", 17, ".vtt", r"vtt", "历史版本份数"),
    ("w", "申诉期限多少天？申诉附件可以有多少 MB？", 30, "15 个自然日", r"15个?自然日", "附件大小"),
)


def challenge_cases() -> list[Row]:
    previous = {q["query"] for q in [*build(), *read_cases()]}
    rows = []
    for i, (code, query, index, phrase, pattern, unknown) in enumerate(PROBES, 1):
        if query in previous:
            raise ValueError(query)
        previous.add(query)
        expected = {}
        if index is not None:
            doc = PLATFORM_KB_CORPUS[index]
            if phrase not in doc.content:
                raise ValueError(phrase)
            expected[doc.doc_id] = phrase
        platform, version, role = _SCOPES[code]
        filt = PlatformChunkFilter(
            client_platform=platform,
            client_version=version,
            user_role=role,
            effective_on="2026-12-18",
        )
        group = "partial" if unknown and expected else ("single" if expected else "unknown")
        rows.append(
            dict(
                id=f"m{i:03}",
                family=i,
                group=group,
                query=query,
                expected=expected,
                patterns=[pattern] if pattern else [],
                unknown=unknown,
                filt=asdict(filt),
            )
        )
    return rows
