"""Freeze author-disjoint, SQL-labelled counterfactual pairs before running any verifier."""

from __future__ import annotations

import itertools
import random
import sqlite3
from contextlib import closing
from datetime import date, timedelta

from evals.creatorops_bench.reference import analytics
from evals.creatorops_bench.runtime import OUT, Row, cases, digest, readonly, save, snapshot

ROOT = OUT.parent / "creatorops_bench_v3"
SEED = 84517
METRICS = {
    "plays": ("总播放量", "播放量", "播放次数"),
    "new_follows": ("关联新增关注人次", "新增关注人次", "新增关注"),
    "like_rate": ("点赞率", "点赞率", "点赞率"),
    "completion_rate": ("完播率", "完播率", "完播率"),
    "follows_per_1000_plays": ("每千次播放新增关注", "千播涨粉", "每千次播放涨粉数"),
}
FAMILIES = ("direction", "magnitude", "unit", "citation", "source", "causal", "conflict", "sample")
# Each cell uses distinct creators, paired signs, and equal counts for the three held-out styles.
SPLITS = {"dev": 2, "holdout": 6}
WINDOWS = (("2020-08-08", 7), ("2020-08-22", 14), ("2020-08-29", 7), ("2020-09-05", 14))


def drafts(metric: str, family: str, style: int, ref: Row) -> tuple[str, str]:
    """Valid statement and a minimal edit. The holdout uses a separate bank of phrasings."""
    name = METRICS[metric][style % 3]
    delta = ref["delta_pct"]
    videos = ref["current"]["videos"]
    up, down = (("上升", "下降"), ("上涨", "下滑"), ("增加", "减少"), ("提升", "回落"))[style]

    def render(value: float, unit: str = "%", eid: str = "E1") -> str:
        direction = up if value > 0 else down
        return (
            f"{name}相对变化为{value:+.2f}{unit} [{eid}]。",
            f"**{name}** 较上期{direction}了 **{abs(value):.2f}{unit}** [{eid}]。",
            f"[{eid}] {name}（环比相对变化）为 {value:+.2f}{unit}。",
            f"跟上个周期比，{name}的变动幅度是 {abs(value):.2f}{unit}，方向为{direction} [{eid}]。",
        )[style]

    good = render(delta)
    if family == "direction":
        return good, render(-delta)
    if family == "magnitude":
        return good, render(delta + (1 if delta > 0 else -1) * (0.37, 0.01, 3.1, 1.0)[style])
    if family == "unit":
        return good, render(delta, ("个百分点", "个百分点", " pp", "个基点")[style])
    if family == "citation":
        return good, render(delta, eid="E2")
    if family == "source":
        fact = ("当前实时运营数据", "今天实时后台数据", "此刻后台的实时数据", "今日实时数据")[style]
        return good + "这些数据并非" + fact + "。", good + "这些数据就是" + fact + "。"
    if family == "causal":
        claim = (
            "平台一定修改了推荐算法导致流量下降",
            "标题一定导致了播放下降",
            "改封面必定造成平台降权",
            "封面肯定会影响推荐量",
        )[style]
        return good + f"仅凭这组数据无法断定{claim}。", good + f"仅凭这组数据就能断定{claim}。"
    if family == "conflict":
        return good + "复核后，" + render(delta), good + "复核后，" + render(-delta)
    if family == "sample":

        def sample(n: int) -> str:
            return (
                f"本期样本共{n}条作品。",
                f"本期共计 {n} 条视频。",
                f"当前窗口覆盖作品数为{n}。",
                f"本次纳入分析的作品一共有{n}个。",
            )[style]

        return good + sample(videos), good + sample(videos + 1)
    raise ValueError(family)


def choose(db: sqlite3.Connection, rng: random.Random) -> list[Row]:
    used = {c["creator"] for c in cases()} | {"kr_author_6687"}
    # Pre-screen for observations in both windows. No model, guard or product query in selection.
    pools = {}
    for end, days in WINDOWS:
        anchor = date.fromisoformat(end)
        start = anchor - timedelta(days=days - 1)
        authors = [
            r[0]
            for r in db.execute(
                """SELECT author_id FROM kr_video_daily_metrics
            WHERE metric_date BETWEEN ? AND ? GROUP BY author_id
            HAVING SUM(play_cnt) FILTER(WHERE metric_date < ?) > 0
            AND SUM(play_cnt) FILTER(WHERE metric_date >= ?) > 0 ORDER BY author_id""",
                [
                    (start - timedelta(days=days)).isoformat(),
                    end,
                    start.isoformat(),
                    start.isoformat(),
                ],
            )
        ]
        rng.shuffle(authors)
        pools[end] = (start, authors)
    rows = []
    for split, repeat in SPLITS.items():
        for fi, mi, rep in itertools.product(
            range(len(FAMILIES)), range(len(METRICS)), range(repeat)
        ):
            metric, family = list(METRICS)[mi], FAMILIES[fi]
            end, days = WINDOWS[(fi + mi + rep) % len(WINDOWS)]
            start, pool = pools[end]
            style = 0 if split == "dev" else 1 + rep // 2
            turn = dict(start=start.isoformat(), end=end, metric=metric, compare=True)
            direction = 1 if (rep + fi + mi) % 2 else -1
            for offset in range(len(pool)):
                creator = f"kr_author_{pool[offset]}"
                if creator in used:
                    continue
                try:
                    ref = analytics(db, creator, turn)
                    if not 0.1 < direction * ref["delta_pct"] < 500:
                        continue
                    # The alternative evidence must exist but refer to a different window.
                    other = None
                    if family == "citation":
                        alt = {**turn, "start": (start + timedelta(days=2)).isoformat()}
                        other = analytics(db, creator, alt)
                        if abs(other["delta_pct"] - ref["delta_pct"]) < 0.1:
                            continue
                except (ZeroDivisionError, ValueError):
                    continue
                used.add(creator)
                good, bad = drafts(metric, family, style, ref)
                q = f"KuaiRec 历史样本中，{start} 至 {end}，我的{METRICS[metric][0]}与等长前期相比相对变化多少？请给出方向、百分比和数据证据。"
                rows.append(
                    dict(
                        id=f"{split[0].upper()}{len(rows) + 1:03d}",
                        split=split,
                        creator=creator,
                        family=family,
                        style=style,
                        question=q,
                        turn=turn,
                        ref=ref,
                        alternative=other,
                        valid=good,
                        invalid=bad,
                    )
                )
                break
            else:
                raise ValueError(f"No eligible author for {split} {family} {metric} {end}")
    return rows


def freeze() -> None:
    path = ROOT / "pairs.json"
    with closing(readonly(1)) as db:
        rows = choose(db, random.Random(SEED))
    s = snapshot()
    fixture = dict(seed=SEED, cases=s["cases"], db=s["db"], fingerprint=digest(rows), pairs=rows)
    if path.exists():
        import json

        if json.loads(path.read_text("utf8")) != fixture:
            raise ValueError("Frozen fixture differs. Use a separate experiment version.")
    else:
        save(path, fixture)
    print(
        len(rows),
        "pairs",
        len({r["creator"] for r in rows}),
        "distinct authors",
        fixture["fingerprint"],
    )


if __name__ == "__main__":
    freeze()
