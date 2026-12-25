"""Build an author cohort from history without reading any previous prompts or scores."""

from __future__ import annotations

import random
from collections import defaultdict
from contextlib import closing
from typing import Any

from evals.creatorops_bench.runtime import readonly

SEED = 20261220
COMMON = "请用我的 KuaiRec 历史样本。上周指 2020-08-23 至 08-29，本周指 2020-08-30 至 09-05。"
QUESTIONS = {
    "weekly": "我准备做周复盘。两周各有多少播放、每千次播放带来多少新增关注？这两项变化方向一致吗？下周优先验证什么？请给一个具体做法。",
    "loss": "播放在掉，我只来得及复盘一条视频。哪条作品比上周少掉的播放次数最多？给视频 ID、该作品上周和本周的播放次数、减少的次数，说明为什么先看它，给一个下周能验证的建议。",
    "exclude": "本周播放最多的是哪个视频 ID？如果本周不算它，每千次播放带来的新增关注会怎么变？给出剔除前后的值，说明能不能据此决定照搬它的做法，给一个下周能验证的建议。",
}
SUFFIX = "播放次数请给完整整数，涉及千播新增关注时保留三位小数，回答尽量简短。"
SQL = """
SELECT author_id, video_id,
 sum(case when metric_date < '2020-08-30' then play_cnt else 0 end) p0,
 sum(case when metric_date >= '2020-08-30' then play_cnt else 0 end) p1,
 sum(case when metric_date < '2020-08-30' then follow_cnt else 0 end) f0,
 sum(case when metric_date >= '2020-08-30' then follow_cnt else 0 end) f1,
 count(distinct metric_date) days
FROM kr_video_daily_metrics WHERE metric_date between '2020-08-23' and '2020-09-05'
GROUP BY author_id, video_id ORDER BY author_id, video_id
"""


def cohort() -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows = defaultdict(list)
    with closing(readonly(1)) as db:
        for rec in db.execute(SQL):
            rows[rec["author_id"]].append(dict(rec))
        complete = {
            r[0]
            for r in db.execute("""
            SELECT author_id FROM kr_video_daily_metrics WHERE metric_date between '2020-08-23' and '2020-09-05'
            GROUP BY author_id HAVING count(distinct metric_date)=14""")
        }
        demo = {
            r[0] for r in db.execute("select author_id from kr_authors where is_demo_creator=1")
        }
    eligible = []
    for author, vids in rows.items():
        p0, p1, f0, f1 = (sum(v[k] for v in vids) for k in ("p0", "p1", "f0", "f1"))
        if author not in complete or len(vids) < 2 or min(p0, p1) < 1000:
            continue
        top, second = sorted(vids, key=lambda v: -v["p1"])[:2]
        loss, runner_up = sorted(vids, key=lambda v: v["p1"] - v["p0"])[:2]
        remaining = p1 - top["p1"]
        eligible.append(
            dict(
                author=author,
                demo=author in demo,
                videos=len(vids),
                p0=p0,
                p1=p1,
                f0=f0,
                f1=f1,
                rate0=1000 * f0 / p0,
                rate1=1000 * f1 / p1,
                top=top,
                loss=loss,
                less=p0 - p1,
                lost=loss["p0"] - loss["p1"],
                remaining=remaining,
                after=1000 * (f1 - top["f1"]) / remaining if remaining else None,
                unique_loss=loss["p0"] - loss["p1"] > runner_up["p0"] - runner_up["p1"],
                unique_top=top["p1"] > second["p1"],
            )
        )
    return eligible, dict(observed=len(rows), full_14d=len(complete), eligible=len(eligible))


def facts(r):
    return dict(
        上周播放=r["p0"],
        本周播放=r["p1"],
        上周新增关注=r["f0"],
        本周新增关注=r["f1"],
        上周千播新增关注=round(r["rate0"], 6),
        本周千播新增关注=round(r["rate1"], 6),
        本周最高播放视频ID=r["top"]["video_id"],
        最高作品本周播放=r["top"]["p1"],
        最高作品本周新增关注=r["top"]["f1"],
        剔除本周最高播放作品后本周播放=r["remaining"],
        剔除后本周千播新增关注=round(r["after"], 6) if r["remaining"] else None,
        两周内样本作品数=r["videos"],
        最大播放损失视频ID=r["loss"]["video_id"],
        该作品上周播放=r["loss"]["p0"],
        该作品本周播放=r["loss"]["p1"],
        该作品减少次数=r["lost"],
    )


def plan():
    rows, stats = cohort()
    rng = random.Random(SEED)
    # Disjoint authors. The delivery sample requires usable data for the relevant decision.
    pool = [r for r in rows if not r["demo"]]
    picked = {}
    for task in ("loss", "exclude", "weekly"):
        candidates = [
            r
            for r in pool
            if (
                (
                    task == "loss"
                    and r["less"] > 0
                    and r["unique_loss"]
                    and r["loss"]["days"] == 14
                    and r["lost"] > 0
                )
                or (task == "exclude" and r["unique_top"] and r["remaining"] >= 1000)
                or (task == "weekly" and r["f0"] > 0 and r["f1"] > 0)
            )
        ]
        stats[task + "_available"] = len(candidates)
        picked[task] = rng.sample(candidates, 12)
        pool = [r for r in pool if r not in picked[task]]
    jobs = []
    for i in range(12):
        group = []
        for task in QUESTIONS:
            r = picked[task][i]
            group.append(
                dict(
                    id=f"{task}-{i + 1:02}",
                    task=task,
                    creator=f"kr_author_{r['author']}",
                    question=COMMON + QUESTIONS[task] + SUFFIX,
                    truth=facts(r),
                )
            )
        rng.shuffle(group)
        jobs.extend(group)
    # Paired crossover: each arm includes all 36 requests, balanced by first exposure.
    blocks = [
        dict(workers=w, ids=[j["id"] for j in jobs[start : start + 18]])
        for start, w in [(0, 3), (0, 6), (18, 6), (18, 3)]
    ]
    return dict(seed=SEED, stats=stats, jobs=jobs, blocks=blocks)
