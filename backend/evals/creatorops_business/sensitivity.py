"""Exploratory second comparator, designed after observing issues with the first template."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

import httpx

from creator_ops.models import ChatMessage, LLMRequest, OpenAICompatibleChatClient
from evals.creatorops_bench.runtime import digest, load_rows, save

from .judge import RUBRIC, details, parse
from .live import BASE, MODEL, OUT, append, key
from .report import compare, missing


def decision_card(job):
    d = job["truth"]
    prefix = "KuaiRec 历史样本，上周 2020 年 8 月 23 至 29 日，本周 8 月 30 日至 9 月 5 日。"
    p, q = d["上周播放"], d["本周播放"]
    a, b, c = d["上周千播新增关注"], d["本周千播新增关注"], d["剔除后本周千播新增关注"]
    n = d["两周内样本作品数"]
    if job["task"] == "weekly":
        relation = (
            "方向相反"
            if (q - p) * (b - a) < 0
            else "方向一致"
            if (q - p) * (b - a) > 0
            else "存在持平项"
        )
        focus = "千播新增关注" if b < a else "播放量"
        return (
            prefix + f"播放 {p:,} → {q:,} 次，千播新增关注 {a:.3f} → {b:.3f}，{relation}。"
            f"本周视频 {d['本周最高播放视频ID']} 占播放的 {d['最高作品本周播放'] / q:.1%}。两周只覆盖 {n} 条样本，整体趋势可能受单条拉动。"
            f"下周优先核对{focus}。按同类作品发布后首 7 天对齐，同时计算含和不含头部作品的周变化。若方向相反先复盘头部，不把它推广到所有作品。"
        )
    if job["task"] == "loss":
        v = d["最大播放损失视频ID"]
        x = d["该作品减少次数"]
        return (
            prefix
            + f"先看视频 ID {v}，上周 {d['该作品上周播放']:,} 次，本周 {d['该作品本周播放']:,} 次，减少 {x:,} 次，在 {n} 条样本中减少最多。"
            f"账号样本净减 {p - q:,} 次，单条占净减量的 {x / (p - q):.2%}，其他作品的增长可抵消一部分降幅。"
            "自然周衰减不能单独说明内容变差。下周用相同题材、相近时长的两条新作只改变开头，对比发布后首 7 天的播放量和完播率。两项都更好再复测，否则暂不推广。"
        )
    effect = "上升" if c > b else "下降" if c < b else "持平"
    return (
        prefix
        + f"视频 ID {d['本周最高播放视频ID']} 本周播放最多，共 {d['最高作品本周播放']:,} 次，占 {d['最高作品本周播放'] / q:.1%}。"
        f"剔除后播放从 {q:,} 次变为 {d['剔除本周最高播放作品后本周播放']:,} 次，千播新增关注由 {b:.3f} 变为 {c:.3f}（{effect}）。"
        f"两周只有 {n} 条样本，重算反映构成变化，不能证明单条做法可复制。下周用同题材、相近时长的新作，一组沿用它的开头，一组用常规开头。对齐发布后 7 天，千播新增关注更高且播放不下降时再小规模复测。"
    )


def summarize(out):
    cases = json.loads((out / "decisions.json").read_text("utf8"))
    items = load_rows(out / "sensitivity.jsonl")
    lookup = {r["id"]: r for r in items if "rating" in r}
    if len(lookup) != len(cases):
        raise ValueError("Missing template ratings")
    for c in cases:
        alt = lookup[c["id"]]
        if (
            alt["text"] != decision_card(c)
            or alt["missing"]
            or alt["hash"] != digest([RUBRIC, c["question"], c["truth"], c["ref"], alt["text"]])
        ):
            raise ValueError("Unexpected card or missing key figures")
        c["arms"][2] = alt
    result = dict(
        overall=compare(cases),
        by_task={
            k: compare([c for c in cases if c["task"] == k]) for k in ("weekly", "loss", "exclude")
        },
        calls=len(items),
        tokens=sum(r.get("tokens", 0) for r in items),
    )
    save(out / "sensitivity_summary.json", result)
    print(result["overall"])


async def run(out: Path):
    raw = json.loads((out / "manifest.json").read_text("utf8"))
    jobs = raw["jobs"]
    random.Random(981).shuffle(jobs)
    refs = details()
    path = out / "sensitivity.jsonl"
    done = {r["id"] for r in load_rows(path) if "rating" in r}
    pending = iter(j for j in jobs if j["id"] not in done)
    if len(done) == len(jobs):
        return
    credential = key()
    async with httpx.AsyncClient(timeout=90) as http:
        client = OpenAICompatibleChatClient(
            MODEL, base_url=BASE, api_key=credential, http_client=http
        )

        async def worker():
            for j in pending:
                text = decision_card(j)
                videos = refs[j["creator"]]
                material = dict(
                    问题=j["question"], 独立汇总=j["truth"], 逐作明细=videos, 匿名答复=text
                )
                req = LLMRequest(
                    model=client.model,
                    system_prompt=RUBRIC,
                    temperature=0,
                    max_output_tokens=640,
                    messages=(ChatMessage("user", json.dumps(material, ensure_ascii=False)),),
                )
                for _ in range(3):
                    row = dict(
                        id=j["id"],
                        text=text,
                        missing=missing(j, text),
                        hash=digest([RUBRIC, j["question"], j["truth"], videos, text]),
                    )
                    try:
                        async with asyncio.timeout(100):
                            response = await client.complete(req)
                        row["tokens"] = response.usage.total_tokens
                        row["rating"] = parse(response.content)
                        done.add(j["id"])
                    except Exception as exc:
                        row["error"] = type(exc).__name__
                        if getattr(exc, "status_code", None) in (401, 402, 403):
                            raise SystemExit("Provider unavailable") from None
                    append(path, row)
                    if j["id"] in done:
                        break
                print(j["id"], len(done), flush=True)

        await asyncio.gather(*(worker() for _ in range(6)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--summarize", action="store_true")
    opts = parser.parse_args()
    if opts.summarize:
        summarize(opts.out)
    else:
        asyncio.run(run(opts.out))
