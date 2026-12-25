"""Paired CreatorOps strategy study. Only this eval process varies the model's view."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import threading
import time
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from creator_ops.data_sources import KuaiRecRepository
from creator_ops.graphs import CreatorAssistantService
from creator_ops.nodes.studio_nodes import STUDIO_SYSTEM_PROMPT
from creator_ops.platform import PlatformRepository
from creator_ops.platform_kb import PlatformRAGPipeline
from evals.creatorops_bench.live import FixedPlanService
from evals.creatorops_bench.runtime import cases, digest, load_rows, readonly, save

from . import carbon, judge
from .cohort import COMMON, SUFFIX, cohort, facts
from .live import BASE, MODEL, OUT, REQUESTS, Meter, append, fingerprint, key, request

DEST = OUT.parent / "ablation_v1"
SEED = 759132
AUTO = "run_autonomous_analysis"
SKILLS = {"skill_load", "skill_read_resource"}
FRESH = ("full", "no_skill", "no_auto", "window", "action")
FORKS = ("fixed", "no_retry")
ARMS = (*FRESH, *FORKS)
WINDOW = "对比相邻等长周期时，compare_periods、analyze_contribution 和 run_autonomous_analysis 的 time_range 或 days 只指定后一个周期，工具自动取前一等长周期。不要把两期合并作本期。引用贡献前核对起止日。"
ACTION = "用户问下一步时，把本例发现转为一个可执行的小实验。说明对照怎样选、如何对齐作品发布后的观察时长、用哪个指标和什么判据决定保留或停止，以及样本不足时怎样处理。不要虚构已有结果。"
QUESTIONS = {
    "weekly": [
        "请做周复盘，列两周播放量和每千次播放新增关注，两个指标变动同向吗？解释变化，给一个下周最值得验证的具体做法。",
        "我想看流量和转粉效率是否一起变好。给出两周各自的播放次数、千播新增关注和变化方向，解释下，下周先怎么验证？",
        "要开周会了，帮我报上周、本周的播放次数和千播新增关注，判断两者走势是否一致。为什么？下周优先做哪一个验证？说具体点。",
        "账号这两周的播放和每千播新增关注各多少？是同步变化还是背离，怎么看？给一个下周能动手验证的优先项。",
    ],
    "loss": [
        "我只有时间查一条，哪条视频环比少了最多播放次数？报视频ID、上周和本周播放及减少次数，为什么先查它，下周怎么验证？",
        "这周掉播放了。按少掉的播放绝对次数挑一条最该复盘的作品，给ID、两周各自的播放次数和差额，说明理由，给个下周能验证的建议。",
        "请定位播放下滑最多的一条视频，按减少次数排，不比百分比。写视频ID、两周播放量、少了多少次，解释优先级并给出下周一个验证办法。",
        "掉量复盘先看哪条作品？给我播放减少次数最大的那个视频ID，列上周、本周播放和减少的次数，说明为什么，提个下周可验证的办法。",
    ],
    "exclude": [
        "本周播放量第一的视频ID是多少？拿掉它，千播新增关注从多少变成多少？我能直接照搬它吗？下周怎么验证？",
        "我担心一条爆款带偏了判断。找出这周播放冠军的ID，报本周保留和排除它时每千播新增关注的数值。能照着拍吗？下周给一个验证做法。",
        "这周最有播放量的是哪条，给视频ID。去掉它前后本周每千次播放新增关注分别是多少？能凭这个决定复刻吗，下周具体怎么试？",
        "我在考虑复制本周播放第一的视频。告诉我它的ID，把它剔除前后的本周千播新增关注都算出来，解释是否应该模仿，给一个下周验证建议。",
    ],
}


def eligible(r, task):
    if task == "loss":
        return r["less"] > 0 and r["unique_loss"] and r["loss"]["days"] == 14 and r["lost"] > 0
    if task == "exclude":
        return r["unique_top"] and r["remaining"] >= 1000
    return r["f0"] > 0 and r["f1"] > 0


def study(workers) -> dict[str, Any]:
    old = json.loads((OUT / "manifest.json").read_text("utf8"))
    exclude = {j["creator"] for j in old["jobs"]} | {c["creator"] for c in cases()}
    pool, stats = cohort()
    pool = [r for r in pool if not r["demo"] and f"kr_author_{r['author']}" not in exclude]
    stats["unseen_non_demo"] = len(pool)
    rng = random.Random(SEED)
    jobs, schedule = [], []
    for task in ("loss", "exclude", "weekly"):
        available = [r for r in pool if eligible(r, task)]
        stats[task + "_available"] = len(available)
        selection = rng.sample(available, 24)
        pool = [r for r in pool if r not in selection]
        for i, r in enumerate(selection):
            jobs.append(
                dict(
                    id=f"{task}-{i + 1:02}",
                    task=task,
                    creator=f"kr_author_{r['author']}",
                    question=COMMON + QUESTIONS[task][i % 4] + SUFFIX,
                    truth=facts(r),
                    group=i // 4,
                    repeat=(i % 4 == i // 4 % 4),
                )
            )
    for group in range(6):
        wave = [
            j["id"] + "/" + a
            for j in jobs
            if j["group"] == group
            for a in (*FRESH, "repeat")
            if a != "repeat" or j["repeat"]
        ]
        rng.shuffle(wave)
        schedule.extend(wave)
    return dict(
        jobs=jobs,
        stats=stats,
        seed=SEED,
        schedule=schedule,
        arms=list(ARMS),
        workers=workers,
        model=MODEL,
        temperature=0,
        timeout=210,
        versions=fingerprint(),
        runner=digest(Path(__file__).read_text("utf8")),
        intervention=dict(window=WINDOW, action=ACTION),
        review=dict(
            primary=carbon.MODEL,
            secondary=MODEL,
            axes=list(judge.AXES),
            rubric=judge.RUBRIC,
            metric="Equal mean of 4 axes, all 72 creators including failures; per-task stratified author bootstrap 10000. Treatment minus control, full minus removed, added minus full. Six two-sided paired sign-flip tests, Holm per judge. Secondary task/axis details exploratory.",
            reuse="Identical anonymous material within author shares one rating. Fixed and no_retry share full prefix up to first relevant tool. Repeat measures generation variation.",
        ),
    )


def intervention(req, arm):
    if not req.tools or arm in ("full", "fixed", "repeat", "no_retry"):
        return req
    if arm in ("window", "action"):
        return replace(
            req, system_prompt=req.system_prompt + "\n" + (WINDOW if arm == "window" else ACTION)
        )
    if arm not in ("no_auto", "no_skill") or not req.system_prompt.startswith(STUDIO_SYSTEM_PROMPT):
        raise ValueError("Unrecognized intervention or system prompt")
    remove = SKILLS if arm == "no_skill" else {AUTO}
    tools = tuple(t for t in req.tools if t["function"]["name"] not in remove)
    if len(tools) + len(remove) != len(req.tools):
        raise ValueError("Unexpected tool set")
    if arm == "no_skill":
        prompt = re.sub(r"，按需通过 .+?；支持", "；支持", STUDIO_SYSTEM_PROMPT, count=1)
        if "skill_load" in prompt:
            raise ValueError("Skill instruction changed")
        return replace(req, system_prompt=prompt, tools=tools)
    prompt = re.sub(r"用户要求多步诊断、.+?。先读", "先读", req.system_prompt, count=1)
    messages = tuple(
        replace(m, content="\n".join(line for line in m.content.splitlines() if AUTO not in line))
        if m.tool_name in SKILLS
        else m
        for m in req.messages
    )
    if AUTO in prompt:
        raise ValueError("Autonomous instruction changed")
    return replace(req, system_prompt=prompt, tools=tools, messages=messages)


class TrialMeter(Meter):
    """Replay only successful model outputs before a hidden switch could affect behavior."""

    def __init__(self, arm, remote, credential, prefix=()):
        super().__init__(MODEL, base_url=BASE, api_key=credential, http_client=remote)
        self.arm = arm
        self.prefix = list(prefix)
        self.tape = []

    async def complete(self, request, **kwargs):
        req = intervention(request, self.arm)
        signature = digest([req.system_prompt, req.tools, req.messages[0].content])
        if self.prefix:
            old, entry = self.prefix.pop(0)
            if entry["signature"] != signature:
                raise ValueError("Mismatched replay context")
            REQUESTS.get().append(dict(entry, replay=True))
            return old
        if self.arm == "no_retry":
            raise ValueError("Unexpected request after first rejection")
        result = await super().complete(req, **kwargs)
        entry = REQUESTS.get()[-1]
        entry["signature"] = signature
        if self.arm == "full":
            self.tape.append((result, entry))
        return result


def prefix_for(tape, arm):
    for i, (_, c) in enumerate(tape):
        if (arm == "fixed" and AUTO in c["tools"]) or (
            arm == "no_retry" and c["tools"] == ["submit_assistant_answer"]
        ):
            return tape[: i + 1]
    return []


def checked_rows(out, meta):
    rows = {}
    expected = set(meta["schedule"])
    for bundle in load_rows(out / "bundles.jsonl"):
        label = bundle["label"]
        if label not in expected or label in rows or digest(bundle["records"]) != bundle["hash"]:
            raise ValueError("Unexpected, duplicated or modified bundle")
        arms = ("full", *FORKS) if label.endswith("/full") else (label.split("/")[1],)
        if set(arms) != set(bundle["records"]):
            raise ValueError("Incomplete forks")
        for arm, r in bundle["records"].items():
            if label.split("/")[0] != r["id"]:
                raise ValueError("Incorrect author label")
            rows[r["id"] + "/" + arm] = r
    return rows


async def run(out, workers, plan_only):
    meta = study(workers)
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text("utf8")) != meta:
        raise SystemExit("Manifest changed. Choose a new directory.")
    save(path, meta)
    rows = checked_rows(out, meta)
    todo = [label for label in meta["schedule"] if label not in rows]
    print(meta["stats"], len(todo), "remaining primary dispatches", flush=True)
    if plan_only or not todo:
        return
    credential = key()
    from creator_ops.api.main import create_app

    jobs = {j["id"]: j for j in meta["jobs"]}
    queue = iter(todo)
    stop = asyncio.Event()
    t0 = time.perf_counter()
    started = datetime.now(UTC).isoformat()
    with closing(readonly(0)) as p, closing(readonly(1)) as k:
        lock = threading.RLock()
        async with httpx.AsyncClient(timeout=90) as remote:

            async def worker():
                app = create_app()
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://localhost"
                ) as local:

                    async def trial(j, arm, prefix=()):
                        llm = TrialMeter(arm, remote, credential, prefix)
                        cls = FixedPlanService if arm == "fixed" else CreatorAssistantService
                        app.state.assistant_service = cls(
                            PlatformRepository(p),
                            PlatformRAGPipeline(p, db_lock=lock),
                            model=MODEL,
                            base_url=BASE,
                            llm_client=llm,
                            db_lock=lock,
                            kuairec_repo=KuaiRecRepository(k),
                            max_correction_attempts=1 if arm == "no_retry" else 3,
                        )
                        r = await request(local, j, j["group"], workers, t0)
                        if llm.prefix or (
                            prefix
                            and r.get("error")
                            and not any(c.get("error") for c in r["requests"])
                        ):
                            raise ValueError("Replay failed")
                        if any(c.get("status") in (401, 402, 403) for c in r["requests"]):
                            stop.set()
                        forbidden = (
                            SKILLS if arm == "no_skill" else {AUTO} if arm == "no_auto" else set()
                        )
                        if any(e["tool"] in forbidden for e in r.get("tool_events", [])):
                            raise ValueError("Unexpected excluded tool execution")
                        return r, llm.tape

                    for label in queue:
                        if stop.is_set():
                            return
                        jid, arm = label.split("/")
                        j = jobs[jid]
                        r, tape = await trial(j, arm)
                        records = {arm: r}
                        if arm == "full":
                            for fork in FORKS:
                                prefix = prefix_for(tape, fork)
                                if prefix and (
                                    fork == "fixed"
                                    or any(
                                        e["tool"] == "submit_assistant_answer" and e["is_error"]
                                        for e in r.get("tool_events", [])
                                    )
                                ):
                                    records[fork], _ = await trial(j, fork, prefix)
                                else:
                                    records[fork] = dict(r, shared="full")
                        if stop.is_set():
                            return
                        append(
                            out / "bundles.jsonl",
                            dict(
                                label=label, started=started, hash=digest(records), records=records
                            ),
                        )
                        rows[label] = r
                        print(
                            len(rows),
                            label,
                            r["elapsed_s"],
                            r.get("error", "fallback" if r.get("used_fallback") else "ok"),
                            len(r["requests"]),
                            flush=True,
                        )
                        if len(rows) >= 5 and all(x.get("error") for x in list(rows.values())[-5:]):
                            stop.set()

            await asyncio.gather(*(worker() for _ in range(workers)))
    if stop.is_set() or not set(meta["schedule"]) <= rows.keys():
        raise SystemExit("Interrupted. Inspect recorded requests before resuming.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--workers", type=int, default=14, choices=range(1, 25))
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.out, args.workers, args.plan_only))
