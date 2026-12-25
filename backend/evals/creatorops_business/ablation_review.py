"""Score complete 12-creator blocks as they arrive, with anonymous per-answer deduplication."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import httpx

from creator_ops.models import ChatMessage, LLMRequest, OpenAICompatibleChatClient
from evals.creatorops_bench.runtime import digest, load_rows, save

from . import carbon, judge
from .ablation import ARMS, DEST, checked_rows
from .live import BASE, MODEL, append, key


def assemble(jobs, rows, by_creator):
    docs, aliases = {}, {}
    for j in jobs:
        seen = {}
        for arm in (*ARMS, "repeat"):
            if arm == "repeat" and not j["repeat"]:
                continue
            label = j["id"] + "/" + arm
            r = rows[label]
            if not r.get("error") and (
                r["creator_id"] != j["creator"] or r["data_source"] != "kuairec_real"
            ):
                raise ValueError("Wrong data scope")
            body = "" if r.get("error") else r.get("answer_markdown", "")
            obj = dict(
                问题=j["question"],
                独立汇总=j["truth"],
                逐作明细=by_creator[j["creator"]],
                匿名答复=re.sub(r"\[E\d+\]", "", body).replace(j["creator"], "本账号"),
            )
            representative = seen.setdefault(digest(obj), label)
            aliases[label] = representative
            docs[representative] = obj
    return docs, aliases


def packets(docs, group):
    """Balance group sizes. Never show different variants of the same question together."""
    rng = random.Random(41162 + group)
    by_creator = {}
    for label in sorted(docs):
        by_creator.setdefault(label.split("/")[0], []).append(label)
    batches = [[] for _ in range(max(map(len, by_creator.values())))]
    for labels in by_creator.values():
        rng.shuffle(labels)
        rng.shuffle(batches)
        batches.sort(key=len)
        for batch, label in zip(batches, labels, strict=False):
            batch.append(label)
    result = []
    for batch in batches:
        rng.shuffle(batch)
        if len(carbon.packet(docs, batch)) > 25000:
            mid = len(batch) // 2
            result.extend([batch[:mid], batch[mid:]])
        else:
            result.append(batch)
    return result


def protocol(docs, aliases, group) -> dict[str, Any]:
    batches = packets(docs, group)
    return dict(
        group=group,
        aliases=aliases,
        hashes={k: digest(v) for k, v in docs.items()},
        rubric_hash=digest(judge.RUBRIC),
        carbon=carbon.MODEL,
        sol=MODEL,
        batches=batches,
        prompts=[digest(carbon.packet(docs, b)) for b in batches],
    )


def validate(meta, reviews, mode):
    accepted = {}
    for row in reviews:
        if row["group"] != meta["group"]:
            continue
        if mode == "carbon":
            i = row["batch"]
            if i < 0 or i >= len(meta["batches"]) or row["hash"] != meta["prompts"][i]:
                raise ValueError("Carbon packet changed")
            expected = set(meta["batches"][i])
        else:
            if row["hash"] != meta["hashes"][row["label"]]:
                raise ValueError("Sol input changed")
            expected = {row["label"]}
        if "ratings" in row:
            if set(row["ratings"]) != expected or expected & accepted.keys():
                raise ValueError("Duplicate or missing rating")
            accepted.update({k: judge.parse(json.dumps(v)) for k, v in row["ratings"].items()})
    return accepted


def groups(out, manifest, rows, refs, mode, *, final=False):
    history = load_rows(out / (mode + ".jsonl"))
    if any(r["group"] not in range(6) for r in history):
        raise ValueError("Wrong review block")
    for g in range(6):
        jobs = [j for j in manifest["jobs"] if j["group"] == g]
        if any(
            k not in rows
            for k in manifest["schedule"]
            if k.split("/")[0] in {j["id"] for j in jobs}
        ):
            if final:
                raise ValueError("Missing dispatch")
            continue
        docs, aliases = assemble(jobs, rows, refs)
        meta = protocol(docs, aliases, g)
        path = out / f"review_{g}.json"
        if path.exists() or final:
            if meta != json.loads(path.read_text("utf8")):
                raise ValueError("Material or scoring protocol changed")
        else:
            save(path, meta)
        ratings = validate(meta, history, mode)
        if final and ratings.keys() != docs.keys():
            raise ValueError(f"Incomplete {mode} reviews for group {g}")
        yield docs, meta, ratings


async def rate_sol(client, doc, label):
    req = LLMRequest(
        model=client.model,
        system_prompt=judge.RUBRIC,
        messages=(ChatMessage("user", json.dumps(doc, ensure_ascii=False)),),
        temperature=0,
        max_output_tokens=640,
    )
    row: dict[str, Any] = dict(label=label, hash=digest(doc))
    try:
        async with asyncio.timeout(100):
            resp = await client.complete(req)
        row["tokens"] = resp.usage.total_tokens
        row["ratings"] = {label: judge.parse(resp.content)}
    except Exception as exc:
        row.update(error=type(exc).__name__, status=getattr(exc, "status_code", None))
    return row


async def serve(out, mode, workers, watch):
    manifest = json.loads((out / "manifest.json").read_text("utf8"))
    if (
        manifest["review"]["primary"],
        manifest["review"]["secondary"],
        manifest["review"]["rubric"],
    ) != (carbon.MODEL, MODEL, judge.RUBRIC):
        raise ValueError("Review protocol changed")
    exe = shutil.which("agy") if mode == "carbon" else None
    if mode == "carbon" and not exe:
        raise SystemExit("Antigravity CLI unavailable")
    credential = key() if mode == "sol" else None
    refs = judge.details()
    dest = out / (mode + ".jsonl")
    deadline = time.monotonic() + 7200
    attempts = {}
    fatal = asyncio.Event()
    async with httpx.AsyncClient(timeout=90) as http:
        client = (
            OpenAICompatibleChatClient(MODEL, base_url=BASE, api_key=credential, http_client=http)
            if credential
            else None
        )

        async def evaluate(item):
            g, idx, docs, meta = item
            attempts[g, idx] = attempts.get((g, idx), 0) + 1
            if exe:
                batch = meta["batches"][idx]
                try:
                    result = await asyncio.to_thread(
                        carbon.review, exe, carbon.packet(docs, batch), batch
                    )
                except OSError as exc:
                    result = dict(error=type(exc).__name__)
                result.update(batch=idx, hash=meta["prompts"][idx])
            else:
                result = await rate_sol(client, docs[idx], idx)
            append(dest, dict(group=g, **result))
            print(
                mode,
                g,
                idx,
                result.get("error", "ok"),
                len(result.get("ratings", {})),
                round(float(result.get("duration_seconds") or 0), 1),
                flush=True,
            )
            if result.get("error") in (
                "quota",
                "sign in",
                "unauthenticated",
                "unexpected_session",
            ) or result.get("status") in (401, 402, 403):
                fatal.set()

        running = {}
        rows, ready = {}, []
        last_size = None
        pending = []
        while True:
            size = tuple(
                p.stat().st_size if p.exists() else 0 for p in (out / "bundles.jsonl", dest)
            )
            if size != last_size and (not pending or last_size is None or size[0] != last_size[0]):
                try:
                    if last_size is None or size[0] != last_size[0]:
                        rows = checked_rows(out, manifest)
                    ready = list(groups(out, manifest, rows, refs, mode))
                except json.JSONDecodeError:
                    await asyncio.sleep(1)
                    continue
                pending = []
                for docs, meta, done in ready:
                    g = meta["group"]
                    if exe:
                        todo = [i for i, b in enumerate(meta["batches"]) if b[0] not in done]
                    else:
                        todo = [k for k in sorted(docs) if k not in done]
                        random.Random(51270 + g).shuffle(todo)
                    # Do not leave active labels queued. A concurrent task may finish
                    # before we drain the queue and cease to be marked as running.
                    pending.extend((g, idx, docs, meta) for idx in todo if (g, idx) not in running)
                pending.sort(key=lambda item: attempts.get(item[:2], 0))
                last_size = size
            while len(running) < workers and pending and not fatal.is_set():
                item = pending.pop(0)
                if item[:2] not in running and attempts.get(item[:2], 0) < 3:
                    running[item[:2]] = asyncio.create_task(evaluate(item))
            if running:
                await asyncio.wait(
                    running.values(), timeout=10, return_when=asyncio.FIRST_COMPLETED
                )
                for k in list(running):
                    if running[k].done():
                        running.pop(k).result()
                continue
            if fatal.is_set():
                raise SystemExit("Review service unavailable. Completed records saved.")
            if len(ready) == 6 or not watch or time.monotonic() > deadline:
                break
            await asyncio.sleep(8)
    list(groups(out, manifest, rows, refs, mode, final=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["carbon", "sol"])
    parser.add_argument("--workers", type=int, choices=range(1, 15), default=4)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    asyncio.run(serve(args.out, args.mode, args.workers, args.watch))
