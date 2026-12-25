"""Second anonymous review with the locally authenticated Antigravity CLI in fresh sessions."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from evals.creatorops_bench.runtime import digest, load_rows, save

from .judge import RUBRIC, parse, prepare
from .live import OUT, append
from .sensitivity import decision_card

MODEL = "gemini-4-carbon-medium"
INTRO = "只做文本评审。不要使用工具，不访问任何文件、网络或其他对话。每个编号是互不关联的一道题。独立打绝对分，禁止跨题比较、参照其他题的数据或强行拉开分差。\n"
FORMAT = "\n以上标准对每个编号分别适用。最终只返回一个 JSON 对象，键与材料编号完全一致，值是该编号的六字段评分对象。每个编号都要返回，禁止附加分析、标题、markdown 围栏等。材料如下。\n"


def materials(out):
    m = json.loads((out / "manifest.json").read_text("utf8"))
    docs = prepare(m, load_rows(out / "runs.jsonl"))
    meta = json.loads((out / "judge_manifest.json").read_text("utf8"))
    if meta["rubric"] != RUBRIC or meta["hashes"] != {k: digest(v) for k, v in docs.items()}:
        raise ValueError("First judge material changed")
    fixed = {r["id"]: r["hash"] for r in load_rows(out / "sensitivity.jsonl") if "rating" in r}
    for job in m["jobs"]:
        jid = job["id"]
        obj = {**docs[jid + "/card"], "匿名答复": decision_card(job)}
        data = [obj[k] for k in ("问题", "独立汇总", "逐作明细", "匿名答复")]
        if digest([RUBRIC, *data]) != fixed[jid]:
            raise ValueError("Changed enhanced template")
        docs[jid + "/enhanced"] = obj
    return docs


def batches(labels, size=9):
    # One answer per creator per session. Re-ratings are separate from their originals.
    rng = random.Random(817092)
    groups = defaultdict(list)
    for label in sorted(labels):
        groups[label.split("/")[0]].append(label)
    for group in groups.values():
        rng.shuffle(group)
    result = []
    while any(groups.values()):
        wave = [g.pop() for g in groups.values() if g]
        rng.shuffle(wave)
        result.extend(wave[i : i + size] for i in range(0, len(wave), size))
    rng.shuffle(result)
    return result


def packet(inputs, batch):
    records = {f"R{i}": inputs[label] for i, label in enumerate(batch, start=1)}
    return INTRO + RUBRIC + FORMAT + json.dumps(records, ensure_ascii=False)


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in rating")
    return obj


def unpack(response, batch):
    body = re.sub(r"^\s*\x60{3}(?:json)?|\x60{3}\s*$", "", response.strip())
    obj = json.loads(body, object_pairs_hook=unique)
    ids = {f"R{i}": label for i, label in enumerate(batch, start=1)}
    if not isinstance(obj, dict) or set(obj) != set(ids):
        raise ValueError("Unexpected batch identifiers")
    return {label: parse(json.dumps(obj[k])) for k, label in ids.items()}


def cli_env():
    omit = (
        "TOKEN",
        "API_KEY",
        "SECRET",
        "PASSWORD",
        "PYTHONPATH",
        "OPENAI",
        "DEEPSEEK",
        "CREATOROPS_",
    )
    return {k: v for k, v in os.environ.items() if not any(x in k.upper() for x in omit)}


def review(exe, prompt, batch, *, unpack_response=unpack) -> dict[str, Any]:
    args = [
        exe,
        "--disable-slash-commands",
        "--model",
        MODEL,
        "--print-timeout",
        "420s",
        "--output-format",
        "json",
        "--print",
        prompt,
    ]
    with tempfile.TemporaryDirectory(prefix="creator-judge-") as scratch:
        try:
            result = subprocess.run(
                args,
                input="",
                cwd=scratch,
                env=cli_env(),
                capture_output=True,
                timeout=450,
                encoding="utf8",
                errors="replace",
            )
        except subprocess.TimeoutExpired:
            return {"error": "timeout"}
    try:
        obj = json.loads(result.stdout)
    except ValueError:
        obj = {}
    log = {k: obj[k] for k in ("duration_seconds", "num_turns", "usage") if k in obj}
    if result.returncode or obj.get("status") != "SUCCESS":
        detail = (result.stderr + str(obj.get("error"))).lower()
        kind = next(
            (
                s
                for s in (
                    "quota",
                    "sign in",
                    "unauthenticated",
                    "rate limit",
                    "timeout",
                    "capacity",
                )
                if s in detail
            ),
            "cli_error",
        )
        return dict(log, error=kind, code=result.returncode)
    if obj.get("model", MODEL) != MODEL or obj.get("num_turns") != 1:
        return dict(log, error="unexpected_session")
    try:
        return dict(log, ratings=unpack_response(obj["response"], batch))
    except (ValueError, KeyError, AttributeError, TypeError):
        return dict(log, error="malformed_rating")


def protocol(inputs):
    groups = batches(inputs)
    return dict(
        model=MODEL,
        rubric=RUBRIC,
        intro=INTRO,
        format=FORMAT,
        batches=groups,
        hashes={k: digest(v) for k, v in inputs.items()},
        prompts=[digest(packet(inputs, b)) for b in groups],
    )


def load_checked(out, meta):
    records = load_rows(out / "carbon.jsonl")
    covered = {}
    for row in records:
        i = row["batch"] - 1
        if i < 0 or i >= len(meta["batches"]) or row["hash"] != meta["prompts"][i]:
            raise ValueError("Carbon prompt mismatch")
        if "ratings" not in row:
            continue
        values = row["ratings"]
        if set(values) != set(meta["batches"][i]) or covered.keys() & values.keys():
            raise ValueError("Unexpected or duplicate Carbon reviews")
        covered.update({k: parse(json.dumps(v)) for k, v in values.items()})
    return covered, records


def run(out: Path, workers: int, limit: int | None):
    inputs = materials(out)
    meta = protocol(inputs)
    path = out / "carbon_manifest.json"
    if path.exists() and json.loads(path.read_text("utf8")) != meta:
        raise ValueError("Changed Carbon protocol. Use a fresh output directory.")
    done, _ = load_checked(out, meta)
    if set(done) == set(inputs):
        print("All Carbon ratings already present.")
        return
    exe = shutil.which("agy")
    if not exe:
        raise SystemExit("Antigravity CLI missing")
    with tempfile.TemporaryDirectory(prefix="creator-judge-") as scratch:
        listing = subprocess.run(
            [exe, "models"],
            cwd=scratch,
            env=cli_env(),
            capture_output=True,
            timeout=60,
            encoding="utf8",
        )
        if not any(line.split()[:1] == [MODEL] for line in listing.stdout.splitlines()):
            raise SystemExit("Requested Carbon model unavailable")
    save(path, meta)
    todo = [(i, b) for i, b in enumerate(meta["batches"]) if b[0] not in done][:limit]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(review, exe, packet(inputs, b), b): i for i, b in todo}
        for work in as_completed(pending):
            if work.cancelled():
                continue
            idx = pending[work]
            info = work.result()
            append(out / "carbon.jsonl", dict(batch=idx + 1, hash=meta["prompts"][idx], **info))
            done.update(info.get("ratings", {}))
            print(
                f"batch {idx + 1} {info.get('error', 'ok')} {len(done)}/{len(inputs)} {info.get('duration_seconds', 0):.1f}s",
                flush=True,
            )
            if info.get("error") in ("quota", "sign in", "unauthenticated", "unexpected_session"):
                for task in pending:
                    task.cancel()
    if len(done) != len(inputs) and limit is None:
        raise SystemExit("Incomplete Carbon results. Resume to retry missing batches.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--limit", type=int)
    options = parser.parse_args()
    run(options.out, options.workers, options.limit)
