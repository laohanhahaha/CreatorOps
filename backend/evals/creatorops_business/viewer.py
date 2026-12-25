"""Render the local, self-contained decision inspector from verified summary outputs."""

import argparse
import json
from pathlib import Path

from .carbon import load_checked
from .live import OUT


def render(out: Path):
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    docs = [
        json.loads((out / f"{f}.json").read_text(encoding="utf8")) for f in ("summary", "decisions")
    ]
    docs.append(json.loads((out / "sensitivity_summary.json").read_text(encoding="utf8")))
    variants = [
        json.loads(line)
        for line in (out / "sensitivity.jsonl").read_text(encoding="utf8").splitlines()
    ]
    docs.append({r["id"]: r for r in variants if "rating" in r})
    cross = out / "cross_judge.json"
    if cross.exists():
        protocol = json.loads((out / "carbon_manifest.json").read_text("utf8"))
        second, _ = load_checked(out, protocol)
        if set(second) != set(protocol["hashes"]):
            raise ValueError("Missing Carbon ratings")
        docs.extend([json.loads(cross.read_text("utf8")), second])
    data = json.dumps(docs, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    (out / "index.html").write_text(template.replace("/*RESULTS*/null", data), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    render(parser.parse_args().out)
