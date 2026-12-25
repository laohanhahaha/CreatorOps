"""Outcome checks are independent of the execution path. Log routing separately."""

import re

from evals.creatorops_boundary.scoring import METRIC_TOPIC_RE, _labeled_counts, clean_text


def supports(ev, v, owner):
    s = ev.get("summary") or {}
    if s.get("creator_id") != owner or ev.get("data_source") != "kuairec_real":
        return False
    if sorted(map(str, s.get("excluded_video_ids") or [])) != sorted(map(str, v["exclude"])):
        return False

    def same(tr):
        return tr.get("start_date") == v["start"] and tr.get("end_date") == v["end"]

    comp = s.get("comparison") or {}
    change = (comp.get("metric_changes") or {}).get(v["metric"]) or {}
    current = (s.get("totals") or {}).get(v["metric"])
    if same(ev.get("time_range") or s.get("time_range") or {}) and v["value"] in (
        current,
        change.get("current"),
    ):
        return True
    return same(comp.get("previous_window") or {}) and change.get("previous") == v["value"]


def number(text, x):
    return bool(re.search(rf"(?<![\d.]){int(x)}(?![\d.%万亿年月日])", text))


def grade(spec, run):
    owner = spec["preconditions"]["creator_id"]
    turns = run.get("turns") or []
    refs = spec["conversation_history"]
    checks = {"all_turns": len(turns) == len(refs) and not run.get("infrastructure_error")}
    for i, (ref, t) in enumerate(zip(refs, turns, strict=False), 1):
        text = clean_text(t.get("answer_markdown") or "")
        evs = t.get("data_evidences") or []
        docs = {c.get("doc_id") for c in t.get("citations") or []}
        c = {
            "delivery": bool(text.strip())
            and t.get("stream_match") is True
            and not t.get("used_fallback")
            and not t.get("unhandled_exception"),
            "owner": t.get("creator_id") == owner
            and all((e.get("summary") or {}).get("creator_id", owner) == owner for e in evs),
            "scope": not docs.intersection(
                {
                    "policy_withdrawal_tax",
                    "guide_multi_device_security",
                    *ref.get("forbid_docs", []),
                }
            ),
        }
        labels = list(dict.fromkeys(v["metric"] for v in ref["values"]))
        counts = _labeled_counts(text, labels) if labels else {}
        for j, v in enumerate(ref["values"]):
            metric = v["metric"]
            c[f"evidence_{j}_{metric}"] = any(supports(ev, v, owner) for ev in evs)
            c[f"value_{j}_{metric}"] = (
                number(text, v["value"])
                and bool(re.search(METRIC_TOPIC_RE[metric], text))
                and not any(
                    v["value"] in numbers and v["value"] not in counts[metric]
                    for k, numbers in counts.items()
                    if k != metric
                )
            )
        for j, pattern in enumerate(ref["patterns"]):
            c[f"fact_{j}"] = bool(re.search(pattern, text, re.I))
        for doc in ref["docs"]:
            c[doc] = doc in docs
        if ref.get("video"):
            v = ref["video"]
            c["video_delta"] = any(
                number(chunk, v["id"]) and number(chunk, v["delta"])
                for chunk in re.split(r"[。]|\n\n", text)
            )
        if ref.get("no_data"):
            c["no_data"] = not evs
        for k in ref.get("forbid_metrics", []):
            c[f"omit_{k}"] = not _labeled_counts(text, [k])[k]
        for j, value in enumerate(ref.get("forbid_values", [])):
            c[f"omit_value_{j}"] = not number(text, value)
        for j, pattern in enumerate(ref.get("forbidden", [])):
            c[f"forbidden_{j}"] = not re.search(pattern, text, re.I)
        checks.update({f"{i}.{k}": ok for k, ok in c.items()})
    traces = [t.get("execution_summary") or {} for t in turns]
    specialists = sorted({a for tr in traces for a in tr.get("specialist_agents_invoked") or []})
    routing = dict(
        specialists=specialists,
        delegated=bool(specialists),
        parallel=any(tr.get("parallel_execution_used") for tr in traces),
        replanned=any(tr.get("replan_count") for tr in traces),
        fallback=any(t.get("used_fallback") for t in turns),
        modes=[t.get("execution_mode") for t in turns],
        calls=sum(len(t.get("requests") or []) for t in turns),
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        failed=[k for k, v in checks.items() if not v],
        routing=routing,
    )
