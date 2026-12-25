"""Deterministic generator for the simulated CreatorOps video platform dataset (M7)."""

from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Any

from creator_ops.config import get_settings
from creator_ops.db.platform_schema import PLATFORM_TABLES, ensure_platform_schema
from creator_ops.db.schema import open_db

from .models import (
    ALL_CATEGORIES,
    ALL_CHANNELS,
    ALL_CLIENT_PLATFORMS,
    CLIENT_VERSIONS,
    DEFAULT_ANCHOR_DATE,
    DEFAULT_CREATOR_COUNT,
    DEFAULT_RANDOM_SEED,
    DEFAULT_VIDEO_COUNT,
    DEFAULT_WINDOW_DAYS,
    SEED_VERSION,
    ClientPlatform,
    CoverStyle,
    CreatorCategory,
    CreatorTier,
    ReconciliationReport,
    ScenarioType,
    SeedResult,
)
from .scenarios import (
    CATEGORY_TOPICS,
    COVER_STYLES_HEALTHY,
    ELIGIBILITY_RULES,
    FLAGSHIP_CREATORS,
    TOPIC_LABELS,
    FlagshipCreatorSpec,
    scenario_dict,
)

_TIER_PROFILES: dict[CreatorTier, dict[str, Any]] = {
    "emerging": {
        "followers": (320, 1600),
        "impressions": (12000, 38000),
        "ctr": (0.048, 0.068),
        "completion": (0.36, 0.48),
    },
    "growing": {
        "followers": (1800, 11500),
        "impressions": (35000, 78000),
        "ctr": (0.052, 0.072),
        "completion": (0.40, 0.51),
    },
    "established": {
        "followers": (12000, 48000),
        "impressions": (70000, 140000),
        "ctr": (0.050, 0.070),
        "completion": (0.42, 0.53),
    },
    "partner": {
        "followers": (52000, 180000),
        "impressions": (125000, 260000),
        "ctr": (0.054, 0.074),
        "completion": (0.45, 0.57),
    },
}

_SURNAMES = ("林", "周", "陈", "苏", "唐", "许", "陆", "江", "沈", "顾", "方", "梁", "宋", "韩", "吴", "郑", "程", "谢", "徐", "叶")
_NAME_SUFFIXES = (
    "讲堂",
    "实验室",
    "笔记",
    "拆解",
    "观察",
    "工坊",
    "频道",
    "速递",
    "日记",
    "指南",
    "评测",
    "复盘",
)

_TITLE_TEMPLATES_SCENARIO = (
    "{topic}实战：3步解决{pain}",
    "从零搭一套{topic}流程，新手也能直接跑通",
    "实测{topic}：效率提升2倍的关键配置",
    "{topic}避坑清单：这5个参数别再配错了",
    "我用{topic}做了个自动化项目，效果直接看",
)
_TITLE_TEMPLATES_ABSTRACT = (
    "深度拆解 {topic} 架构设计",
    "聊聊 {topic} 的底层逻辑与思考",
    "{topic} 核心机制与演进方向",
    "关于 {topic} 的一些方法论总结",
)
_PAIN_POINTS = ("卡顿慢", "效果不稳定", "上手成本高", "部署报错", "数据流失")

_RETENTION_SEC_POINTS: tuple[int, ...] = (0, 3, 5, 10, 15, 30, 60)
_RETENTION_PCT_POINTS: tuple[int, ...] = (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _allocate_by_weights(total: int, weights: list[float]) -> list[int]:
    """Largest-remainder integer allocation guaranteeing exact sum == total."""
    if total <= 0 or not weights:
        return [0] * len(weights)
    w_sum = sum(max(0.0, w) for w in weights)
    if w_sum <= 0.0:
        norm = [1.0 / len(weights)] * len(weights)
    else:
        norm = [max(0.0, w) / w_sum for w in weights]
    raw = [total * p for p in norm]
    floored = [math.floor(x) for x in raw]
    remainder = total - sum(floored)
    if remainder > 0:
        order = sorted(range(len(raw)), key=lambda i: (raw[i] - floored[i]), reverse=True)
        for idx in order[:remainder]:
            floored[idx] += 1
    return floored


def _allocate_bounded(total: int, weights: list[float], caps: list[int]) -> list[int]:
    """Allocate `total` across buckets with `0 <= result[i] <= caps[i]` and exact sum."""
    n = len(caps)
    if total <= 0 or n == 0:
        return [0] * n
    max_cap = sum(caps)
    if total >= max_cap:
        return list(caps)

    w_sum = sum(max(0.0, w) for w in weights)
    norm = [1.0 / n] * n if w_sum <= 0 else [max(0.0, w) / w_sum for w in weights]
    raw = [total * p for p in norm]
    vals = [min(caps[i], math.floor(raw[i])) for i in range(n)]
    rem = total - sum(vals)

    if rem > 0:
        # Fill remaining capacity sorted by largest fractional shortfall
        order = sorted(
            range(n),
            key=lambda i: (caps[i] - vals[i] > 0, raw[i] - vals[i], caps[i] - vals[i]),
            reverse=True,
        )
        while rem > 0:
            progressed = False
            for i in order:
                if vals[i] < caps[i]:
                    vals[i] += 1
                    rem -= 1
                    progressed = True
                    if rem == 0:
                        break
            if not progressed:
                break
    return vals


def _build_retention_curve(
    *,
    duration_sec: int,
    completion_rate: float,
    hook_5s_target: float | None = None,
    mid_drop_cliff: bool = False,
    rng: random.Random,
) -> tuple[list[tuple[str, int, str, float]], float, float, float]:
    """Generate a strictly non-increasing retention curve with sec + pct checkpoints."""
    end_rate = _clamp(completion_rate, 0.08, 0.85)
    hook_5s = (
        _clamp(hook_5s_target, max(end_rate + 0.05, 0.18), 0.94)
        if hook_5s_target is not None
        else _clamp(end_rate + 0.24 + rng.uniform(-0.04, 0.05), 0.55, 0.91)
    )
    hook_3s = _clamp(hook_5s + rng.uniform(0.04, 0.10), hook_5s, 0.97)
    r10 = _clamp(hook_5s - rng.uniform(0.03, 0.07), end_rate, hook_5s)
    r15 = _clamp(r10 - rng.uniform(0.02, 0.05), end_rate, r10)
    r30 = _clamp(r15 - rng.uniform(0.03, 0.06), end_rate, r15)
    r60 = _clamp(r30 - rng.uniform(0.03, 0.07), end_rate, r30)

    def _interp_pct(pct: int) -> float:
        if pct == 0:
            return 1.0
        if pct == 100:
            return end_rate
        t = pct / 100.0
        sec_at_pct = t * duration_sec
        if sec_at_pct <= 5.0:
            return 1.0 - (1.0 - hook_5s) * (sec_at_pct / 5.0)
        if mid_drop_cliff:
            if pct <= 30:
                # Strong opening held up until 30%
                progress = (pct - 5) / 25.0
                return _clamp(hook_5s - 0.14 * max(0.0, progress), end_rate + 0.20, hook_5s)
            if pct <= 50:
                # Sharp cliff between 30% and 50%
                c30 = max(end_rate + 0.22, hook_5s - 0.14)
                c50 = max(end_rate + 0.05, c30 - 0.30)
                frac = (pct - 30) / 20.0
                return c30 - (c30 - c50) * frac
            c50 = max(end_rate + 0.05, max(end_rate + 0.22, hook_5s - 0.14) - 0.30)
            frac = (pct - 50) / 50.0
            return c50 - (c50 - end_rate) * (frac**0.9)
        # Smooth concave decay from hook_5s toward completion_rate
        return hook_5s - (hook_5s - end_rate) * (t**0.72)

    points: list[tuple[str, int, str, float]] = []
    # Second checkpoints
    sec_vals: dict[int, float] = {
        0: 1.0,
        3: hook_3s,
        5: hook_5s,
        10: r10,
        15: r15,
        30: r30,
        60: r60,
    }
    prev = 1.0
    for sec in _RETENTION_SEC_POINTS:
        if sec > 0 and sec >= duration_sec:
            continue
        val = prev if sec == 0 else min(prev, max(end_rate, sec_vals[sec]))
        val = round(_clamp(val, 0.0, 1.0), 4)
        points.append(("sec", sec, f"{sec}s", val))
        prev = val

    # Percentage checkpoints
    prev_pct = 1.0
    for pct in _RETENTION_PCT_POINTS:
        raw = 1.0 if pct == 0 else (end_rate if pct == 100 else _interp_pct(pct))
        val = min(prev_pct, max(end_rate, raw))
        val = round(_clamp(val, 0.0, 1.0), 4)
        points.append(("pct", pct, f"{pct}%", val))
        prev_pct = val

    actual_3s = next((v for t, k, _, v in points if t == "sec" and k == 3), hook_3s)
    actual_5s = next((v for t, k, _, v in points if t == "sec" and k == 5), hook_5s)
    actual_30s = next((v for t, k, _, v in points if t == "sec" and k == 30), end_rate)
    return points, round(actual_3s, 4), round(actual_5s, 4), round(actual_30s, 4)


def _channel_weights_for_scenario(
    scenario: ScenarioType | None,
    rng: random.Random,
) -> tuple[list[float], list[float]]:
    """Return (impression_weights, ctr_multipliers) over ALL_CHANNELS."""
    if scenario == "search_evergreen":
        return (
            [0.24, 0.56, 0.10, 0.06, 0.04],
            [0.92, 1.28, 1.20, 1.00, 0.85],
        )
    if scenario == "traffic_collapse":
        # Recommend channel share shrinks sharply
        return (
            [0.28, 0.24, 0.31, 0.10, 0.07],
            [0.96, 1.04, 1.08, 0.95, 0.85],
        )
    if scenario == "ctr_drop":
        # Recommend gets heavy impressions, but CTR drops much more there than in following
        return (
            [0.68, 0.11, 0.12, 0.05, 0.04],
            [0.86, 1.15, 1.65, 1.10, 0.90],
        )
    if scenario == "viral_outlier":
        return (
            [0.74, 0.07, 0.08, 0.08, 0.03],
            [1.06, 1.00, 1.12, 1.08, 0.88],
        )
    rec = rng.uniform(0.56, 0.68)
    srch = rng.uniform(0.09, 0.16)
    fol = rng.uniform(0.11, 0.18)
    ext = rng.uniform(0.04, 0.08)
    oth = max(0.02, 1.0 - rec - srch - fol - ext)
    return (
        [rec, srch, fol, ext, oth],
        [0.95, 1.08, 1.28, 1.02, 0.85],
    )


def _decay_curve(days_since_publish: int, *, evergreen: bool, viral: bool) -> float:
    """Relative daily view multiplier for day d >= 0 after publish."""
    if evergreen:
        # Search-driven videos sustain flat long-tail traffic for months
        return 0.55 if days_since_publish == 0 else max(0.24, 0.44 * math.exp(-0.008 * days_since_publish))
    if viral:
        if days_since_publish == 0:
            return 1.0
        if days_since_publish <= 3:
            return 0.82 - 0.10 * days_since_publish
        return max(0.018, 0.50 * math.exp(-0.14 * (days_since_publish - 3)))
    if days_since_publish == 0:
        return 1.0
    if days_since_publish == 1:
        return 0.46
    if days_since_publish == 2:
        return 0.25
    if days_since_publish <= 6:
        return 0.16 * math.exp(-0.28 * (days_since_publish - 3))
    return max(0.008, 0.06 * math.exp(-0.065 * (days_since_publish - 6)))


def _make_title(topic: str, *, abstract: bool, rng: random.Random) -> tuple[str, int, int, int]:
    label = TOPIC_LABELS.get(topic, topic)
    tpl = rng.choice(_TITLE_TEMPLATES_ABSTRACT if abstract else _TITLE_TEMPLATES_SCENARIO)
    title = tpl.format(topic=label, pain=rng.choice(_PAIN_POINTS))
    has_scenario = 0 if abstract else 1
    has_number = 1 if any(ch.isdigit() for ch in title) else 0
    return title, len(title), has_scenario, has_number


def _build_creator_roster(
    creator_count: int,
    rng: random.Random,
    anchor_date: date,
) -> list[dict[str, Any]]:
    creators: list[dict[str, Any]] = []
    # First 10 are deterministic flagship creators
    for spec in FLAGSHIP_CREATORS[:creator_count]:
        joined = anchor_date - timedelta(days=rng.randint(240, 760))
        creators.append(
            {
                "creator_id": spec.creator_id,
                "handle": spec.handle,
                "display_name": spec.display_name,
                "primary_category": spec.primary_category,
                "tier": spec.tier,
                "client_platform": spec.client_platform,
                "client_version": spec.client_version,
                "is_real_name_verified": 1 if spec.is_real_name_verified else 0,
                "real_name_verified_at": (joined + timedelta(days=12)).isoformat()
                if spec.is_real_name_verified
                else None,
                "is_incentive_enabled": 1 if spec.is_incentive_enabled else 0,
                "incentive_enabled_at": (joined + timedelta(days=95)).isoformat()
                if spec.is_incentive_enabled
                else None,
                "account_status": spec.account_status,
                "joined_at": joined.isoformat(),
                "avg_upload_interval_days": 4.0 if spec.creator_id == "cr_0001" else round(rng.uniform(3.5, 6.5), 1),
                "baseline_ctr": spec.baseline_ctr,
                "baseline_completion_rate": spec.baseline_completion_rate,
                "baseline_impressions_24h": spec.baseline_impressions_24h,
                "bio": spec.bio,
                "target_follower_count": spec.target_follower_count,
                "video_count": spec.video_count,
                "flagship": spec,
            }
        )

    tier_weights: tuple[tuple[CreatorTier, int], ...] = (
        ("emerging", 30),
        ("growing", 36),
        ("established", 24),
        ("partner", 10),
    )
    tier_pool: list[CreatorTier] = [tier for tier, count in tier_weights for _ in range(count)]
    for idx in range(len(creators) + 1, creator_count + 1):
        cid = f"cr_{idx:04d}"
        cat: CreatorCategory = ALL_CATEGORIES[(idx - 1) % len(ALL_CATEGORIES)]
        tier: CreatorTier = tier_pool[(idx - 1) % len(tier_pool)]
        prof = _TIER_PROFILES[tier]
        plat: ClientPlatform = ALL_CLIENT_PLATFORMS[(idx * 3) % len(ALL_CLIENT_PLATFORMS)]
        ver = rng.choice(CLIENT_VERSIONS[plat])
        joined = anchor_date - timedelta(days=rng.randint(190, 900))
        verified = 0 if (tier == "emerging" and idx % 5 == 0) else 1
        incentive = 1 if (verified and tier in ("established", "partner")) else (
            1 if (verified and tier == "growing" and rng.random() < 0.55) else 0
        )
        surname = _SURNAMES[idx % len(_SURNAMES)]
        suffix = _NAME_SUFFIXES[(idx * 5) % len(_NAME_SUFFIXES)]
        cat_zh = {
            "ai_tech": "AI",
            "coding": "代码",
            "gaming": "游戏",
            "lifestyle": "效率",
            "knowledge": "科普",
            "design": "设计",
            "finance": "财经",
        }[cat]
        creators.append(
            {
                "creator_id": cid,
                "handle": f"creator_{idx:04d}_{cat}",
                "display_name": f"{surname}{cat_zh}{suffix}",
                "primary_category": cat,
                "tier": tier,
                "client_platform": plat,
                "client_version": ver,
                "is_real_name_verified": verified,
                "real_name_verified_at": (joined + timedelta(days=rng.randint(3, 45))).isoformat()
                if verified
                else None,
                "is_incentive_enabled": incentive,
                "incentive_enabled_at": (joined + timedelta(days=rng.randint(70, 160))).isoformat()
                if incentive
                else None,
                "account_status": "active",
                "joined_at": joined.isoformat(),
                "avg_upload_interval_days": round(rng.uniform(4.0, 7.5), 1),
                "baseline_ctr": round(rng.uniform(*prof["ctr"]), 4),
                "baseline_completion_rate": round(rng.uniform(*prof["completion"]), 4),
                "baseline_impressions_24h": int(rng.uniform(*prof["impressions"])),
                "bio": f"专注 {cat_zh} 方向的原创视频内容创作。",
                "target_follower_count": int(rng.uniform(*prof["followers"])),
                "video_count": 30,
                "flagship": None,
            }
        )
    return creators


def _distribute_video_counts(creators: list[dict[str, Any]], total_videos: int) -> list[int]:
    if not creators:
        return []
    counts = [int(c["video_count"]) for c in creators]
    diff = total_videos - sum(counts)
    # Keep flagship creators' explicit video counts untouched when possible
    start_idx = min(len(FLAGSHIP_CREATORS), len(creators) - 1) if len(creators) > len(FLAGSHIP_CREATORS) else 0
    if diff > 0:
        idx = start_idx
        while diff > 0:
            counts[idx] += 1
            diff -= 1
            idx = start_idx + ((idx - start_idx + 1) % (len(creators) - start_idx))
    elif diff < 0:
        idx = len(creators) - 1
        while diff < 0:
            if counts[idx] > 1:
                counts[idx] -= 1
                diff += 1
            idx = (idx - 1) % len(creators)
    return counts


def _assign_bulk_scenarios(creators: list[dict[str, Any]], rng: random.Random) -> dict[str, ScenarioType]:
    """Assign diverse verifiable scenarios to ~35% of non-flagship creators."""
    rotation: tuple[ScenarioType, ...] = (
        "ctr_drop",
        "traffic_collapse",
        "retention_hook_drop",
        "retention_mid_drop",
        "follower_churn_spike",
        "viral_outlier",
        "search_evergreen",
        "schedule_drop_offpeak",
        "healthy_control",
    )
    assignments: dict[str, ScenarioType] = {}
    bulk = [c for c in creators if c["flagship"] is None]
    for i, c in enumerate(bulk):
        if i < 36:
            assignments[c["creator_id"]] = rotation[i % len(rotation)]
    del rng
    return assignments


def _build_publish_dates(
    creator_id: str,
    count: int,
    anchor_date: date,
    rng: random.Random,
    *,
    is_flagship_cr0001: bool,
    force_recent_uploads: int | None = None,
) -> list[date]:
    """Return sorted ascending publish dates (count items) ending near anchor_date."""
    if is_flagship_cr0001 and count >= 12:
        # Exactly 8 original uploads inside [anchor-29d, anchor] = [2026-11-19, 2026-12-18],
        # with the latest video published yesterday (2026-12-17) for flagship CTR drop!
        recent_8 = [
            anchor_date - timedelta(days=29),  # 2026-11-19
            anchor_date - timedelta(days=25),  # 2026-11-23
            anchor_date - timedelta(days=21),  # 2026-11-27
            anchor_date - timedelta(days=17),  # 2026-12-01
            anchor_date - timedelta(days=13),  # 2026-12-05
            anchor_date - timedelta(days=9),   # 2026-12-09
            anchor_date - timedelta(days=5),   # 2026-12-13
            anchor_date - timedelta(days=1),   # 2026-12-17 (flagship CTR drop)
        ]
        older_needed = count - len(recent_8)
        older_dates: list[date] = []
        # Space older videos smoothly across [anchor-180d, anchor-32d]
        span = 148
        for k in range(older_needed):
            offset = 32 + round((span - 1) * (k / max(1, older_needed - 1)))
            older_dates.append(anchor_date - timedelta(days=offset))
        return sorted(older_dates + recent_8)

    del creator_id
    recent_target = force_recent_uploads if force_recent_uploads is not None else rng.randint(4, 7)
    recent_target = min(recent_target, count, 10)
    dates: list[date] = []
    # Distribute recent uploads inside [anchor-28d, anchor-1d]
    recent_offsets = sorted(rng.sample(range(1, 29), k=recent_target), reverse=True)
    for off in recent_offsets:
        dates.append(anchor_date - timedelta(days=off))
    older_needed = count - recent_target
    if older_needed > 0:
        max_back = max(32 + older_needed * 3, 180)
        pool = list(range(30, max_back))
        picked = sorted(rng.sample(pool, k=min(older_needed, len(pool))), reverse=True)
        for off in picked:
            dates.append(anchor_date - timedelta(days=off))
        while len(dates) < count:
            dates.append(anchor_date - timedelta(days=rng.randint(30, 175)))
    return sorted(dates)


def _calibrate_cr0001_daily_views(
    daily_records: list[dict[str, Any]],
    *,
    video_is_original: dict[str, bool],
    window_start_30d: str,
    target_total: int,
    flagship_video_id: str,
    expiring_video_id: str,
    window_start_90d: str,
) -> None:
    """Adjust non-flagship daily views inside 30d window so rolling_30d_valid_views == 76,432 exact."""
    eligible_rows = [
        r
        for r in daily_records
        if r["metric_date"] >= window_start_30d
        and video_is_original.get(r["video_id"], True)
        and r["video_id"] != flagship_video_id
    ]
    # Also ensure expiring_video_id has elevated views on the earliest 3 days of the 30d window
    d0 = date.fromisoformat(window_start_30d)
    expiring_dates = {(d0 + timedelta(days=k)).isoformat() for k in range(3)}
    for r in eligible_rows:
        if r["video_id"] == expiring_video_id and r["metric_date"] in expiring_dates:
            boost = 2100
            r["views"] += boost
            r["clicks"] = r["views"]
            r["impressions"] = max(r["impressions"] + int(boost / 0.065), r["views"])
            r["watch_time_sec"] += round(boost * 240.0, 2)
            r["likes"] += round(boost * 0.058)
            r["favorites"] += round(boost * 0.032)
            r["recommend_views"] += boost

    current_sum = sum(
        r["views"]
        for r in daily_records
        if r["metric_date"] >= window_start_30d and video_is_original.get(r["video_id"], True)
    )
    delta = target_total - current_sum
    if delta == 0 or not eligible_rows:
        return

    # Sort adjustable rows deterministically (exclude expiring spike days when reducing)
    adjustable = [
        r
        for r in eligible_rows
        if not (r["video_id"] == expiring_video_id and r["metric_date"] in expiring_dates)
    ]
    adjustable.sort(key=lambda r: (r["metric_date"], r["video_id"]), reverse=True)
    if not adjustable:
        adjustable = eligible_rows

    if delta > 0:
        weights = [max(1.0, float(r["views"])) for r in adjustable]
        adds = _allocate_by_weights(delta, weights)
        for r, add in zip(adjustable, adds, strict=True):
            if add <= 0:
                continue
            r["views"] += add
            r["clicks"] = r["views"]
            r["impressions"] = max(r["impressions"] + round(add / 0.065), r["views"])
            r["watch_time_sec"] += round(add * 240.0, 2)
            r["recommend_views"] += add
            r["likes"] = min(r["views"], r["likes"] + round(add * 0.058))
            r["favorites"] = min(r["views"], r["favorites"] + round(add * 0.032))
    else:
        to_remove = -delta
        # Cap per-row reduction so rows stay realistic (> 15 views)
        caps = [max(0, r["views"] - 15) for r in adjustable]
        if sum(caps) < to_remove:
            caps = [r["views"] for r in adjustable]
        rems = _allocate_by_weights(to_remove, [float(c) for c in caps])
        for r, sub in zip(adjustable, rems, strict=True):
            sub = min(sub, r["views"])
            if sub <= 0:
                continue
            old_views = max(1, r["views"])
            ratio = (r["views"] - sub) / old_views
            r["views"] -= sub
            r["clicks"] = r["views"]
            r["impressions"] = max(r["views"], round(r["impressions"] * ratio))
            r["watch_time_sec"] = round(r["watch_time_sec"] * ratio, 2)
            r["likes"] = min(r["views"], round(r["likes"] * ratio))
            r["favorites"] = min(r["views"], round(r["favorites"] * ratio))
            r["comments"] = min(r["views"], round(r["comments"] * ratio))
            r["shares"] = min(r["views"], round(r["shares"] * ratio))
            # Re-balance channel views cleanly to sum == new views
            ch_vals = [
                r["recommend_views"],
                r["search_views"],
                r["following_views"],
                r["external_views"],
                r["other_views"],
            ]
            new_ch = _allocate_by_weights(r["views"], [float(max(0, x)) for x in ch_vals])
            (
                r["recommend_views"],
                r["search_views"],
                r["following_views"],
                r["external_views"],
                r["other_views"],
            ) = new_ch
    del window_start_90d


def _is_seeded(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT value FROM platform_seed_meta WHERE key = 'seed_version'"
    ).fetchone()
    return row is not None and bool(str(row["value"]))


def seed_platform_data(
    conn: sqlite3.Connection,
    *,
    reset: bool = False,
    random_seed: int = DEFAULT_RANDOM_SEED,
    anchor_date: date = DEFAULT_ANCHOR_DATE,
    window_days: int = DEFAULT_WINDOW_DAYS,
    creator_count: int = DEFAULT_CREATOR_COUNT,
    video_count: int = DEFAULT_VIDEO_COUNT,
) -> SeedResult:
    """Populate the CreatorOps simulated video platform tables deterministically."""
    t0 = time.perf_counter()
    ensure_platform_schema(conn)

    if not reset and _is_seeded(conn):
        counts = conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM creators) AS creators,
                (SELECT COUNT(*) FROM platform_videos) AS videos,
                (SELECT COUNT(*) FROM video_daily_metrics) AS vdaily,
                (SELECT COUNT(*) FROM creator_daily_metrics) AS cdaily,
                (SELECT COUNT(*) FROM video_traffic_sources) AS traffic,
                (SELECT COUNT(*) FROM video_retention_curves) AS retention,
                (SELECT COUNT(*) FROM video_audience_segments) AS audience,
                (SELECT COUNT(*) FROM creator_account_events) AS events,
                (SELECT COUNT(*) FROM platform_eligibility_rules) AS rules,
                (SELECT COUNT(*) FROM platform_scenarios) AS scenarios
            """
        ).fetchone()
        return SeedResult(
            seeded=False,
            skipped_existing=True,
            seed_version=SEED_VERSION,
            anchor_date=anchor_date.isoformat(),
            window_days=window_days,
            random_seed=random_seed,
            creators=int(counts["creators"]),
            videos=int(counts["videos"]),
            video_daily_rows=int(counts["vdaily"]),
            creator_daily_rows=int(counts["cdaily"]),
            traffic_source_rows=int(counts["traffic"]),
            retention_rows=int(counts["retention"]),
            audience_segment_rows=int(counts["audience"]),
            account_event_rows=int(counts["events"]),
            rule_rows=int(counts["rules"]),
            scenario_rows=int(counts["scenarios"]),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    rng = random.Random(random_seed)
    window_start = anchor_date - timedelta(days=window_days - 1)
    window_start_iso = window_start.isoformat()
    window_start_30d_iso = (anchor_date - timedelta(days=29)).isoformat()
    all_dates = [window_start + timedelta(days=i) for i in range(window_days)]
    all_date_isos = [d.isoformat() for d in all_dates]

    creators = _build_creator_roster(creator_count, rng, anchor_date)
    video_counts = _distribute_video_counts(creators, video_count)
    bulk_scenarios = _assign_bulk_scenarios(creators, rng)

    creator_rows: list[tuple[Any, ...]] = []
    event_rows: list[tuple[Any, ...]] = []
    video_rows: list[tuple[Any, ...]] = []
    snapshot_rows: list[tuple[Any, ...]] = []
    vdaily_rows: list[tuple[Any, ...]] = []
    traffic_rows: list[tuple[Any, ...]] = []
    retention_rows: list[tuple[Any, ...]] = []
    audience_rows: list[tuple[Any, ...]] = []
    cdaily_rows: list[tuple[Any, ...]] = []
    scenario_rows: list[tuple[Any, ...]] = []

    vid_seq = 0
    evt_seq = 0
    scn_seq = 0

    def next_event_id() -> str:
        nonlocal evt_seq
        evt_seq += 1
        return f"evt_{evt_seq:05d}"

    def next_scenario_id() -> str:
        nonlocal scn_seq
        scn_seq += 1
        return f"scn_{scn_seq:04d}"

    for c_idx, creator in enumerate(creators):
        cid = str(creator["creator_id"])
        cat: CreatorCategory = creator["primary_category"]
        topics = CATEGORY_TOPICS[cat]
        flagship: FlagshipCreatorSpec | None = creator["flagship"]
        v_count = video_counts[c_idx]
        is_cr0001 = cid == "cr_0001"
        is_cr0005 = cid == "cr_0005"
        is_cr0006 = cid == "cr_0006"
        is_cr0007 = cid == "cr_0007"
        is_cr0009 = cid == "cr_0009"
        bulk_scn = bulk_scenarios.get(cid)

        force_recent: int | None = None
        if is_cr0006 or is_cr0007:
            force_recent = 6
        pub_dates = _build_publish_dates(
            cid,
            v_count,
            anchor_date,
            rng,
            is_flagship_cr0001=is_cr0001,
            force_recent_uploads=force_recent,
        )

        # Ensure cr_0009 has one video anchored ~60 days ago for evergreen search demonstration
        if is_cr0009 and v_count >= 10:
            evergreen_target_date = anchor_date - timedelta(days=59)
            pub_dates[-8] = evergreen_target_date
            pub_dates.sort()
        # Ensure cr_0002..cr_0004, cr_0008, cr_0010 have their flagship video on a clear recent date
        if cid in ("cr_0002", "cr_0003") and v_count >= 1:
            pub_dates[-1] = anchor_date - timedelta(days=2)
            pub_dates.sort()
        elif cid == "cr_0004" and v_count >= 1:
            pub_dates[-1] = anchor_date - timedelta(days=3)
            pub_dates.sort()
        elif cid == "cr_0008" and v_count >= 1:
            pub_dates[-1] = anchor_date - timedelta(days=4)
            pub_dates.sort()
        elif cid == "cr_0010" and v_count >= 1:
            pub_dates[-1] = anchor_date - timedelta(days=2)
            pub_dates.sort()

        # Track per-video scenario assignment
        video_scenarios: dict[int, ScenarioType] = {}
        flagship_idx = v_count - 1
        evergreen_idx = v_count - 8 if v_count >= 10 else v_count - 1
        if is_cr0001:
            video_scenarios[flagship_idx] = "ctr_drop"
        elif cid == "cr_0002":
            video_scenarios[flagship_idx] = "traffic_collapse"
            if v_count >= 3:
                video_scenarios[v_count - 3] = "healthy_control"
        elif cid == "cr_0003":
            video_scenarios[flagship_idx] = "retention_hook_drop"
        elif cid == "cr_0004":
            video_scenarios[flagship_idx] = "retention_mid_drop"
        elif cid == "cr_0008":
            video_scenarios[flagship_idx] = "viral_outlier"
        elif is_cr0009:
            video_scenarios[evergreen_idx] = "search_evergreen"
        elif cid == "cr_0010":
            video_scenarios[flagship_idx] = "schedule_drop_offpeak"
        elif bulk_scn in (
            "ctr_drop",
            "traffic_collapse",
            "retention_hook_drop",
            "retention_mid_drop",
            "viral_outlier",
            "schedule_drop_offpeak",
            "healthy_control",
        ):
            video_scenarios[flagship_idx] = bulk_scn
        elif bulk_scn == "search_evergreen":
            video_scenarios[evergreen_idx] = "search_evergreen"

        # Account events (verification, strikes, topic pivots, incentive)
        if creator["is_real_name_verified"] and creator["real_name_verified_at"]:
            event_rows.append(
                (
                    next_event_id(),
                    cid,
                    "verification_passed",
                    "info",
                    f"{creator['real_name_verified_at']} 10:00:00",
                    None,
                    "resolved",
                    None,
                    "实名认证审核通过。",
                )
            )
        if creator["is_incentive_enabled"] and creator["incentive_enabled_at"]:
            event_rows.append(
                (
                    next_event_id(),
                    cid,
                    "incentive_applied",
                    "info",
                    f"{creator['incentive_enabled_at']} 11:30:00",
                    None,
                    "resolved",
                    None,
                    "创作激励计划已开通。",
                )
            )
        if is_cr0005 or bulk_scn == "follower_churn_spike":
            pivot_date = (anchor_date - timedelta(days=10)).isoformat()
            event_rows.append(
                (
                    next_event_id(),
                    cid,
                    "topic_pivot",
                    "low",
                    f"{pivot_date} 09:00:00",
                    None,
                    "active",
                    None,
                    "近期投稿题材出现明显切换，连续发布跨领域内容。",
                )
            )
        if is_cr0006:
            occurred = (anchor_date - timedelta(days=20)).isoformat()
            expires = (anchor_date + timedelta(days=70)).isoformat()
            event_rows.append(
                (
                    next_event_id(),
                    cid,
                    "violation_strike",
                    "high",
                    f"{occurred} 14:20:00",
                    expires,
                    "active",
                    None,
                    "因搬运未授权片段触发严重违规记录（90天有效）。",
                )
            )
        elif is_cr0007:
            event_rows.append(
                (
                    next_event_id(),
                    cid,
                    "verification_rejected",
                    "medium",
                    f"{(anchor_date - timedelta(days=14)).isoformat()} 16:40:00",
                    None,
                    "active",
                    None,
                    "实名认证证件反光未通过，需在移动端重新提交。",
                )
            )
        elif not creator["is_real_name_verified"]:
            event_rows.append(
                (
                    next_event_id(),
                    cid,
                    "verification_rejected",
                    "low",
                    f"{(anchor_date - timedelta(days=25)).isoformat()} 12:10:00",
                    None,
                    "active",
                    None,
                    "尚未完成实名认证。",
                )
            )
        elif c_idx % 17 == 0:
            event_rows.append(
                (
                    next_event_id(),
                    cid,
                    "violation_warning",
                    "low",
                    f"{(anchor_date - timedelta(days=35)).isoformat()} 15:00:00",
                    (anchor_date + timedelta(days=55)).isoformat(),
                    "resolved",
                    None,
                    "标题存在轻微夸张表述，已完成修改提醒。",
                )
            )

        creator_vdaily: list[dict[str, Any]] = []
        creator_video_is_original: dict[str, bool] = {}
        creator_uploads_total: dict[str, int] = defaultdict(int)
        creator_uploads_original: dict[str, int] = defaultdict(int)
        creator_baseline_imp = int(creator["baseline_impressions_24h"])
        creator_baseline_ctr = float(creator["baseline_ctr"])
        creator_baseline_comp = float(creator["baseline_completion_rate"])

        cr0001_flagship_vid = ""
        cr0001_expiring_vid = ""
        # Deterministic symmetric multipliers for cr_0001's 10 prior peer videos
        cr0001_peer_imp_mult = (0.94, 1.06, 0.96, 1.04, 0.98, 1.02, 0.95, 1.05, 0.97, 1.03)
        cr0001_peer_ctr_mult = (0.96, 1.04, 0.98, 1.02, 0.97, 1.03, 0.95, 1.05, 0.99, 1.01)

        # Ensure cr_0006 & cr_0007 easily clear 100k rolling 30d views for unambiguous eligibility checks
        min_imp_scale = 1.65 if is_cr0006 else (1.55 if is_cr0007 else 1.0)

        for v_local_idx, pub_date in enumerate(pub_dates):
            vid_seq += 1
            vid = f"vid_{vid_seq:05d}"
            v_scn = video_scenarios.get(v_local_idx)
            is_flagship_video = flagship is not None and v_scn is not None

            # Topic & metadata
            if is_cr0001 and v_scn == "ctr_drop":
                topic = "ai_agent"
                title = "深度拆解 Multi-Agent 框架设计"
                title_len = len(title)
                title_has_scenario = 0
                title_has_number = 0
                cover_style: CoverStyle = "text_heavy"
                series_name = "AI Agent 工程实战"
                duration_sec = 540
                pub_hour = 18
                pub_minute = 30
                cr0001_flagship_vid = vid
            elif is_cr0001 and v_local_idx == v_count - 8:
                topic = "ai_deployment"
                title = "AI部署实战：本地推理吞吐提升3倍的参数调优"
                title_len = len(title)
                title_has_scenario = 1
                title_has_number = 1
                cover_style = "demo_screenshot"
                series_name = "AI部署系列"
                duration_sec = 520
                pub_hour = 19
                pub_minute = 0
                cr0001_expiring_vid = vid
            elif is_cr0001:
                # Keep prior peer videos in the same series/category with clear scenario titles
                topic = "ai_deployment" if v_local_idx % 2 == 0 else "ai_agent"
                title, title_len, title_has_scenario, title_has_number = _make_title(
                    topic, abstract=False, rng=rng
                )
                cover_style = rng.choice(COVER_STYLES_HEALTHY)
                series_name = "AI部署系列" if topic == "ai_deployment" else "AI Agent 工程实战"
                duration_sec = rng.randint(420, 660)
                pub_hour = rng.choice((18, 19, 20))
                pub_minute = rng.choice((0, 15, 30))
            elif v_scn == "ctr_drop":
                topic = topics[v_local_idx % len(topics)]
                title, title_len, title_has_scenario, title_has_number = _make_title(
                    topic, abstract=True, rng=rng
                )
                cover_style = "text_heavy"
                series_name = f"{TOPIC_LABELS[topic]}系列"
                duration_sec = rng.randint(360, 720)
                pub_hour = rng.choice((18, 19, 20))
                pub_minute = 30
            elif v_scn == "schedule_drop_offpeak":
                topic = topics[v_local_idx % len(topics)]
                title, title_len, title_has_scenario, title_has_number = _make_title(
                    topic, abstract=False, rng=rng
                )
                cover_style = "demo_screenshot"
                series_name = f"{TOPIC_LABELS[topic]}系列"
                duration_sec = rng.randint(320, 600)
                pub_hour = 3
                pub_minute = 30
            else:
                topic = topics[v_local_idx % len(topics)]
                title, title_len, title_has_scenario, title_has_number = _make_title(
                    topic, abstract=(rng.random() < 0.2), rng=rng
                )
                cover_style = rng.choice(COVER_STYLES_HEALTHY)
                series_name = f"{TOPIC_LABELS[topic]}系列"
                duration_sec = rng.randint(180, 960)
                pub_hour = rng.choice((11, 12, 17, 18, 19, 20, 21))
                pub_minute = rng.choice((0, 15, 30, 45))

            is_orig = 1
            if not is_cr0001 and not is_cr0006 and not is_cr0007 and v_scn is None and rng.random() < 0.05:
                is_orig = 0
            pub_dt = datetime.combine(pub_date, dt_time(pub_hour, pub_minute))
            pub_date_iso = pub_date.isoformat()
            creator_video_is_original[vid] = is_orig == 1
            creator_uploads_total[pub_date_iso] += 1
            if is_orig:
                creator_uploads_original[pub_date_iso] += 1

            tags = [cat, topic, TOPIC_LABELS[topic]]
            video_rows.append(
                (
                    vid,
                    cid,
                    title,
                    cat,
                    topic,
                    series_name,
                    duration_sec,
                    is_orig,
                    "public",
                    "published",
                    pub_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    pub_date_iso,
                    pub_hour,
                    pub_date.weekday(),
                    cover_style,
                    title_len,
                    title_has_scenario,
                    title_has_number,
                    json.dumps(tags, ensure_ascii=False),
                    creator["client_platform"],
                    creator["client_version"],
                )
            )

            # Compute exact first_24h snapshot metrics
            if is_cr0001 and v_scn == "ctr_drop":
                imp_24h = 52000
                ctr_24h = 0.028
                clicks_24h = 1456
                comp_24h = 0.43
                like_rate = 0.062
                fav_rate = 0.048
                cmt_rate = 0.0165
                share_rate = 0.0124
                hook_5s_override = None
                mid_cliff = False
            elif is_cr0001 and (v_count - 11) <= v_local_idx < (v_count - 1):
                peer_i = v_local_idx - (v_count - 11)
                imp_24h = round(58000 * cr0001_peer_imp_mult[peer_i])
                ctr_24h = round(0.065 * cr0001_peer_ctr_mult[peer_i], 4)
                clicks_24h = round(imp_24h * ctr_24h)
                comp_24h = round(0.45 + (0.01 if peer_i % 2 == 0 else -0.01), 4)
                like_rate = 0.058
                fav_rate = 0.032
                cmt_rate = 0.012
                share_rate = 0.008
                hook_5s_override = None
                mid_cliff = False
            else:
                imp_base = creator_baseline_imp * min_imp_scale * rng.uniform(0.88, 1.12)
                ctr_base = creator_baseline_ctr * rng.uniform(0.90, 1.10)
                comp_base = creator_baseline_comp * rng.uniform(0.92, 1.08)
                like_rate = rng.uniform(0.046, 0.064)
                fav_rate = rng.uniform(0.024, 0.038)
                cmt_rate = rng.uniform(0.008, 0.015)
                share_rate = rng.uniform(0.005, 0.011)
                hook_5s_override = None
                mid_cliff = False

                if v_scn == "ctr_drop":
                    imp_base = creator_baseline_imp * rng.uniform(0.86, 0.96)
                    ctr_base = creator_baseline_ctr * rng.uniform(0.38, 0.48)
                    comp_base = creator_baseline_comp * rng.uniform(0.94, 1.02)
                    fav_rate = rng.uniform(0.038, 0.052)
                elif v_scn == "traffic_collapse":
                    imp_base = creator_baseline_imp * rng.uniform(0.28, 0.36)
                    ctr_base = creator_baseline_ctr * rng.uniform(0.96, 1.05)
                    comp_base = creator_baseline_comp * rng.uniform(0.97, 1.05)
                elif v_scn == "retention_hook_drop":
                    imp_base = creator_baseline_imp * rng.uniform(0.85, 0.98)
                    ctr_base = creator_baseline_ctr * rng.uniform(0.95, 1.04)
                    comp_base = creator_baseline_comp * rng.uniform(0.36, 0.44)
                    hook_5s_override = rng.uniform(0.32, 0.39)
                elif v_scn == "retention_mid_drop":
                    imp_base = creator_baseline_imp * rng.uniform(0.90, 1.02)
                    ctr_base = creator_baseline_ctr * rng.uniform(0.96, 1.05)
                    comp_base = creator_baseline_comp * rng.uniform(0.50, 0.60)
                    hook_5s_override = rng.uniform(0.71, 0.77)
                    mid_cliff = True
                elif v_scn == "viral_outlier":
                    imp_base = creator_baseline_imp * rng.uniform(4.2, 5.8)
                    ctr_base = min(0.145, creator_baseline_ctr * rng.uniform(1.60, 1.85))
                    comp_base = min(0.72, creator_baseline_comp * rng.uniform(1.14, 1.24))
                    like_rate = rng.uniform(0.075, 0.095)
                    fav_rate = rng.uniform(0.052, 0.072)
                    share_rate = rng.uniform(0.032, 0.048)
                elif v_scn == "search_evergreen":
                    imp_base = creator_baseline_imp * rng.uniform(0.70, 0.85)
                    ctr_base = min(0.11, creator_baseline_ctr * rng.uniform(1.12, 1.25))
                    comp_base = min(0.68, creator_baseline_comp * rng.uniform(1.06, 1.15))
                elif v_scn == "schedule_drop_offpeak":
                    imp_base = creator_baseline_imp * rng.uniform(0.38, 0.48)
                    ctr_base = creator_baseline_ctr * rng.uniform(0.98, 1.06)
                    comp_base = creator_baseline_comp * rng.uniform(0.98, 1.05)

                imp_24h = max(200, round(imp_base))
                ctr_24h = _clamp(ctr_base, 0.008, 0.25)
                clicks_24h = min(imp_24h, max(1, round(imp_24h * ctr_24h)))
                comp_24h = round(_clamp(comp_base, 0.08, 0.82), 4)

            views_24h = clicks_24h
            ctr_exact = round(clicks_24h / max(1, imp_24h), 6)
            ret_points, r3, r5, r30 = _build_retention_curve(
                duration_sec=duration_sec,
                completion_rate=comp_24h,
                hook_5s_target=hook_5s_override,
                mid_drop_cliff=mid_cliff,
                rng=rng,
            )
            for ctype, cval, clabel, crate in ret_points:
                retention_rows.append((vid, ctype, cval, clabel, crate))

            # Average watch time consistent with completion & curve shape
            avg_watch_24h = round(
                _clamp(duration_sec * (comp_24h * 0.72 + r5 * 0.24), 4.0, float(duration_sec)),
                2,
            )
            watch_total_24h = round(avg_watch_24h * views_24h, 2)
            likes_24h = min(views_24h, round(views_24h * like_rate))
            favs_24h = min(views_24h, round(views_24h * fav_rate))
            cmts_24h = min(views_24h, round(views_24h * cmt_rate))
            shares_24h = min(views_24h, round(views_24h * share_rate))
            new_fol_24h = min(views_24h, max(0, round(views_24h * rng.uniform(0.006, 0.016))))
            unfol_24h = max(0, round(new_fol_24h * (rng.uniform(0.05, 0.14))))

            snapshot_end_at = (pub_dt + timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
            snapshot_rows.append(
                (
                    vid,
                    cid,
                    snapshot_end_at,
                    imp_24h,
                    clicks_24h,
                    views_24h,
                    ctr_exact,
                    avg_watch_24h,
                    watch_total_24h,
                    comp_24h,
                    r3,
                    r5,
                    r30,
                    likes_24h,
                    favs_24h,
                    cmts_24h,
                    shares_24h,
                    new_fol_24h,
                    unfol_24h,
                )
            )

            # Traffic breakdown for first_24h (exact sum == snapshot_24h)
            ch_imp_w, ch_ctr_m = _channel_weights_for_scenario(v_scn, rng)
            ch_imps = _allocate_by_weights(imp_24h, ch_imp_w)
            ch_click_w = [ch_imps[i] * ch_ctr_m[i] for i in range(len(ALL_CHANNELS))]
            ch_clicks = _allocate_bounded(clicks_24h, ch_click_w, ch_imps)
            ch_fols = _allocate_by_weights(new_fol_24h, [float(x) for x in ch_clicks])

            for i, ch in enumerate(ALL_CHANNELS):
                c_imp = ch_imps[i]
                c_clk = ch_clicks[i]
                ch_comp_mult = {"recommend": 0.96, "search": 1.12, "following": 1.16, "external": 0.92, "other": 0.85}[ch]
                c_comp = round(_clamp(comp_24h * ch_comp_mult, 0.05, 0.92), 4)
                c_avg_watch = round(_clamp(avg_watch_24h * ch_comp_mult, 2.0, float(duration_sec)), 2)
                c_wt = round(c_avg_watch * c_clk, 2)
                traffic_rows.append(
                    (
                        vid,
                        "first_24h",
                        ch,
                        cid,
                        c_imp,
                        c_clk,
                        c_clk,
                        c_wt,
                        c_avg_watch,
                        c_comp,
                        ch_fols[i],
                    )
                )

            # Audience segments for first_24h
            # 1) follower_status (exact sum == snapshot_24h)
            fol_imp_share = 0.16 if v_scn != "viral_outlier" else 0.08
            ret_imp = min(imp_24h, max(1, round(imp_24h * fol_imp_share)))
            new_imp = imp_24h - ret_imp
            if v_scn == "ctr_drop":
                # New viewers hesitate much more than returning followers
                seg_clk_w = [new_imp * 0.72, ret_imp * 2.40]
            else:
                seg_clk_w = [new_imp * 0.92, ret_imp * 1.48]
            new_clk, ret_clk = _allocate_bounded(clicks_24h, seg_clk_w, [new_imp, ret_imp])
            new_like, ret_like = _allocate_by_weights(likes_24h, [float(new_clk), float(ret_clk) * 1.25])
            new_fav, ret_fav = _allocate_by_weights(favs_24h, [float(new_clk), float(ret_clk) * 1.15])
            for seg_val, s_imp, s_clk, s_comp_m, s_like, s_fav in (
                ("new_viewer", new_imp, new_clk, 0.95, new_like, new_fav),
                ("returning_follower", ret_imp, ret_clk, 1.14, ret_like, ret_fav),
            ):
                s_comp = round(_clamp(comp_24h * s_comp_m, 0.05, 0.95), 4)
                s_wt = round(avg_watch_24h * s_comp_m * s_clk, 2)
                audience_rows.append(
                    (vid, "follower_status", seg_val, cid, s_imp, s_clk, s_clk, s_wt, s_comp, s_like, s_fav)
                )

            # 2) recommend_follower_split (exact sum == recommend channel in first_24h)
            rec_imp = ch_imps[0]
            rec_clk = ch_clicks[0]
            rec_ret_imp = min(rec_imp, round(rec_imp * (0.14 if v_scn != "viral_outlier" else 0.07)))
            rec_new_imp = rec_imp - rec_ret_imp
            if v_scn == "ctr_drop":
                # Explicitly lower new_viewer CTR in recommendation feed
                r_clk_w = [rec_new_imp * 0.65, rec_ret_imp * 2.95]
            else:
                r_clk_w = [rec_new_imp * 0.92, rec_ret_imp * 1.50]
            r_new_clk, r_ret_clk = _allocate_bounded(rec_clk, r_clk_w, [rec_new_imp, rec_ret_imp])
            for seg_val, s_imp, s_clk, s_comp_m in (
                ("new_viewer", rec_new_imp, r_new_clk, 0.94),
                ("returning_follower", rec_ret_imp, r_ret_clk, 1.15),
            ):
                s_comp = round(_clamp(comp_24h * s_comp_m, 0.05, 0.95), 4)
                s_wt = round(avg_watch_24h * s_comp_m * s_clk, 2)
                audience_rows.append(
                    (vid, "recommend_follower_split", seg_val, cid, s_imp, s_clk, s_clk, s_wt, s_comp, 0, 0)
                )

            # 3) interest_match (exact sum == snapshot_24h)
            int_w = [0.46, 0.34, 0.20] if v_scn != "ctr_drop" else [0.34, 0.34, 0.32]
            int_imps = _allocate_by_weights(imp_24h, int_w)
            int_clks = _allocate_bounded(
                clicks_24h,
                [int_imps[0] * 1.35, int_imps[1] * 0.95, int_imps[2] * 0.55],
                int_imps,
            )
            for seg_val, s_imp, s_clk, s_comp_m in (
                ("high_match", int_imps[0], int_clks[0], 1.12),
                ("adjacent_interest", int_imps[1], int_clks[1], 0.96),
                ("broad_explore", int_imps[2], int_clks[2], 0.78),
            ):
                s_comp = round(_clamp(comp_24h * s_comp_m, 0.05, 0.95), 4)
                s_wt = round(avg_watch_24h * s_comp_m * s_clk, 2)
                audience_rows.append(
                    (vid, "interest_match", seg_val, cid, s_imp, s_clk, s_clk, s_wt, s_comp, 0, 0)
                )

            # Daily metrics inside the 90-day observation window
            video_daily_list: list[dict[str, Any]] = []
            start_day = max(pub_date, window_start)
            cur = start_day
            ch_view_base_w = [float(max(1, x)) for x in ch_clicks]
            while cur <= anchor_date:
                days_since = (cur - pub_date).days
                mult = _decay_curve(
                    days_since,
                    evergreen=(v_scn == "search_evergreen"),
                    viral=(v_scn == "viral_outlier"),
                )
                noise = rng.uniform(0.88, 1.12)
                d_views = max(2, round(views_24h * mult * noise))
                if days_since == 0:
                    # Keep day 0 close to (or bounded by) first_24h scaled slightly for evening uploads
                    day0_share = _clamp((24.0 - pub_hour) / 24.0 + 0.32, 0.45, 0.95)
                    d_views = max(10, round(views_24h * day0_share))
                d_imp = max(d_views, round(d_views / max(0.012, ctr_exact * rng.uniform(0.92, 1.08))))
                d_wt = round(avg_watch_24h * d_views * rng.uniform(0.95, 1.05), 2)
                d_likes = min(d_views, round(d_views * like_rate * rng.uniform(0.85, 1.15)))
                d_favs = min(d_views, round(d_views * fav_rate * rng.uniform(0.85, 1.15)))
                d_cmts = min(d_views, round(d_views * cmt_rate * rng.uniform(0.8, 1.2)))
                d_shares = min(d_views, round(d_views * share_rate * rng.uniform(0.8, 1.2)))
                d_new_fol = min(d_views, round(d_views * rng.uniform(0.005, 0.014)))

                # Elevated unfollows during churn spike window (cr_0005 & bulk follower_churn_spike)
                is_churn_window = (is_cr0005 or bulk_scn == "follower_churn_spike") and (
                    cur >= anchor_date - timedelta(days=9)
                )
                if is_churn_window:
                    d_unfol = max(d_new_fol + rng.randint(1, 5), round(d_new_fol * rng.uniform(3.2, 4.8)))
                else:
                    d_unfol = max(0, round(d_new_fol * rng.uniform(0.08, 0.25)))

                # For evergreen videos, search share grows further after day 3
                if v_scn == "search_evergreen" and days_since >= 3:
                    d_ch_w = [0.16, 0.68, 0.07, 0.06, 0.03]
                else:
                    d_ch_w = ch_view_base_w
                ch_d_views = _allocate_by_weights(d_views, d_ch_w)

                rev_cents = (
                    round(d_views * rng.uniform(0.18, 0.36))
                    if (creator["is_incentive_enabled"] and is_orig)
                    else 0
                )

                rec_d = {
                    "video_id": vid,
                    "metric_date": cur.isoformat(),
                    "creator_id": cid,
                    "days_since_publish": days_since,
                    "impressions": d_imp,
                    "clicks": d_views,
                    "views": d_views,
                    "watch_time_sec": d_wt,
                    "likes": d_likes,
                    "favorites": d_favs,
                    "comments": d_cmts,
                    "shares": d_shares,
                    "new_followers": d_new_fol,
                    "unfollows": d_unfol,
                    "revenue_cents": rev_cents,
                    "recommend_views": ch_d_views[0],
                    "search_views": ch_d_views[1],
                    "following_views": ch_d_views[2],
                    "external_views": ch_d_views[3],
                    "other_views": ch_d_views[4],
                }
                video_daily_list.append(rec_d)
                creator_vdaily.append(rec_d)
                cur += timedelta(days=1)

            # Record scenarios (flagship + bulk)
            if v_scn is not None:
                scn_title = f"{creator['display_name']} - {v_scn} ({title[:18]})"
                sample_qs = {
                    "ctr_drop": [f"为什么我昨天发的 {vid} 播放量这么低？", "这期视频曝光差不多，为什么播放掉了一半多？"],
                    "traffic_collapse": [f"{vid} 点击率和完播都挺正常，为什么播放量还是低？"],
                    "retention_hook_drop": [f"{vid} 曝光点击都正常，为什么观众很快划走了？"],
                    "retention_mid_drop": [f"{vid} 留存曲线哪一段掉得最厉害？"],
                    "viral_outlier": [f"{vid} 为什么突然爆量？哪些指标最突出？"],
                    "search_evergreen": ["我哪期视频搜索流量占比最高、长尾最稳？"],
                    "schedule_drop_offpeak": [f"{vid} 内容表现正常，为什么首日曝光偏低？"],
                    "healthy_control": [f"{vid} 整体表现和我的历史均值相比怎么样？"],
                }.get(v_scn, [f"帮我诊断视频 {vid} 的表现"])
                scenario_rows.append(
                    (
                        next_scenario_id(),
                        v_scn,
                        cid,
                        vid,
                        pub_date_iso,
                        min(anchor_date, pub_date + timedelta(days=1)).isoformat(),
                        scn_title,
                        scenario_dict(
                            scenario_id="tmp",
                            scenario_type=v_scn,
                            creator_id=cid,
                            video_id=vid,
                            window_start=pub_date_iso,
                            window_end=anchor_date.isoformat(),
                            title=scn_title,
                            is_flagship=is_flagship_video,
                            ground_truth={},
                            sample_queries=[],
                        )["expected_primary_driver"],
                        1 if is_flagship_video else 0,
                        json.dumps(
                            {
                                "impressions_24h": imp_24h,
                                "clicks_24h": clicks_24h,
                                "views_24h": views_24h,
                                "ctr_24h": ctr_exact,
                                "completion_rate_24h": comp_24h,
                                "retention_5s": r5,
                                "like_rate_24h": round(likes_24h / max(1, views_24h), 4),
                                "favorite_rate_24h": round(favs_24h / max(1, views_24h), 4),
                                "publish_hour": pub_hour,
                                "cover_style": cover_style,
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(sample_qs, ensure_ascii=False),
                    )
                )

        # Calibrate cr_0001 EXACT 30-day rolling views == 76,432 before persisting daily/total_90d!
        if is_cr0001 and cr0001_flagship_vid and cr0001_expiring_vid:
            _calibrate_cr0001_daily_views(
                creator_vdaily,
                video_is_original=creator_video_is_original,
                window_start_30d=window_start_30d_iso,
                target_total=76432,
                flagship_video_id=cr0001_flagship_vid,
                expiring_video_id=cr0001_expiring_vid,
                window_start_90d=window_start_iso,
            )

        # Build total_90d video_traffic_sources strictly from final creator_vdaily!
        by_video_90d: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "impressions": 0,
                "clicks": 0,
                "views": 0,
                "watch_time_sec": 0.0,
                "new_followers": 0,
                "channels": [0, 0, 0, 0, 0],
            }
        )
        by_date: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "impressions": 0,
                "clicks": 0,
                "views": 0,
                "watch_time_sec": 0.0,
                "likes": 0,
                "favorites": 0,
                "comments": 0,
                "shares": 0,
                "new_followers": 0,
                "unfollows": 0,
                "revenue_cents": 0,
                "recommend_views": 0,
                "search_views": 0,
                "following_views": 0,
                "external_views": 0,
                "other_views": 0,
            }
        )
        for r in creator_vdaily:
            vdaily_rows.append(
                (
                    r["video_id"],
                    r["metric_date"],
                    r["creator_id"],
                    r["days_since_publish"],
                    r["impressions"],
                    r["clicks"],
                    r["views"],
                    round(r["watch_time_sec"], 2),
                    r["likes"],
                    r["favorites"],
                    r["comments"],
                    r["shares"],
                    r["new_followers"],
                    r["unfollows"],
                    r["revenue_cents"],
                    r["recommend_views"],
                    r["search_views"],
                    r["following_views"],
                    r["external_views"],
                    r["other_views"],
                )
            )
            agg_v = by_video_90d[r["video_id"]]
            agg_v["impressions"] += r["impressions"]
            agg_v["clicks"] += r["clicks"]
            agg_v["views"] += r["views"]
            agg_v["watch_time_sec"] += r["watch_time_sec"]
            agg_v["new_followers"] += r["new_followers"]
            agg_v["channels"][0] += r["recommend_views"]
            agg_v["channels"][1] += r["search_views"]
            agg_v["channels"][2] += r["following_views"]
            agg_v["channels"][3] += r["external_views"]
            agg_v["channels"][4] += r["other_views"]

            agg_d = by_date[r["metric_date"]]
            for k in (
                "impressions",
                "clicks",
                "views",
                "watch_time_sec",
                "likes",
                "favorites",
                "comments",
                "shares",
                "new_followers",
                "unfollows",
                "revenue_cents",
                "recommend_views",
                "search_views",
                "following_views",
                "external_views",
                "other_views",
            ):
                agg_d[k] += r[k]

        for vid, agg_v in by_video_90d.items():
            tot_imp = int(agg_v["impressions"])
            tot_clk = int(agg_v["clicks"])
            ch_views: list[int] = agg_v["channels"]
            # Guarantee channel impressions >= channel clicks and exact total sum
            extra_imp = max(0, tot_imp - tot_clk)
            extra_alloc = _allocate_by_weights(extra_imp, [float(max(1, x)) for x in ch_views])
            ch_imps_90d = [ch_views[i] + extra_alloc[i] for i in range(len(ALL_CHANNELS))]
            ch_fols_90d = _allocate_by_weights(int(agg_v["new_followers"]), [float(max(0, x)) for x in ch_views])
            avg_w_tot = agg_v["watch_time_sec"] / max(1, tot_clk)
            for i, ch in enumerate(ALL_CHANNELS):
                cv = ch_views[i]
                traffic_rows.append(
                    (
                        vid,
                        "total_90d",
                        ch,
                        cid,
                        ch_imps_90d[i],
                        cv,
                        cv,
                        round(avg_w_tot * cv, 2),
                        round(avg_w_tot, 2) if cv > 0 else 0.0,
                        0.45 if cv > 0 else 0.0,
                        ch_fols_90d[i],
                    )
                )

        # Reconcile creator follower walk strictly with target_follower_count
        net_changes = [by_date[d_iso]["new_followers"] - by_date[d_iso]["unfollows"] for d_iso in all_date_isos]
        total_net = sum(net_changes)
        target_fol = int(creator["target_follower_count"])
        initial_fol = target_fol - total_net
        # Ensure non-negative starting & running follower balance
        min_prefix = 0
        running = 0
        for delta in net_changes:
            running += delta
            if running < min_prefix:
                min_prefix = running
        if initial_fol + min_prefix < 50:
            shift = 50 - (initial_fol + min_prefix)
            initial_fol += shift
            target_fol += shift

        running_fol = initial_fol
        rolling_30d_views = 0
        rolling_30d_orig = 0
        for d_iso in all_date_isos:
            agg_d = by_date[d_iso]
            net = int(agg_d["new_followers"] - agg_d["unfollows"])
            running_fol += net
            orig_up = creator_uploads_original.get(d_iso, 0)
            tot_up = creator_uploads_total.get(d_iso, 0)
            if d_iso >= window_start_30d_iso:
                rolling_30d_views += int(agg_d["views"])
                rolling_30d_orig += orig_up
            cdaily_rows.append(
                (
                    cid,
                    d_iso,
                    int(agg_d["impressions"]),
                    int(agg_d["clicks"]),
                    int(agg_d["views"]),
                    round(float(agg_d["watch_time_sec"]), 2),
                    int(agg_d["likes"]),
                    int(agg_d["favorites"]),
                    int(agg_d["comments"]),
                    int(agg_d["shares"]),
                    int(agg_d["new_followers"]),
                    int(agg_d["unfollows"]),
                    net,
                    running_fol,
                    orig_up,
                    tot_up,
                    int(agg_d["revenue_cents"]),
                    int(agg_d["recommend_views"]),
                    int(agg_d["search_views"]),
                    int(agg_d["following_views"]),
                    int(agg_d["external_views"]),
                    int(agg_d["other_views"]),
                )
            )

        creator_rows.append(
            (
                cid,
                creator["handle"],
                creator["display_name"],
                cat,
                creator["tier"],
                initial_fol,
                running_fol,
                creator["is_real_name_verified"],
                creator["real_name_verified_at"],
                creator["is_incentive_enabled"],
                creator["incentive_enabled_at"],
                creator["client_platform"],
                creator["client_version"],
                creator["account_status"],
                creator["joined_at"],
                creator["avg_upload_interval_days"],
                creator["baseline_ctr"],
                creator["baseline_completion_rate"],
                creator["bio"],
            )
        )

        # Creator-level scenarios (eligibility & follower churn)
        if is_cr0001:
            scenario_rows.append(
                (
                    next_scenario_id(),
                    "eligibility_near_miss",
                    cid,
                    None,
                    window_start_30d_iso,
                    anchor_date.isoformat(),
                    "阿明聊AI - 创作激励还差23,568有效播放量",
                    "rolling_30d_views_shortfall",
                    1,
                    json.dumps(
                        {
                            "rule_id": "creator_incentive_v2",
                            "follower_count": running_fol,
                            "rolling_30d_valid_views": 76432,
                            "shortfall_views": 23568,
                            "rolling_30d_original_uploads": rolling_30d_orig,
                            "is_real_name_verified": True,
                            "active_high_violations_90d": 0,
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        ["为什么我现在还不能开通创作激励？还差什么？", "我最近30天还差多少播放量？"],
                        ensure_ascii=False,
                    ),
                )
            )
        elif is_cr0005 or bulk_scn == "follower_churn_spike":
            scenario_rows.append(
                (
                    next_scenario_id(),
                    "follower_churn_spike",
                    cid,
                    None,
                    (anchor_date - timedelta(days=9)).isoformat(),
                    anchor_date.isoformat(),
                    f"{creator['display_name']} - 近10天掉粉异常",
                    "elevated_unfollows_after_topic_shift",
                    1 if is_cr0005 else 0,
                    json.dumps(
                        {
                            "last_10d_net_follower_change": sum(net_changes[-10:]),
                            "prior_30d_net_follower_change": sum(net_changes[-40:-10]),
                            "has_topic_pivot_event": True,
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(["我最近为什么掉粉这么厉害？", "近10天粉丝流失原因是什么？"], ensure_ascii=False),
                )
            )
        elif is_cr0006:
            scenario_rows.append(
                (
                    next_scenario_id(),
                    "eligibility_violation_blocked",
                    cid,
                    None,
                    window_start_30d_iso,
                    anchor_date.isoformat(),
                    "墨墨游戏解说 - 量化达标但严重违规拦截创作激励",
                    "active_high_severity_violation",
                    1,
                    json.dumps(
                        {
                            "rule_id": "creator_incentive_v2",
                            "follower_count": running_fol,
                            "rolling_30d_valid_views": rolling_30d_views,
                            "rolling_30d_original_uploads": rolling_30d_orig,
                            "is_real_name_verified": True,
                            "active_high_violations_90d": 1,
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(["我的粉丝和播放量都达标了，为什么不能开通创作激励？"], ensure_ascii=False),
                )
            )
        elif is_cr0007:
            scenario_rows.append(
                (
                    next_scenario_id(),
                    "eligibility_unverified",
                    cid,
                    None,
                    window_start_30d_iso,
                    anchor_date.isoformat(),
                    "苏苏效率日记 - 量化达标但未完成实名认证",
                    "real_name_verification_incomplete",
                    1,
                    json.dumps(
                        {
                            "rule_id": "creator_incentive_v2",
                            "follower_count": running_fol,
                            "rolling_30d_valid_views": rolling_30d_views,
                            "rolling_30d_original_uploads": rolling_30d_orig,
                            "is_real_name_verified": False,
                            "client_platform": creator["client_platform"],
                            "client_version": creator["client_version"],
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(["为什么我还没法开通创作激励？实名认证怎么重交？"], ensure_ascii=False),
                )
            )

    rule_rows = [
        (
            r.rule_id,
            r.program_name,
            r.version,
            r.status,
            r.effective_from,
            r.effective_to,
            r.description,
            json.dumps([c.to_dict() for c in r.criteria], ensure_ascii=False),
            r.policy_doc_ref,
        )
        for r in ELIGIBILITY_RULES
    ]

    prev_sync = conn.execute("PRAGMA synchronous").fetchone()[0]
    conn.execute("PRAGMA synchronous = OFF")
    try:
        with conn:
            for tbl in PLATFORM_TABLES:
                conn.execute(f"DELETE FROM {tbl}")

            conn.executemany(
                """
                INSERT INTO creators (
                    creator_id, handle, display_name, primary_category, tier,
                    initial_followers_before_window, follower_count,
                    is_real_name_verified, real_name_verified_at,
                    is_incentive_enabled, incentive_enabled_at,
                    client_platform, client_version, account_status,
                    joined_at, avg_upload_interval_days, baseline_ctr,
                    baseline_completion_rate, bio
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                creator_rows,
            )
            conn.executemany(
                """
                INSERT INTO creator_account_events (
                    event_id, creator_id, event_type, severity, occurred_at,
                    expires_at, status, related_video_id, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                event_rows,
            )
            conn.executemany(
                """
                INSERT INTO platform_videos (
                    video_id, creator_id, title, category, topic_cluster,
                    series_name, duration_sec, is_original, visibility,
                    publish_status, published_at, published_date, publish_hour,
                    publish_weekday, cover_style, title_length, title_has_scenario,
                    title_has_number, tags_json, upload_client, upload_client_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                video_rows,
            )
            conn.executemany(
                """
                INSERT INTO video_snapshots_24h (
                    video_id, creator_id, snapshot_end_at, impressions, clicks, views,
                    ctr, avg_watch_sec, watch_time_sec, completion_rate,
                    retention_3s, retention_5s, retention_30s,
                    likes, favorites, comments, shares, new_followers, unfollows_attributed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                snapshot_rows,
            )
            conn.executemany(
                """
                INSERT INTO video_daily_metrics (
                    video_id, metric_date, creator_id, days_since_publish,
                    impressions, clicks, views, watch_time_sec, likes, favorites,
                    comments, shares, new_followers, unfollows, revenue_cents,
                    recommend_views, search_views, following_views, external_views, other_views
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                vdaily_rows,
            )
            conn.executemany(
                """
                INSERT INTO video_traffic_sources (
                    video_id, window_type, source_channel, creator_id,
                    impressions, clicks, views, watch_time_sec, avg_watch_sec,
                    completion_rate, new_followers
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                traffic_rows,
            )
            conn.executemany(
                """
                INSERT INTO video_retention_curves (
                    video_id, checkpoint_type, checkpoint_value, label, retention_rate
                ) VALUES (?, ?, ?, ?, ?)
                """,
                retention_rows,
            )
            conn.executemany(
                """
                INSERT INTO video_audience_segments (
                    video_id, segment_dim, segment_value, creator_id,
                    impressions, clicks, views, watch_time_sec, completion_rate,
                    likes, favorites
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                audience_rows,
            )
            conn.executemany(
                """
                INSERT INTO creator_daily_metrics (
                    creator_id, metric_date, impressions, clicks, views,
                    watch_time_sec, likes, favorites, comments, shares,
                    new_followers, unfollows, net_follower_change, total_followers_eod,
                    original_uploads, total_uploads, revenue_cents,
                    recommend_views, search_views, following_views, external_views, other_views
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                cdaily_rows,
            )
            conn.executemany(
                """
                INSERT INTO platform_eligibility_rules (
                    rule_id, program_name, version, status, effective_from,
                    effective_to, description, criteria_json, policy_doc_ref
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rule_rows,
            )
            conn.executemany(
                """
                INSERT INTO platform_scenarios (
                    scenario_id, scenario_type, creator_id, video_id,
                    window_start, window_end, title, expected_primary_driver,
                    is_flagship, ground_truth_json, sample_queries_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                scenario_rows,
            )
            meta_rows = [
                ("seed_version", SEED_VERSION),
                ("random_seed", str(random_seed)),
                ("anchor_date", anchor_date.isoformat()),
                ("window_start", window_start_iso),
                ("window_days", str(window_days)),
                ("creator_count", str(len(creator_rows))),
                ("video_count", str(len(video_rows))),
            ]
            conn.executemany(
                """
                INSERT INTO platform_seed_meta (key, value, updated_at)
                VALUES (?, ?, datetime('now'))
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = datetime('now')
                """,
                meta_rows,
            )
    finally:
        conn.execute(f"PRAGMA synchronous = {prev_sync}")

    return SeedResult(
        seeded=True,
        skipped_existing=False,
        seed_version=SEED_VERSION,
        anchor_date=anchor_date.isoformat(),
        window_days=window_days,
        random_seed=random_seed,
        creators=len(creator_rows),
        videos=len(video_rows),
        video_daily_rows=len(vdaily_rows),
        creator_daily_rows=len(cdaily_rows),
        traffic_source_rows=len(traffic_rows),
        retention_rows=len(retention_rows),
        audience_segment_rows=len(audience_rows),
        account_event_rows=len(event_rows),
        rule_rows=len(rule_rows),
        scenario_rows=len(scenario_rows),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def verify_reconciliation(conn: sqlite3.Connection) -> ReconciliationReport:
    """Verify every accounting, funnel, retention, and creator-rollup invariant."""
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    # 1. creator_daily_metrics sums match video_daily_metrics sums
    bad_cdaily = conn.execute(
        """
        WITH v_agg AS (
            SELECT creator_id, metric_date,
                   SUM(impressions) AS imp, SUM(clicks) AS clk, SUM(views) AS vw,
                   SUM(new_followers) AS nf, SUM(unfollows) AS uf,
                   SUM(recommend_views) AS rec, SUM(search_views) AS srch,
                   SUM(following_views) AS fol, SUM(external_views) AS ext,
                   SUM(other_views) AS oth
            FROM video_daily_metrics
            GROUP BY creator_id, metric_date
        )
        SELECT COUNT(*) AS cnt
        FROM creator_daily_metrics c
        LEFT JOIN v_agg v ON v.creator_id = c.creator_id AND v.metric_date = c.metric_date
        WHERE c.impressions != COALESCE(v.imp, 0)
           OR c.clicks != COALESCE(v.clk, 0)
           OR c.views != COALESCE(v.vw, 0)
           OR c.new_followers != COALESCE(v.nf, 0)
           OR c.unfollows != COALESCE(v.uf, 0)
           OR c.net_follower_change != (c.new_followers - c.unfollows)
           OR c.views != (c.recommend_views + c.search_views + c.following_views + c.external_views + c.other_views)
        """
    ).fetchone()["cnt"]
    checks["creator_daily_matches_video_daily"] = int(bad_cdaily) == 0
    details["creator_daily_mismatches"] = int(bad_cdaily)

    # 2. creators.follower_count == initial_followers_before_window + sum(net_follower_change)
    bad_fol = conn.execute(
        """
        WITH net AS (
            SELECT creator_id, SUM(net_follower_change) AS total_net
            FROM creator_daily_metrics
            GROUP BY creator_id
        )
        SELECT COUNT(*) AS cnt
        FROM creators c
        JOIN net n ON n.creator_id = c.creator_id
        WHERE c.follower_count != c.initial_followers_before_window + n.total_net
        """
    ).fetchone()["cnt"]
    checks["follower_balance_reconciled"] = int(bad_fol) == 0
    details["follower_balance_mismatches"] = int(bad_fol)

    # 3. first_24h traffic sources sum EXACTLY to video_snapshots_24h
    bad_t24 = conn.execute(
        """
        WITH t AS (
            SELECT video_id, SUM(impressions) AS imp, SUM(clicks) AS clk, SUM(views) AS vw
            FROM video_traffic_sources
            WHERE window_type = 'first_24h'
            GROUP BY video_id
        )
        SELECT COUNT(*) AS cnt
        FROM video_snapshots_24h s
        JOIN t ON t.video_id = s.video_id
        WHERE s.impressions != t.imp OR s.clicks != t.clk OR s.views != t.vw
        """
    ).fetchone()["cnt"]
    checks["traffic_24h_matches_snapshot"] = int(bad_t24) == 0
    details["traffic_24h_mismatches"] = int(bad_t24)

    # 4. total_90d traffic sources sum EXACTLY to SUM(video_daily_metrics)
    bad_t90 = conn.execute(
        """
        WITH t AS (
            SELECT video_id, SUM(impressions) AS imp, SUM(clicks) AS clk, SUM(views) AS vw
            FROM video_traffic_sources
            WHERE window_type = 'total_90d'
            GROUP BY video_id
        ),
        d AS (
            SELECT video_id, SUM(impressions) AS imp, SUM(clicks) AS clk, SUM(views) AS vw
            FROM video_daily_metrics
            GROUP BY video_id
        )
        SELECT COUNT(*) AS cnt
        FROM d
        JOIN t ON t.video_id = d.video_id
        WHERE d.imp != t.imp OR d.clk != t.clk OR d.vw != t.vw
        """
    ).fetchone()["cnt"]
    checks["traffic_90d_matches_daily"] = int(bad_t90) == 0
    details["traffic_90d_mismatches"] = int(bad_t90)

    # 5. audience follower_status and interest_match sum EXACTLY to video_snapshots_24h
    bad_aud = conn.execute(
        """
        WITH a AS (
            SELECT video_id, segment_dim, SUM(impressions) AS imp, SUM(clicks) AS clk
            FROM video_audience_segments
            WHERE segment_dim IN ('follower_status', 'interest_match')
            GROUP BY video_id, segment_dim
        )
        SELECT COUNT(*) AS cnt
        FROM video_snapshots_24h s
        JOIN a ON a.video_id = s.video_id
        WHERE s.impressions != a.imp OR s.clicks != a.clk
        """
    ).fetchone()["cnt"]
    checks["audience_segments_match_snapshot"] = int(bad_aud) == 0
    details["audience_segment_mismatches"] = int(bad_aud)

    # 6. recommend_follower_split sums EXACTLY to recommend channel in first_24h
    bad_rec_aud = conn.execute(
        """
        WITH a AS (
            SELECT video_id, SUM(impressions) AS imp, SUM(clicks) AS clk
            FROM video_audience_segments
            WHERE segment_dim = 'recommend_follower_split'
            GROUP BY video_id
        )
        SELECT COUNT(*) AS cnt
        FROM video_traffic_sources t
        JOIN a ON a.video_id = t.video_id
        WHERE t.window_type = 'first_24h' AND t.source_channel = 'recommend'
          AND (t.impressions != a.imp OR t.clicks != a.clk)
        """
    ).fetchone()["cnt"]
    checks["recommend_split_matches_recommend_channel"] = int(bad_rec_aud) == 0
    details["recommend_split_mismatches"] = int(bad_rec_aud)

    # 7. retention curves are strictly non-increasing along checkpoint_value within each checkpoint_type
    bad_ret = conn.execute(
        """
        WITH ordered AS (
            SELECT video_id, checkpoint_type, checkpoint_value, retention_rate,
                   LAG(retention_rate) OVER (
                       PARTITION BY video_id, checkpoint_type ORDER BY checkpoint_value ASC
                   ) AS prev_rate
            FROM video_retention_curves
        )
        SELECT COUNT(*) AS cnt
        FROM ordered
        WHERE prev_rate IS NOT NULL AND retention_rate > prev_rate + 1e-9
        """
    ).fetchone()["cnt"]
    checks["retention_curves_monotonic"] = int(bad_ret) == 0
    details["retention_monotonic_violations"] = int(bad_ret)

    # 8. original_uploads in creator_daily_metrics match platform_videos counts
    bad_up = conn.execute(
        """
        WITH v AS (
            SELECT creator_id, published_date AS d,
                   COUNT(*) AS tot_up,
                   SUM(is_original) AS orig_up
            FROM platform_videos
            GROUP BY creator_id, published_date
        )
        SELECT COUNT(*) AS cnt
        FROM creator_daily_metrics c
        LEFT JOIN v ON v.creator_id = c.creator_id AND v.d = c.metric_date
        WHERE c.total_uploads != COALESCE(v.tot_up, 0)
           OR c.original_uploads != COALESCE(v.orig_up, 0)
        """
    ).fetchone()["cnt"]
    checks["upload_counts_match_videos"] = int(bad_up) == 0
    details["upload_count_mismatches"] = int(bad_up)

    return ReconciliationReport(ok=all(checks.values()), checks=checks, details=details)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed the CreatorOps simulated video platform SQLite tables (M7)."
    )
    parser.add_argument("--db", type=Path, default=None, help="Path to SQLite database file.")
    parser.add_argument("--reset", action="store_true", help="Clear and regenerate platform tables.")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--creators", type=int, default=DEFAULT_CREATOR_COUNT)
    parser.add_argument("--videos", type=int, default=DEFAULT_VIDEO_COUNT)
    parser.add_argument("--days", type=int, default=DEFAULT_WINDOW_DAYS)
    parser.add_argument("--anchor-date", type=str, default=DEFAULT_ANCHOR_DATE.isoformat())
    parser.add_argument("--verify", action="store_true", help="Run reconciliation checks after seeding.")
    args = parser.parse_args()

    db_path = args.db or get_settings().resolved_sqlite_path()
    conn = open_db(db_path)
    try:
        res = seed_platform_data(
            conn,
            reset=args.reset,
            random_seed=args.seed,
            anchor_date=date.fromisoformat(args.anchor_date),
            window_days=args.days,
            creator_count=args.creators,
            video_count=args.videos,
        )
        payload: dict[str, Any] = {"db_path": str(db_path), "seed": res.to_dict()}
        if args.verify:
            payload["reconciliation"] = verify_reconciliation(conn).to_dict()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
