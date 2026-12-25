"""Robust deterministic anomaly detection (IQR, MAD, moving average, peer quantiles)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_robust_stats(values: list[float]) -> dict[str, float | int | None]:
    """Return median, mean, IQR, MAD, and quantiles safely handling small/empty samples."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {
            "sample_size": 0,
            "mean": None,
            "median": None,
            "p25": None,
            "p75": None,
            "iqr": None,
            "mad": None,
            "min": None,
            "max": None,
        }
    arr = np.asarray(clean, dtype=np.float64)
    p25, med, p75 = np.percentile(arr, [25.0, 50.0, 75.0])
    iqr = float(p75 - p25)
    mad = float(np.median(np.abs(arr - med)))
    return {
        "sample_size": n,
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(med), 6),
        "p25": round(float(p25), 6),
        "p75": round(float(p75), 6),
        "iqr": round(iqr, 6),
        "mad": round(mad, 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def percentile_rank(value: float, baseline: list[float]) -> float | None:
    """Compute historical percentile rank in [0, 100]."""
    clean = [float(v) for v in baseline if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    below = sum(1 for x in clean if x < value)
    equal = sum(1 for x in clean if x == value)
    return round((below + 0.5 * equal) / len(clean) * 100.0, 2)


def detect_series_anomalies(
    points: list[dict[str, Any]],
    *,
    label_key: str,
    value_key: str,
    method: str = "mad",
    min_samples: int = 5,
    mad_threshold: float = 3.0,
    iqr_factor: float = 1.5,
    moving_window: int = 5,
) -> dict[str, Any]:
    """
    Detect statistically defensible anomalies with strict minimum-sample protection.
    Never claims significant anomalies when sample size is below `min_samples`.
    """
    valid_points = [
        p
        for p in points
        if p.get(value_key) is not None and math.isfinite(float(p[value_key]))
    ]
    n = len(valid_points)
    if n == 0:
        return {
            "status": "data_missing",
            "method": method,
            "sample_size": 0,
            "min_required_samples": min_samples,
            "stats": compute_robust_stats([]),
            "anomalies": [],
            "moving_average": [],
            "note": "目标指标无有效数值，无法执行异常检测。",
        }

    vals = [float(p[value_key]) for p in valid_points]
    stats = compute_robust_stats(vals)

    # Trailing moving average for contextual trend smoothing
    ma_series: list[dict[str, Any]] = []
    win = max(2, min(moving_window, n))
    for i, pt in enumerate(valid_points):
        slice_vals = vals[max(0, i - win + 1) : i + 1]
        ma_series.append(
            {
                "label": pt.get(label_key),
                "value": round(vals[i], 6),
                "moving_avg": round(sum(slice_vals) / len(slice_vals), 6),
            }
        )

    if n < min_samples:
        return {
            "status": "insufficient_sample",
            "method": method,
            "sample_size": n,
            "min_required_samples": min_samples,
            "stats": stats,
            "anomalies": [],
            "moving_average": ma_series,
            "note": f"有效样本量仅 {n} 条（低于最小稳健检测门槛 {min_samples} 条），不输出显著异常判定。",
        }

    med = float(stats["median"] or 0.0)
    mad = float(stats["mad"] or 0.0)
    iqr = float(stats["iqr"] or 0.0)
    p25 = float(stats["p25"] or 0.0)
    p75 = float(stats["p75"] or 0.0)

    anomalies: list[dict[str, Any]] = []
    effective_method = method

    # Fallback gracefully when MAD == 0 (heavy ties) to IQR, or if IQR == 0, to exact median deviation check
    if effective_method == "mad" and mad == 0.0:
        effective_method = "iqr" if iqr > 0.0 else "zero_dispersion"
    if effective_method == "iqr" and iqr == 0.0:
        effective_method = "zero_dispersion"

    if effective_method == "mad":
        sigma = 1.4826 * mad
        for pt, val in zip(valid_points, vals, strict=True):
            z = (val - med) / sigma
            if abs(z) >= mad_threshold:
                anomalies.append(
                    {
                        "label": pt.get(label_key),
                        "value": round(val, 6),
                        "baseline_median": round(med, 6),
                        "modified_z_score": round(z, 3),
                        "direction": "spike_high" if z > 0 else "drop_low",
                        "percentile": percentile_rank(val, vals),
                    }
                )
    elif effective_method == "iqr":
        low_fence = p25 - iqr_factor * iqr
        high_fence = p75 + iqr_factor * iqr
        for pt, val in zip(valid_points, vals, strict=True):
            if val < low_fence or val > high_fence:
                anomalies.append(
                    {
                        "label": pt.get(label_key),
                        "value": round(val, 6),
                        "baseline_median": round(med, 6),
                        "low_fence": round(low_fence, 6),
                        "high_fence": round(high_fence, 6),
                        "direction": "spike_high" if val > high_fence else "drop_low",
                        "percentile": percentile_rank(val, vals),
                    }
                )
    else:
        # >50% identical values: flag non-median deviations only when nonzero
        for pt, val in zip(valid_points, vals, strict=True):
            if abs(val - med) > 1e-9:
                anomalies.append(
                    {
                        "label": pt.get(label_key),
                        "value": round(val, 6),
                        "baseline_median": round(med, 6),
                        "direction": "spike_high" if val > med else "drop_low",
                        "percentile": percentile_rank(val, vals),
                    }
                )

    status = "anomaly_detected" if anomalies else "normal_fluctuation"
    return {
        "status": status,
        "method": effective_method,
        "sample_size": n,
        "min_required_samples": min_samples,
        "stats": stats,
        "anomalies": sorted(anomalies, key=lambda x: abs(float(x["value"]) - med), reverse=True),
        "moving_average": ma_series,
        "note": (
            f"使用 {effective_method.upper()} 稳健方法在 {n} 个样本中检出 {len(anomalies)} 个异常点。"
            if anomalies
            else f"在 {n} 个样本中未检出超出稳健阈值的显著异常，属于正常波动范围。"
        ),
    }
