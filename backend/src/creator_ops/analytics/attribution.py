"""Deterministic metric decomposition: multiplicative, additive, and ratio Mix-vs-Rate (Simpson check)."""

from __future__ import annotations

import math
from typing import Any


def decompose_multiplicative(
    *,
    metric_name: str,
    factor_a_name: str,
    factor_b_name: str,
    a_prev: float,
    b_prev: float,
    a_curr: float,
    b_curr: float,
) -> dict[str, Any]:
    """
    Exact decomposition of Y = A * B change between previous and current periods:
      delta_Y = (A_curr * B_curr) - (A_prev * B_prev)
              = (A_curr - A_prev) * B_prev        [scale/volume effect of A]
              + A_prev * (B_curr - B_prev)        [efficiency/rate effect of B]
              + (A_curr - A_prev) * (B_curr - B_prev)  [interaction effect]

    Also provides symmetric 2-factor Shapley allocation (splits interaction 50/50)
    so total allocated contributions reconcile to `delta_Y` within floating-point precision.
    """
    y_prev = a_prev * b_prev
    y_curr = a_curr * b_curr
    delta_y = y_curr - y_prev
    da = a_curr - a_prev
    db = b_curr - b_prev

    effect_a = da * b_prev
    effect_b = a_prev * db
    interaction = da * db

    # Exact symmetric Shapley attribution (reconciles to delta_y with zero residual)
    shapley_a = effect_a + 0.5 * interaction
    shapley_b = effect_b + 0.5 * interaction
    reconciled_sum = effect_a + effect_b + interaction
    residual = abs(reconciled_sum - delta_y)

    def _share(part: float) -> float | None:
        if abs(delta_y) < 1e-12:
            return None
        return round(part / delta_y * 100.0, 2)

    return {
        "method": "exact_multiplicative_with_shapley",
        "formula": f"{metric_name} = {factor_a_name} × {factor_b_name}",
        "previous": {"total": round(y_prev, 6), factor_a_name: round(a_prev, 6), factor_b_name: round(b_prev, 6)},
        "current": {"total": round(y_curr, 6), factor_a_name: round(a_curr, 6), factor_b_name: round(b_curr, 6)},
        "total_delta": round(delta_y, 6),
        "total_delta_pct": round(delta_y / y_prev * 100.0, 2) if abs(y_prev) > 1e-12 else None,
        "components": [
            {
                "component": f"{factor_a_name}_effect",
                "label": f"{factor_a_name}变化贡献（基期效率口径）",
                "contribution": round(effect_a, 6),
                "shapley_contribution": round(shapley_a, 6),
                "share_of_total_delta_pct": _share(shapley_a),
            },
            {
                "component": f"{factor_b_name}_effect",
                "label": f"{factor_b_name}变化贡献（基期规模口径）",
                "contribution": round(effect_b, 6),
                "shapley_contribution": round(shapley_b, 6),
                "share_of_total_delta_pct": _share(shapley_b),
            },
            {
                "component": "interaction_effect",
                "label": "交互项影响",
                "contribution": round(interaction, 6),
                "shapley_contribution": 0.0,
                "share_of_total_delta_pct": _share(interaction),
            },
        ],
        "reconciliation_sum": round(reconciled_sum, 6),
        "reconciliation_residual": round(residual, 9),
        "reconciled": residual <= max(1e-6, abs(delta_y) * 1e-6),
    }


def decompose_additive_by_group(
    *,
    metric_name: str,
    dimension: str,
    prev_by_group: dict[str, float],
    curr_by_group: dict[str, float],
    top_n: int = 15,
) -> dict[str, Any]:
    """Exact additive contribution breakdown across dimension groups with full reconciliation."""
    all_keys = sorted(set(prev_by_group) | set(curr_by_group))
    total_prev = sum(float(prev_by_group.get(k, 0.0)) for k in all_keys)
    total_curr = sum(float(curr_by_group.get(k, 0.0)) for k in all_keys)
    total_delta = total_curr - total_prev

    items: list[dict[str, Any]] = []
    for k in all_keys:
        pv = float(prev_by_group.get(k, 0.0))
        cv = float(curr_by_group.get(k, 0.0))
        d = cv - pv
        status = (
            "new_group"
            if k not in prev_by_group
            else ("disappeared_group" if k not in curr_by_group else "continuing")
        )
        items.append(
            {
                "group": k,
                "status": status,
                "previous": round(pv, 4),
                "current": round(cv, 4),
                "delta": round(d, 4),
                "delta_pct": round(d / pv * 100.0, 2) if abs(pv) > 1e-12 else None,
                "contribution_pct_of_total_change": (
                    round(d / total_delta * 100.0, 2) if abs(total_delta) > 1e-12 else None
                ),
                "share_of_current_pct": (
                    round(cv / total_curr * 100.0, 2) if abs(total_curr) > 1e-12 else None
                ),
            }
        )

    items.sort(key=lambda x: abs(float(x["delta"])), reverse=True)
    reconciled_sum = sum(float(x["delta"]) for x in items)
    residual = abs(reconciled_sum - total_delta)

    # Check concentration / single-item outlier dominance
    outlier_dominance: dict[str, Any] | None = None
    if items and abs(total_delta) > 1e-9:
        top_item = items[0]
        share_abs = abs(float(top_item["delta"])) / abs(total_delta)
        if share_abs >= 0.5 and len(items) >= 2:
            outlier_dominance = {
                "dominant_group": top_item["group"],
                "delta": top_item["delta"],
                "share_of_total_delta_pct": round(float(top_item["delta"]) / total_delta * 100.0, 2),
                "note": f"单一分组 `{top_item['group']}` 贡献了整体变化幅度的 {share_abs * 100:.1f}%，建议检查剔除该个体后的稳健表现。",
            }

    return {
        "method": "exact_additive_contribution",
        "metric": metric_name,
        "dimension": dimension,
        "group_count": len(items),
        "total_previous": round(total_prev, 4),
        "total_current": round(total_curr, 4),
        "total_delta": round(total_delta, 4),
        "total_delta_pct": round(total_delta / total_prev * 100.0, 2) if abs(total_prev) > 1e-12 else None,
        "top_contributors": items[:top_n],
        "reconciliation_sum": round(reconciled_sum, 4),
        "reconciliation_residual": round(residual, 9),
        "reconciled": residual <= max(1e-5, abs(total_delta) * 1e-6),
        "outlier_dominance": outlier_dominance,
    }


def decompose_ratio_mix_rate(
    *,
    metric_name: str,
    dimension: str,
    prev_groups: dict[str, tuple[float, float]],
    curr_groups: dict[str, tuple[float, float]],
    multiplier: float = 1.0,
    top_n: int = 15,
) -> dict[str, Any]:
    """
    Exact Kitagawa / Bennet Mix-vs-Rate decomposition for a ratio metric R = (sum N_i / sum D_i) * M,
    explicitly separating continuing groups vs newly appearing / disappearing groups and detecting
    Simpson's Paradox (when aggregate rate moves opposite to the majority of group rates).

    Identity:
      R_curr - R_prev = sum_i [ w_curr_i * r_curr_i - w_prev_i * r_prev_i ]
      For continuing groups (present in both with D > 0):
        rate_effect_i = ((w_prev_i + w_curr_i) / 2) * (r_curr_i - r_prev_i)
        mix_effect_i  = (w_curr_i - w_prev_i) * ((r_prev_i + r_curr_i) / 2 - R_mid)
      For new groups (only in current):
        new_group_effect_i = w_curr_i * (r_curr_i - R_mid)
      For disappeared groups (only in previous):
        disappeared_group_effect_i = -w_prev_i * (r_prev_i - R_mid)
      where R_mid = (R_prev + R_curr) / 2 guarantees exact mathematical summation:
        sum(rate_effect) + sum(mix_effect) + sum(new_group_effect) + sum(disappeared_group_effect)
        == R_curr - R_prev  (since sum(w_curr) - sum(w_prev) == 0).
    """
    d_prev_tot = sum(max(0.0, float(d)) for _, d in prev_groups.values())
    n_prev_tot = sum(float(n) for n, d in prev_groups.values() if float(d) > 0)
    d_curr_tot = sum(max(0.0, float(d)) for _, d in curr_groups.values())
    n_curr_tot = sum(float(n) for n, d in curr_groups.values() if float(d) > 0)

    if d_prev_tot <= 0 or d_curr_tot <= 0:
        return {
            "method": "kitagawa_bennet_mix_rate",
            "metric": metric_name,
            "dimension": dimension,
            "reconciled": False,
            "error": "基期或当期总分母为 0，无法执行比率指标的结构/效率分解。",
        }

    r_prev = (n_prev_tot / d_prev_tot) * multiplier
    r_curr = (n_curr_tot / d_curr_tot) * multiplier
    total_delta = r_curr - r_prev
    r_mid = 0.5 * (r_prev + r_curr)

    all_keys = sorted(set(prev_groups) | set(curr_groups))
    rate_total = 0.0
    mix_total = 0.0
    new_total = 0.0
    disappeared_total = 0.0
    group_rows: list[dict[str, Any]] = []

    continuing_same_dir = 0
    continuing_opp_dir = 0
    continuing_count = 0

    for k in all_keys:
        pn, pd = prev_groups.get(k, (0.0, 0.0))
        cn, cd = curr_groups.get(k, (0.0, 0.0))
        has_prev = pd > 0
        has_curr = cd > 0
        if not has_prev and not has_curr:
            continue

        w_prev = pd / d_prev_tot if has_prev else 0.0
        w_curr = cd / d_curr_tot if has_curr else 0.0
        r_p = (pn / pd) * multiplier if has_prev else None
        r_c = (cn / cd) * multiplier if has_curr else None

        if has_prev and has_curr and r_p is not None and r_c is not None:
            status = "continuing"
            rate_eff = 0.5 * (w_prev + w_curr) * (r_c - r_p)
            mix_eff = (w_curr - w_prev) * (0.5 * (r_p + r_c) - r_mid)
            entry_eff = 0.0
            rate_total += rate_eff
            mix_total += mix_eff
            continuing_count += 1
            if abs(total_delta) > 1e-12 and abs(r_c - r_p) > 1e-12:
                if (r_c - r_p) * total_delta > 0:
                    continuing_same_dir += 1
                else:
                    continuing_opp_dir += 1
        elif has_curr and r_c is not None:
            status = "new_group"
            rate_eff = 0.0
            mix_eff = 0.0
            entry_eff = w_curr * (r_c - r_mid)
            new_total += entry_eff
        else:
            assert r_p is not None
            status = "disappeared_group"
            rate_eff = 0.0
            mix_eff = 0.0
            entry_eff = -w_prev * (r_p - r_mid)
            disappeared_total += entry_eff

        net_eff = rate_eff + mix_eff + entry_eff
        group_rows.append(
            {
                "group": k,
                "status": status,
                "prev_weight_pct": round(w_prev * 100.0, 2),
                "curr_weight_pct": round(w_curr * 100.0, 2),
                "weight_delta_pp": round((w_curr - w_prev) * 100.0, 2),
                "prev_rate": round(r_p, 6) if r_p is not None else None,
                "curr_rate": round(r_c, 6) if r_c is not None else None,
                "rate_delta": round(r_c - r_p, 6) if (r_p is not None and r_c is not None) else None,
                "rate_effect": round(rate_eff, 6),
                "mix_effect": round(mix_eff, 6),
                "entry_exit_effect": round(entry_eff, 6),
                "net_effect": round(net_eff, 6),
            }
        )

    group_rows.sort(key=lambda x: abs(float(x["net_effect"])), reverse=True)
    reconciled_sum = rate_total + mix_total + new_total + disappeared_total
    residual = abs(reconciled_sum - total_delta)

    # Structural shift / Simpson's paradox detector
    mix_plus_turnover = mix_total + new_total + disappeared_total
    structural_dominated = abs(mix_plus_turnover) > abs(rate_total) and abs(total_delta) > 1e-9
    simpson_paradox = bool(
        continuing_count >= 2
        and abs(total_delta) > 1e-9
        and (
            (rate_total * total_delta < 0 and mix_plus_turnover * total_delta > 0)
            or (continuing_opp_dir > continuing_same_dir and mix_plus_turnover * total_delta > 0)
        )
    )

    structural_flags: list[str] = []
    if simpson_paradox:
        structural_flags.append("simpson_paradox_detected")
    if structural_dominated:
        structural_flags.append("mix_shift_dominated")
    elif abs(rate_total) >= abs(mix_plus_turnover) and abs(total_delta) > 1e-9:
        structural_flags.append("within_group_rate_dominated")
    if abs(new_total) + abs(disappeared_total) > abs(total_delta) * 0.3 and abs(total_delta) > 1e-9:
        structural_flags.append("group_turnover_material")

    return {
        "method": "kitagawa_bennet_mix_rate",
        "metric": metric_name,
        "dimension": dimension,
        "multiplier": multiplier,
        "previous_rate": round(r_prev, 6),
        "current_rate": round(r_curr, 6),
        "total_delta": round(total_delta, 6),
        "total_delta_pct": round(total_delta / r_prev * 100.0, 2) if abs(r_prev) > 1e-12 else None,
        "components": {
            "within_group_rate_effect": round(rate_total, 6),
            "mix_weight_shift_effect": round(mix_total, 6),
            "new_groups_effect": round(new_total, 6),
            "disappeared_groups_effect": round(disappeared_total, 6),
        },
        "reconciliation_sum": round(reconciled_sum, 6),
        "reconciliation_residual": round(residual, 9),
        "reconciled": residual <= max(1e-5, abs(total_delta) * 1e-5 + 1e-6),
        "simpson_paradox_detected": simpson_paradox,
        "structural_flags": structural_flags,
        "top_groups": group_rows[:top_n],
        "group_count": len(group_rows),
    }


def compute_pearson_spearman(xs: list[float], ys: list[float]) -> dict[str, Any]:
    """Zero-scipy deterministic Pearson & Spearman rank correlation with sample guard."""
    pairs = [
        (float(x), float(y))
        for x, y in zip(xs, ys, strict=False)
        if x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    n = len(pairs)
    if n < 3:
        return {
            "sample_size": n,
            "pearson_r": None,
            "spearman_rho": None,
            "strength": "insufficient_sample",
            "note": f"有效配对样本仅 {n} 条（需至少 3 条），不计算相关性。",
        }

    def _pearson(a: list[float], b: list[float]) -> float | None:
        ma = sum(a) / len(a)
        mb = sum(b) / len(b)
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
        da = math.sqrt(sum((x - ma) ** 2 for x in a))
        db = math.sqrt(sum((y - mb) ** 2 for y in b))
        if da <= 1e-12 or db <= 1e-12:
            return None
        return max(-1.0, min(1.0, num / (da * db)))

    def _ranks(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda t: t[1])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(indexed):
            j = i
            while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_r = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_r
            i = j + 1
        return ranks

    xa = [p[0] for p in pairs]
    ya = [p[1] for p in pairs]
    pr = _pearson(xa, ya)
    sr = _pearson(_ranks(xa), _ranks(ya))
    ref = sr if sr is not None else pr
    if ref is None:
        strength = "constant_series"
    elif abs(ref) >= 0.7:
        strength = "strong"
    elif abs(ref) >= 0.4:
        strength = "moderate"
    elif abs(ref) >= 0.2:
        strength = "weak"
    else:
        strength = "negligible"

    return {
        "sample_size": n,
        "pearson_r": round(pr, 4) if pr is not None else None,
        "spearman_rho": round(sr, 4) if sr is not None else None,
        "direction": ("positive" if (ref or 0) > 0 else "negative") if ref is not None else "none",
        "strength": strength,
        "caveat": "相关系数仅反映统计共变关系，不能直接推导因果关系。",
    }
