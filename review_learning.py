from __future__ import annotations

import pandas as pd


def eligible_review_archive_dates(
    archive_dates,
    reviewed_dates=None,
    current_trading_day=None,
):
    """Return archive dates that are not reviewed or the current trading day."""
    reviewed = {str(value) for value in (reviewed_dates or [])}
    current = None if current_trading_day is None else str(current_trading_day)
    eligible = {
        str(value)
        for value in archive_dates
        if str(value) not in reviewed and str(value) != current
    }
    return sorted(eligible)


RULE_DIMENSIONS = (
    "执行等级",
    "next_day_risk_level",
    "执行过滤原因",
    "yaogu_v3_level",
    "yaogu_v3_action",
    "龙头类型",
    "signal_status",
    "model_score_bucket",
    "industry",
)

RULE_WEIGHTS = {
    "执行等级": 1.2,
    "next_day_risk_level": 1.1,
    "执行过滤原因": 0.9,
    "yaogu_v3_level": 0.5,
    "yaogu_v3_action": 0.5,
    "龙头类型": 1.0,
    "signal_status": 1.0,
    "model_score_bucket": 1.0,
    "industry": 1.0,
}


def _normalize_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    text = series.astype(str).str.lower()
    return text.isin(["true", "1", "1.0", "yes", "y"])


def filter_review_history_for_learning(history: pd.DataFrame) -> pd.DataFrame:
    """Keep rows that represent the default/actionable recommendation surface."""
    if history is None or history.empty:
        return pd.DataFrame() if history is None else history.copy()

    work = history.copy()
    if "included_in_default" in work.columns:
        included = _normalize_bool_series(work["included_in_default"])
        if included.any():
            return work[included].copy().reset_index(drop=True)

    if "执行等级" in work.columns:
        actionable = work["执行等级"].fillna("").astype(str).isin(["可交易", "观察"])
        if actionable.any():
            return work[actionable].copy().reset_index(drop=True)

    return work.reset_index(drop=True)


def _rule_level(
    hit_rate: float,
    avg_return: float,
    big_loss_rate: float,
    sample_count: int,
    min_samples: int,
) -> str:
    if sample_count < min_samples:
        return "样本不足"
    if hit_rate < 35 or (hit_rate < 45 and avg_return < 0 and big_loss_rate >= 35):
        return "回避"
    if hit_rate < 45:
        return "弱"
    if hit_rate < 50:
        return "中"
    return "强"


def _rule_adjustment(
    hit_rate: float,
    avg_return: float,
    big_loss_rate: float,
    sample_count: int,
    min_samples: int,
) -> float:
    if sample_count < min_samples:
        return 0.0
    raw = (hit_rate - 45.0) * 0.28 + avg_return * 0.8 - (big_loss_rate - 18.0) * 0.08
    return float(max(min(raw, 12.0), -12.0))


def build_winrate_rule_stats(history: pd.DataFrame, min_samples: int = 10) -> pd.DataFrame:
    if history is None or history.empty or "next_return_pct" not in history.columns:
        return pd.DataFrame(
            columns=[
                "dimension",
                "value",
                "sample_count",
                "hit_rate",
                "avg_return",
                "big_loss_rate",
                "confidence",
                "winrate_adjustment",
                "rule_level",
            ]
        )

    work = history.copy()
    work["next_return_pct"] = pd.to_numeric(work["next_return_pct"], errors="coerce")
    work = work.dropna(subset=["next_return_pct"])
    if work.empty:
        return pd.DataFrame()
    if "hit" in work.columns:
        work["hit"] = _normalize_bool_series(work["hit"])
    else:
        work["hit"] = work["next_return_pct"] > 0
    work["big_loss"] = work["next_return_pct"] <= -5

    rows = []
    for dimension in RULE_DIMENSIONS:
        if dimension not in work.columns:
            continue
        values = work[dimension].fillna("未知").astype(str)
        for value, group in work.groupby(values, dropna=False):
            sample_count = int(len(group))
            hit_rate = float(group["hit"].mean() * 100)
            avg_return = float(group["next_return_pct"].mean())
            big_loss_rate = float(group["big_loss"].mean() * 100)
            rows.append(
                {
                    "dimension": dimension,
                    "value": str(value),
                    "sample_count": sample_count,
                    "hit_rate": hit_rate,
                    "avg_return": avg_return,
                    "big_loss_rate": big_loss_rate,
                    "confidence": float(min(sample_count / min_samples, 1.0)),
                    "winrate_adjustment": _rule_adjustment(
                        hit_rate,
                        avg_return,
                        big_loss_rate,
                        sample_count,
                        min_samples,
                    ),
                    "rule_level": _rule_level(
                        hit_rate,
                        avg_return,
                        big_loss_rate,
                        sample_count,
                        min_samples,
                    ),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["winrate_adjustment", "sample_count"],
        ascending=[False, False],
    ).reset_index(drop=True)


def _empty_scored_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    out = candidates.copy()
    out["review_winrate_score"] = 0.0
    out["review_winrate_level"] = "中"
    out["review_rule_sample_count"] = 0
    out["review_rule_reason"] = "暂无复盘胜率规则"
    return out


def _candidate_level(score: float, has_avoid_rule: bool) -> str:
    if has_avoid_rule:
        return "回避"
    if score >= 4:
        return "强"
    if score <= -4:
        return "弱"
    return "中"


def score_candidates_with_winrate(
    candidates: pd.DataFrame,
    rule_stats: pd.DataFrame,
    min_samples: int = 10,
) -> pd.DataFrame:
    if candidates is None or candidates.empty:
        return _empty_scored_candidates(pd.DataFrame())
    if rule_stats is None or rule_stats.empty:
        return _empty_scored_candidates(candidates)

    lookup = {
        (str(row["dimension"]), str(row["value"])): row
        for _, row in rule_stats.iterrows()
    }

    rows = []
    for _, row in candidates.iterrows():
        weighted_score = 0.0
        matched_weight = 0.0
        sample_count = 0
        reasons = []
        avoid_reasons = []
        has_avoid_rule = False
        low_sample_matches = []

        for dimension in RULE_DIMENSIONS:
            if dimension not in row.index:
                continue
            value = str(row.get(dimension, "未知"))
            rule = lookup.get((dimension, value))
            if rule is None:
                continue

            rule_samples = int(rule.get("sample_count", 0))
            sample_count = max(sample_count, rule_samples)
            level = str(rule.get("rule_level", "中"))
            hit_rate = float(rule.get("hit_rate", 0.0))
            big_loss_rate = float(rule.get("big_loss_rate", 0.0))
            adjustment = float(rule.get("winrate_adjustment", 0.0))

            if rule_samples < min_samples:
                low_sample_matches.append(f"{dimension}={value}样本{rule_samples}")
                continue

            reason_text = f"{dimension}={value} 命中{hit_rate:.1f}% 大亏{big_loss_rate:.1f}% 样本{rule_samples} {level}"
            weight = float(RULE_WEIGHTS.get(dimension, 1.0))
            weighted_score += adjustment * weight
            matched_weight += weight
            reasons.append(reason_text)
            if level == "回避":
                has_avoid_rule = True
                avoid_reasons.append(reason_text)

        score = weighted_score / matched_weight if matched_weight else 0.0
        bounded_score = float(max(min(score, 15.0), -15.0))
        ordered_reasons = avoid_reasons + [text for text in reasons if text not in avoid_reasons]
        if ordered_reasons:
            reason = "；".join(ordered_reasons[:3])
        elif low_sample_matches:
            reason = "样本不足：" + "；".join(low_sample_matches[:3])
        else:
            reason = "未匹配复盘胜率规则"

        out_row = row.copy()
        out_row["review_winrate_score"] = bounded_score
        out_row["review_winrate_level"] = _candidate_level(bounded_score, has_avoid_rule)
        out_row["review_rule_sample_count"] = int(sample_count)
        out_row["review_rule_reason"] = reason
        rows.append(out_row)

    return pd.DataFrame(rows).reset_index(drop=True)


def apply_winrate_default_filter(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove avoid-level candidates unless that would empty the default list."""
    if candidates is None or candidates.empty or "review_winrate_level" not in candidates.columns:
        empty = pd.DataFrame() if candidates is None else candidates.iloc[0:0].copy()
        return candidates, empty

    avoid_mask = candidates["review_winrate_level"].astype(str) == "回避"
    avoided = candidates[avoid_mask].copy()
    filtered = candidates[~avoid_mask].copy()
    if filtered.empty:
        return candidates.copy(), candidates.iloc[0:0].copy()
    return filtered, avoided
