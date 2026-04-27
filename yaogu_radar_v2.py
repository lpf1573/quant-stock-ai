"""
yaogu_radar_v2.py

妖股雷达版本 v2

用途：
1. 读取 output/a_share_labeled_dataset_with_auto_manual_label.csv
2. 计算短线情绪 / 连续放量 / 突破结构 / 主力行为增强评分
3. 输出强势候选池：output/yaogu_radar_v2_signals.csv

运行：
    python3 yaogu_radar_v2.py

注意：
    这是候选池工具，不是买入指令。
"""

import os
import numpy as np
import pandas as pd


INPUT_PATH = "output/a_share_labeled_dataset_with_auto_manual_label.csv"
OUTPUT_PATH = "output/yaogu_radar_v2_signals.csv"

MIN_TOTAL_SCORE = 60
MIN_RAINBOW_SCORE = 60
MIN_MAIN_FORCE_SCORE = 20


def safe_div(a, b):
    if b == 0 or pd.isna(b):
        return np.nan
    return a / b


def add_yaogu_features(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("date").copy()

    group["high_10d"] = group["high"].rolling(10).max()
    group["high_20d"] = group["high"].rolling(20).max()
    group["low_10d"] = group["low"].rolling(10).min()

    group["volume_ratio_3d"] = group["volume"] / group["volume"].rolling(3).mean()
    group["volume_ratio_5d"] = group["volume"] / group["volume"].rolling(5).mean()
    group["volume_ratio_20d"] = group["volume"] / group["volume"].rolling(20).mean()

    group["pct_change_3d"] = group["close"].pct_change(3) * 100
    group["pct_change_5d"] = group["close"].pct_change(5) * 100
    group["pct_change_10d"] = group["close"].pct_change(10) * 100

    group["is_big_up"] = (group["pct_change"] >= 5).astype(int)
    group["is_limit_like"] = (group["pct_change"] >= 9.5).astype(int)

    group["big_up_count_5d"] = group["is_big_up"].rolling(5).sum()
    group["limit_like_count_10d"] = group["is_limit_like"].rolling(10).sum()

    group["break_10d_high"] = (group["close"] >= group["high_10d"].shift(1) * 0.99).astype(int)
    group["break_20d_high"] = (group["close"] >= group["high_20d"].shift(1) * 0.99).astype(int)

    group["close_position_10d"] = (
        (group["close"] - group["low_10d"]) /
        (group["high_10d"] - group["low_10d"])
    )

    group["upper_shadow"] = group["high"] - group[["open", "close"]].max(axis=1)
    group["lower_shadow"] = group[["open", "close"]].min(axis=1) - group["low"]
    group["real_body"] = (group["close"] - group["open"]).abs()

    group["upper_shadow_ratio"] = group["upper_shadow"] / group["open"]
    group["lower_shadow_ratio"] = group["lower_shadow"] / group["open"]
    group["real_body_ratio"] = group["real_body"] / group["open"]

    return group


def score_row(row: pd.Series) -> pd.Series:
    score = 0
    reasons = []

    rainbow_score = row.get("rainbow_score", 0)
    main_force_score = row.get("main_force_score", 0)
    pct_change = row.get("pct_change", 0)
    turnover = row.get("turnover", 0)
    volume_ratio_20d = row.get("volume_ratio_20d", 0)
    pct_change_5d = row.get("pct_change_5d", 0)
    pct_change_10d = row.get("pct_change_10d", 0)
    close_position_10d = row.get("close_position_10d", 0)
    upper_shadow_ratio = row.get("upper_shadow_ratio", 0)
    lower_shadow_ratio = row.get("lower_shadow_ratio", 0)
    big_up_count_5d = row.get("big_up_count_5d", 0)
    limit_like_count_10d = row.get("limit_like_count_10d", 0)
    break_10d_high = row.get("break_10d_high", 0)
    break_20d_high = row.get("break_20d_high", 0)

    for name in [
        "rainbow_score", "main_force_score", "pct_change", "turnover",
        "volume_ratio_20d", "pct_change_5d", "pct_change_10d",
        "close_position_10d", "upper_shadow_ratio", "lower_shadow_ratio",
        "big_up_count_5d", "limit_like_count_10d",
    ]:
        if pd.isna(locals().get(name, 0)):
            locals()[name] = 0

    # 1. 趋势结构
    if rainbow_score >= 80:
        score += 20
        reasons.append("彩虹趋势强")
    elif rainbow_score >= 60:
        score += 10
        reasons.append("彩虹趋势中等")

    # 2. 主力行为基础分
    if main_force_score >= 80:
        score += 20
        reasons.append("主力行为强")
    elif main_force_score >= 60:
        score += 15
        reasons.append("主力行为活跃")
    elif main_force_score >= 20:
        score += 5
        reasons.append("主力行为初现")

    # 3. 放量
    if volume_ratio_20d >= 3:
        score += 20
        reasons.append("明显放量")
    elif volume_ratio_20d >= 2:
        score += 15
        reasons.append("放量")
    elif volume_ratio_20d >= 1.5:
        score += 8
        reasons.append("温和放量")

    # 4. 突破结构
    if break_20d_high == 1:
        score += 20
        reasons.append("突破20日高点")
    elif break_10d_high == 1:
        score += 12
        reasons.append("突破10日高点")

    # 5. 短线情绪
    if pct_change >= 9.5:
        score += 18
        reasons.append("接近涨停")
    elif pct_change >= 5:
        score += 12
        reasons.append("大阳线")

    if big_up_count_5d >= 2:
        score += 10
        reasons.append("5日内多次大涨")

    if limit_like_count_10d >= 1:
        score += 10
        reasons.append("10日内出现涨停特征")

    # 6. 位置
    if close_position_10d >= 0.8:
        score += 10
        reasons.append("收盘接近10日高位")

    # 7. 风险扣分
    risk_score = 0

    if upper_shadow_ratio >= 0.06:
        risk_score += 15
        reasons.append("上影线过长")

    if pct_change_5d >= 25:
        risk_score += 15
        reasons.append("5日涨幅过大")

    if pct_change_10d >= 45:
        risk_score += 20
        reasons.append("10日涨幅过大")

    if turnover >= 20:
        risk_score += 12
        reasons.append("换手过高")

    if pct_change < -3:
        risk_score += 20
        reasons.append("当日明显走弱")

    total_score = max(0, min(score - risk_score, 100))

    if total_score >= 80:
        level = "S"
    elif total_score >= 70:
        level = "A"
    elif total_score >= 60:
        level = "B"
    else:
        level = "C"

    return pd.Series(
        {
            "yaogu_score": total_score,
            "risk_score": risk_score,
            "signal_level": level,
            "signal_reason": "；".join(reasons),
        }
    )


def main():
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            f"找不到输入文件：{INPUT_PATH}，请先运行 build_large_dataset_clean.py"
        )

    print("读取数据...")
    df = pd.read_csv(INPUT_PATH, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    needed_cols = ["symbol", "date", "open", "high", "low", "close", "volume", "pct_change", "turnover"]
    missing = [col for col in needed_cols if col not in df.columns]
    if missing:
        raise ValueError(f"缺少必要字段：{missing}")

    groups = []
    for symbol, group in df.groupby("symbol"):
        groups.append(add_yaogu_features(group))

    df = pd.concat(groups, ignore_index=True)

    score_df = df.apply(score_row, axis=1)
    df = pd.concat([df, score_df], axis=1)

    latest_date = df["date"].max()
    latest = df[df["date"] == latest_date].copy()

    candidates = latest[
        (latest["yaogu_score"] >= MIN_TOTAL_SCORE) &
        (latest["rainbow_score"] >= MIN_RAINBOW_SCORE) &
        (latest["main_force_score"] >= MIN_MAIN_FORCE_SCORE)
    ].copy()

    candidates = candidates.sort_values("yaogu_score", ascending=False)

    output_cols = [
        "symbol",
        "date",
        "close",
        "pct_change",
        "turnover",
        "rainbow_score",
        "main_force_score",
        "volume_ratio_20d",
        "pct_change_5d",
        "pct_change_10d",
        "break_10d_high",
        "break_20d_high",
        "big_up_count_5d",
        "limit_like_count_10d",
        "yaogu_score",
        "risk_score",
        "signal_level",
        "signal_reason",
    ]

    output_cols = [col for col in output_cols if col in candidates.columns]

    os.makedirs("output", exist_ok=True)
    candidates[output_cols].to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\n==============================")
    print("妖股雷达 v2 扫描完成")
    print("扫描日期：", latest_date)
    print("候选数量：", len(candidates))
    print(f"结果已保存：{OUTPUT_PATH}")

    if len(candidates) > 0:
        print("\nTop 候选：")
        print(candidates[output_cols].head(20))
    else:
        print("\n今天没有满足条件的强势候选。")


if __name__ == "__main__":
    main()
