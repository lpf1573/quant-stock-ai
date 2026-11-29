"""
Generate daily and monthly sector rotation tables from local A-share history.

The current data set does not include real net inflow fields, so capital flow is
represented by trading amount share and amount-share change.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from db_store import sync_csv


OUTPUT_DIR = Path("output")
MARKET_DATA_PATH = OUTPUT_DIR / "a_share_labeled_dataset_with_auto_manual_label.csv"
META_PATH = OUTPUT_DIR / "stock_meta_map.csv"

DAILY_PATH = OUTPUT_DIR / "sector_rotation_daily.csv"
MONTHLY_PATH = OUTPUT_DIR / "sector_rotation_monthly.csv"
LATEST_PATH = OUTPUT_DIR / "sector_rotation_latest.csv"

DATA_USECOLS = [
    "symbol",
    "date",
    "amount",
    "turnover",
    "pct_change",
    "rainbow_score",
    "main_force_score",
    "final_label",
]
META_USECOLS = ["symbol", "stock_name", "industry", "board", "themes"]


def normalize_symbol(value):
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(6)


def clean_text(value):
    text = str(value).strip()
    if text in {"", "nan", "None", "其他", "未知", "-"}:
        return ""
    return text


def first_theme(value):
    text = clean_text(value)
    if not text:
        return ""
    for sep in [";", "；", ",", "，", "|", "/"]:
        text = text.replace(sep, ",")
    parts = [clean_text(part) for part in text.split(",")]
    parts = [part for part in parts if part]
    return parts[0] if parts else ""


def load_history():
    if not MARKET_DATA_PATH.exists():
        raise FileNotFoundError(f"missing market data: {MARKET_DATA_PATH}")

    data = pd.read_csv(
        MARKET_DATA_PATH,
        usecols=lambda col: col in DATA_USECOLS,
        dtype={"symbol": str},
        encoding="utf-8-sig",
    )
    data["symbol"] = data["symbol"].map(normalize_symbol)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"])

    for col in ["amount", "turnover", "pct_change", "rainbow_score", "main_force_score", "final_label"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    meta = pd.read_csv(
        META_PATH,
        usecols=lambda col: col in META_USECOLS,
        dtype={"symbol": str},
        encoding="utf-8-sig",
    ) if META_PATH.exists() else pd.DataFrame(columns=META_USECOLS)

    if not meta.empty:
        meta["symbol"] = meta["symbol"].map(normalize_symbol)
        data = data.merge(meta, on="symbol", how="left")
    else:
        data["industry"] = ""
        data["board"] = ""
        data["themes"] = ""

    data["amount"] = data["amount"].fillna(0)
    data["pct_change"] = data["pct_change"].fillna(0)
    data["weighted_pct_component"] = data["pct_change"] * data["amount"]
    data["up_flag"] = data["pct_change"] > 0
    data["down_flag"] = data["pct_change"] < 0
    data["strong_flag"] = data["pct_change"] >= 3
    data["weak_flag"] = data["pct_change"] <= -3
    data["limit_like_flag"] = data["pct_change"] >= 9.5
    data["model_bull_flag"] = data.get("final_label", pd.Series(0, index=data.index)).fillna(0) > 0

    expanded = []
    dimensions = [
        ("行业", "industry", clean_text),
        ("主题", "themes", first_theme),
        ("交易板", "board", clean_text),
    ]
    base_cols = [
        "symbol",
        "date",
        "amount",
        "turnover",
        "pct_change",
        "rainbow_score",
        "main_force_score",
        "final_label",
        "weighted_pct_component",
        "up_flag",
        "down_flag",
        "strong_flag",
        "weak_flag",
        "limit_like_flag",
        "model_bull_flag",
    ]
    for sector_type, col, cleaner in dimensions:
        if col not in data.columns:
            continue
        part = data[base_cols].copy()
        part["sector_type"] = sector_type
        part["sector"] = data[col].map(cleaner).fillna("").astype(str).str.strip()
        part = part[part["sector"].str.len() > 0]
        part = part[part["sector"] != "其他"]
        if not part.empty:
            expanded.append(part)

    if not expanded:
        return pd.DataFrame(columns=base_cols + ["sector_type", "sector"])

    data = pd.concat(expanded, ignore_index=True)
    return data


def build_daily_rotation(data):
    grouped = data.groupby(["date", "sector_type", "sector"], as_index=False).agg(
        stock_count=("symbol", "nunique"),
        amount=("amount", "sum"),
        weighted_pct_component=("weighted_pct_component", "sum"),
        avg_pct=("pct_change", "mean"),
        median_pct=("pct_change", "median"),
        avg_turnover=("turnover", "mean"),
        avg_rainbow_score=("rainbow_score", "mean"),
        avg_main_force_score=("main_force_score", "mean"),
        up_count=("up_flag", "sum"),
        down_count=("down_flag", "sum"),
        strong_count=("strong_flag", "sum"),
        weak_count=("weak_flag", "sum"),
        limit_like_count=("limit_like_flag", "sum"),
        model_bull_count=("model_bull_flag", "sum"),
    )
    grouped = grouped[grouped["stock_count"] >= 3].copy()
    grouped["weighted_pct"] = np.where(
        grouped["amount"] > 0,
        grouped["weighted_pct_component"] / grouped["amount"],
        grouped["avg_pct"],
    )

    total_amount = grouped.groupby(["date", "sector_type"])["amount"].transform("sum")
    grouped["amount_share"] = np.where(total_amount > 0, grouped["amount"] / total_amount * 100, 0)
    grouped["up_ratio"] = grouped["up_count"] / grouped["stock_count"] * 100
    grouped["strong_ratio"] = grouped["strong_count"] / grouped["stock_count"] * 100
    grouped["weak_ratio"] = grouped["weak_count"] / grouped["stock_count"] * 100
    grouped["model_bull_ratio"] = grouped["model_bull_count"] / grouped["stock_count"] * 100

    grouped = grouped.sort_values(["sector", "date"]).reset_index(drop=True)
    grouped["amount_share_ma5"] = (
        grouped.groupby(["sector_type", "sector"])["amount_share"]
        .rolling(5, min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    grouped["amount_share_delta_5d"] = grouped["amount_share"] - grouped.groupby(["sector_type", "sector"])["amount_share"].shift(5)
    grouped["weighted_pct_ma5"] = (
        grouped.groupby(["sector_type", "sector"])["weighted_pct"]
        .rolling(5, min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    grouped["amount_share_delta_5d"] = grouped["amount_share_delta_5d"].fillna(0)

    grouped["rank_return"] = grouped.groupby(["date", "sector_type"])["weighted_pct"].rank(ascending=False, method="min")
    grouped["rank_amount_share"] = grouped.groupby(["date", "sector_type"])["amount_share"].rank(ascending=False, method="min")
    grouped["rank_amount_delta"] = grouped.groupby(["date", "sector_type"])["amount_share_delta_5d"].rank(ascending=False, method="min")

    grouped["return_score"] = (grouped["weighted_pct"].clip(-5, 8) + 5) / 13 * 40
    grouped["flow_score"] = grouped["amount_share"].clip(0, 20) / 20 * 25
    grouped["flow_change_score"] = (grouped["amount_share_delta_5d"].clip(-5, 5) + 5) / 10 * 15
    grouped["breadth_score"] = grouped["up_ratio"].clip(0, 100) / 100 * 10
    grouped["strong_score"] = grouped["strong_ratio"].clip(0, 60) / 60 * 10
    grouped["rotation_score"] = (
        grouped["return_score"]
        + grouped["flow_score"]
        + grouped["flow_change_score"]
        + grouped["breadth_score"]
        + grouped["strong_score"]
    ).round(2)
    grouped["rank_rotation"] = grouped.groupby(["date", "sector_type"])["rotation_score"].rank(ascending=False, method="min")
    grouped["date"] = grouped["date"].dt.strftime("%Y-%m-%d")
    grouped["month"] = grouped["date"].str.slice(0, 7)

    ordered_cols = [
        "date",
        "month",
        "sector_type",
        "sector",
        "stock_count",
        "amount",
        "amount_share",
        "amount_share_ma5",
        "amount_share_delta_5d",
        "weighted_pct",
        "weighted_pct_ma5",
        "avg_pct",
        "median_pct",
        "up_ratio",
        "strong_ratio",
        "weak_ratio",
        "limit_like_count",
        "model_bull_ratio",
        "avg_turnover",
        "avg_rainbow_score",
        "avg_main_force_score",
        "rotation_score",
        "rank_rotation",
        "rank_return",
        "rank_amount_share",
        "rank_amount_delta",
    ]
    return grouped[ordered_cols].sort_values(["date", "sector_type", "rank_rotation"])


def compound_return(series):
    values = pd.to_numeric(series, errors="coerce").fillna(0) / 100
    return (values.add(1).prod() - 1) * 100


def build_monthly_rotation(daily):
    work = daily.copy()
    monthly_return = (
        work.groupby(["month", "sector_type", "sector"])["weighted_pct"]
        .apply(compound_return)
        .reset_index(name="monthly_return_proxy")
    )
    monthly = work.groupby(["month", "sector_type", "sector"], as_index=False).agg(
        trading_days=("date", "nunique"),
        stock_count=("stock_count", "max"),
        avg_rotation_score=("rotation_score", "mean"),
        max_rotation_score=("rotation_score", "max"),
        avg_rank=("rank_rotation", "mean"),
        best_rank=("rank_rotation", "min"),
        top3_days=("rank_rotation", lambda value: int((pd.to_numeric(value, errors="coerce") <= 3).sum())),
        top5_days=("rank_rotation", lambda value: int((pd.to_numeric(value, errors="coerce") <= 5).sum())),
        avg_weighted_pct=("weighted_pct", "mean"),
        avg_amount_share=("amount_share", "mean"),
        max_amount_share=("amount_share", "max"),
        avg_amount_share_delta_5d=("amount_share_delta_5d", "mean"),
        total_amount=("amount", "sum"),
        avg_up_ratio=("up_ratio", "mean"),
        avg_strong_ratio=("strong_ratio", "mean"),
        limit_like_count=("limit_like_count", "sum"),
    )
    monthly = monthly.merge(monthly_return, on=["month", "sector_type", "sector"], how="left")
    monthly["monthly_rotation_score"] = (
        monthly["avg_rotation_score"] * 0.45
        + monthly["monthly_return_proxy"].clip(-10, 20).add(10).div(30).mul(25)
        + monthly["avg_amount_share"].clip(0, 20).div(20).mul(15)
        + monthly["top3_days"].clip(0, 10).div(10).mul(15)
    ).round(2)
    monthly["rank_month"] = monthly.groupby(["month", "sector_type"])["monthly_rotation_score"].rank(ascending=False, method="min")
    monthly["stage"] = np.select(
        [
            monthly["rank_month"] <= 3,
            (monthly["rank_month"] <= 8) & (monthly["monthly_return_proxy"] > 0),
            monthly["monthly_return_proxy"] < -5,
        ],
        ["领涨主线", "轮动活跃", "弱势退潮"],
        default="中性观察",
    )
    return monthly.sort_values(["month", "sector_type", "rank_month"])


def main():
    data = load_history()
    daily = build_daily_rotation(data)
    monthly = build_monthly_rotation(daily)
    latest_date = daily["date"].max() if not daily.empty else ""
    latest = daily[daily["date"] == latest_date].copy() if latest_date else pd.DataFrame()

    OUTPUT_DIR.mkdir(exist_ok=True)
    daily.to_csv(DAILY_PATH, index=False, encoding="utf-8-sig")
    monthly.to_csv(MONTHLY_PATH, index=False, encoding="utf-8-sig")
    latest.to_csv(LATEST_PATH, index=False, encoding="utf-8-sig")
    sync_csv(DAILY_PATH)
    sync_csv(MONTHLY_PATH)
    sync_csv(LATEST_PATH)

    print(f"daily={DAILY_PATH} rows={len(daily)}")
    print(f"monthly={MONTHLY_PATH} rows={len(monthly)}")
    print(f"latest={LATEST_PATH} date={latest_date} rows={len(latest)}")


if __name__ == "__main__":
    main()
