"""
global_risk_appetite.py

Daily global risk appetite snapshot.

Inputs:
- Nasdaq Composite
- S&P 500
- Russell 2000
- NYSE American Composite (XAX)
- Hang Seng Tech
- A-share proxy

Outputs:
- output/global_risk_appetite.csv
- output/global_risk_appetite_summary.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from db_store import sync_csv


OUTPUT_DIR = Path("output")
GLOBAL_RISK_CSV_PATH = OUTPUT_DIR / "global_risk_appetite.csv"
GLOBAL_RISK_JSON_PATH = OUTPUT_DIR / "global_risk_appetite_summary.json"

GLOBAL_RISK_ASSETS = [
    {"ticker": "^IXIC", "name": "纳斯达克", "region": "美国成长", "weight": 0.22},
    {"ticker": "^GSPC", "name": "标普500", "region": "美国宽基", "weight": 0.20},
    {"ticker": "^RUT", "name": "罗素2000", "region": "美国小盘", "weight": 0.16},
    {"ticker": "^XAX", "name": "XAX", "region": "美国高beta", "weight": 0.12},
    {"ticker": "^HSTECH", "aliases": ["3033.HK", "3067.HK"], "name": "恒生科技", "region": "港股成长", "weight": 0.15},
    {"ticker": "000001.SS", "aliases": ["510300.SS"], "name": "A股", "region": "中国A股", "weight": 0.15},
]


def _download_prices(tickers: list[str], period: str = "10d") -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("缺少 yfinance，请先运行：pip install yfinance") from exc

    data = yf.download(
        tickers,
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )

    rows = []
    for ticker in tickers:
        try:
            if len(tickers) == 1:
                one = data.copy()
            else:
                one = data[ticker].copy()
        except Exception:
            continue

        if one.empty or "Close" not in one.columns:
            continue

        one = one.dropna(subset=["Close"])
        if len(one) < 2:
            continue

        latest = one.iloc[-1]
        prev = one.iloc[-2]
        close = float(latest["Close"])
        prev_close = float(prev["Close"])
        pct_change = (close / prev_close - 1) * 100 if prev_close else np.nan

        five_day_pct = np.nan
        if len(one) >= 6:
            close_5d = float(one.iloc[-6]["Close"])
            if close_5d:
                five_day_pct = (close / close_5d - 1) * 100

        rows.append(
            {
                "ticker": ticker,
                "date": one.index[-1].strftime("%Y-%m-%d"),
                "close": close,
                "pct_change": pct_change,
                "pct_5d": five_day_pct,
                "volume": float(latest.get("Volume", 0)),
            }
        )

    return pd.DataFrame(rows)


def _score_pct(pct: float, width: float = 2.5) -> float:
    if pd.isna(pct):
        return 50.0
    return float(np.clip(50 + pct / width * 50, 0, 100))


def build_global_risk_score(price_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if price_df is None or price_df.empty:
        return pd.DataFrame(), {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "score": 0,
            "stage": "无数据",
            "advice": "未生成全球风险偏好数据。",
            "sample_count": 0,
            "missing": [item["name"] for item in GLOBAL_RISK_ASSETS],
        }

    selected_rows = []
    for asset in GLOBAL_RISK_ASSETS:
        candidates = [asset["ticker"], *asset.get("aliases", [])]
        matched = None
        for ticker in candidates:
            rows = price_df[price_df["ticker"] == ticker]
            rows = rows[rows["close"].notna()] if "close" in rows.columns else rows
            if not rows.empty:
                matched = rows.iloc[0].to_dict()
                break

        row = {
            "name": asset["name"],
            "region": asset["region"],
            "weight": asset["weight"],
            "target_ticker": asset["ticker"],
            "ticker": matched.get("ticker") if matched else asset["ticker"],
            "date": matched.get("date") if matched else np.nan,
            "close": matched.get("close") if matched else np.nan,
            "pct_change": matched.get("pct_change") if matched else np.nan,
            "pct_5d": matched.get("pct_5d") if matched else np.nan,
            "volume": matched.get("volume") if matched else np.nan,
        }
        selected_rows.append(row)

    df = pd.DataFrame(selected_rows)
    for col in ["close", "pct_change", "pct_5d", "volume", "weight"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["daily_score"] = df["pct_change"].apply(lambda x: _score_pct(x, 2.5))
    df["momentum_score"] = df["pct_5d"].apply(lambda x: _score_pct(x, 6.0))
    df["asset_score"] = (df["daily_score"] * 0.70 + df["momentum_score"] * 0.30).round(2)
    df["status"] = np.select(
        [
            df["asset_score"] >= 70,
            df["asset_score"] <= 35,
            df["pct_change"].isna(),
        ],
        ["风险偏好上升", "风险释放", "缺失"],
        default="中性",
    )

    valid = df["pct_change"].notna()
    valid_df = df[valid].copy()
    if valid_df.empty:
        return df, {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "score": 0,
            "stage": "无数据",
            "advice": "六个指数均未抓到有效行情。",
            "sample_count": 0,
            "missing": df["name"].tolist(),
        }

    weight_sum = float(valid_df["weight"].sum())
    weighted_score = float((valid_df["asset_score"] * valid_df["weight"]).sum() / weight_sum)
    positive_ratio = float((valid_df["pct_change"] > 0).mean() * 100)

    ticker_score = valid_df.set_index("ticker")["asset_score"].to_dict()
    qqq_proxy = ticker_score.get("^IXIC", 50)
    spy_proxy = ticker_score.get("^GSPC", 50)
    small_proxy = ticker_score.get("^RUT", 50)
    china_growth_proxy = np.nanmean([
        ticker_score.get("^HSTECH", np.nan),
        ticker_score.get("000001.SS", np.nan),
    ])
    if pd.isna(china_growth_proxy):
        china_growth_proxy = 50

    growth_spread = qqq_proxy - spy_proxy
    small_spread = small_proxy - spy_proxy
    china_bonus = (china_growth_proxy - 50) * 0.10

    score = (
        weighted_score * 0.72
        + positive_ratio * 0.16
        + np.clip(50 + growth_spread, 0, 100) * 0.06
        + np.clip(50 + small_spread, 0, 100) * 0.04
        + np.clip(50 + china_bonus, 0, 100) * 0.02
    )
    score = round(float(np.clip(score, 0, 100)), 2)

    if score >= 75 and positive_ratio >= 70:
        stage = "全球风险偏好强"
        advice = "海外和中国成长资产共振偏强，可提高进攻观察权重，但避免追一致高潮。"
    elif score >= 60:
        stage = "风险偏好回升"
        advice = "外部环境偏暖，优先关注A股主线是否同步扩散。"
    elif score <= 35:
        stage = "全球风险释放"
        advice = "全球主要风险资产偏弱，降低仓位预期，等待A股自身情绪确认。"
    elif score <= 45:
        stage = "风险偏好偏弱"
        advice = "外部环境拖累，候选需要更严格的风险过滤。"
    else:
        stage = "风险偏好中性"
        advice = "全球方向不够一致，仍以A股情绪和主线强度为核心。"

    date_text = str(valid_df["date"].dropna().iloc[0]) if valid_df["date"].notna().any() else datetime.now().strftime("%Y-%m-%d")
    missing = df.loc[df["pct_change"].isna(), "name"].tolist()
    summary = {
        "date": date_text,
        "score": score,
        "stage": stage,
        "advice": advice,
        "sample_count": int(valid.sum()),
        "positive_ratio": round(positive_ratio, 1),
        "weighted_score": round(weighted_score, 2),
        "growth_spread": round(float(growth_spread), 2),
        "small_spread": round(float(small_spread), 2),
        "missing": missing,
    }
    return df.round(4), summary


def generate_global_risk_appetite() -> tuple[pd.DataFrame, dict]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tickers = []
    for item in GLOBAL_RISK_ASSETS:
        tickers.extend([item["ticker"], *item.get("aliases", [])])
    prices = _download_prices(tickers)
    df, summary = build_global_risk_score(prices)
    df.to_csv(GLOBAL_RISK_CSV_PATH, index=False, encoding="utf-8-sig")
    sync_csv(GLOBAL_RISK_CSV_PATH)
    GLOBAL_RISK_JSON_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return df, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate global risk appetite score.")
    parser.parse_args()
    df, summary = generate_global_risk_appetite()
    print(f"全球风险偏好：{summary['stage']}，评分 {summary['score']}，样本 {summary['sample_count']}/{len(GLOBAL_RISK_ASSETS)}")
    if summary.get("missing"):
        print("缺失：" + "、".join(summary["missing"]))
    if df.empty:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
