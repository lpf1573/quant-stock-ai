"""
Generate the US overnight signal used by the Streamlit dashboard.

Outputs:
- output/us_overnight_signal.csv
- reports/us_daily_report_YYYY-MM-DD.md and companion CSVs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from db_store import sync_csv
from us_daily_report_module import generate_us_daily_report


OUTPUT_DIR = Path("output")
US_OVERNIGHT_PATH = OUTPUT_DIR / "us_overnight_signal.csv"


def build_us_overnight_signal(index_df: pd.DataFrame, sector_df: pd.DataFrame, mega_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []

    def add_rows(df: pd.DataFrame, group: str) -> None:
        if df is None or df.empty:
            return
        for _, row in df.iterrows():
            rows.append(
                {
                    "group": group,
                    "ticker": row.get("ticker", ""),
                    "name": row.get("name", row.get("ticker", "")),
                    "date": row.get("date", ""),
                    "close": row.get("close", np.nan),
                    "pct_change": row.get("pct_change", np.nan),
                    "volume": row.get("volume", np.nan),
                }
            )

    add_rows(index_df, "index")
    add_rows(sector_df, "sector")
    add_rows(mega_df, "mega")

    if not rows:
        return pd.DataFrame(), {
            "stage": "无数据",
            "score": 0,
            "date": "",
            "lead": "未知",
            "advice": "未生成美股隔夜数据。",
        }

    data = pd.DataFrame(rows)
    data["pct_change"] = pd.to_numeric(data["pct_change"], errors="coerce")

    def pct(ticker: str) -> float:
        row = data[data["ticker"] == ticker]
        if row.empty:
            return 0.0
        return float(row["pct_change"].iloc[0])

    spy = pct("SPY")
    qqq = pct("QQQ")
    dia = pct("DIA")
    iwm = pct("IWM")
    smh = pct("SMH")
    xlk = pct("XLK")
    nvda = pct("NVDA")
    amd = pct("AMD")
    tsla = pct("TSLA")

    sector_rows = data[data["group"] == "sector"]
    sector_positive = int((sector_rows["pct_change"] > 0).sum()) if not sector_rows.empty else 0
    lead_row = sector_rows.sort_values("pct_change", ascending=False).head(1)
    lead = str(lead_row["name"].iloc[0]) if not lead_row.empty else "未知"

    score = (
        np.clip(spy, -2, 2) * 12
        + np.clip(qqq, -3, 3) * 16
        + np.clip(iwm, -3, 3) * 8
        + np.clip(smh, -4, 4) * 10
        + np.clip(xlk, -3, 3) * 8
        + np.clip(nvda, -6, 6) * 4
        + sector_positive * 2
        + 50
    )
    score = round(float(np.clip(score, 0, 100)), 2)

    if score >= 70 and qqq > 1 and smh > 1:
        stage = "科技强风险偏好"
        advice = "利好 AI、半导体、算力映射，但 A股仍需看情绪趋势是否修复。"
    elif score >= 60:
        stage = "外盘偏暖"
        advice = "可提升观察强度，优先看低风险分候选。"
    elif score <= 35:
        stage = "外盘偏弱"
        advice = "降低仓位预期，避免追高。"
    else:
        stage = "外盘中性"
        advice = "外盘方向不够强，仍以 A股自身情绪为主。"

    summary = {
        "stage": stage,
        "score": score,
        "date": str(data["date"].dropna().iloc[0]) if data["date"].notna().any() else "",
        "lead": lead,
        "spy": round(spy, 2),
        "qqq": round(qqq, 2),
        "dia": round(dia, 2),
        "iwm": round(iwm, 2),
        "smh": round(smh, 2),
        "xlk": round(xlk, 2),
        "nvda": round(nvda, 2),
        "amd": round(amd, 2),
        "tsla": round(tsla, 2),
        "sector_positive": sector_positive,
        "advice": advice,
    }

    return data.sort_values(["group", "pct_change"], ascending=[True, False]), summary


def generate_us_overnight_signal() -> tuple[pd.DataFrame, dict]:
    _, _, index_df, sector_df, mega_df = generate_us_daily_report()
    out_df, summary = build_us_overnight_signal(index_df, sector_df, mega_df)
    if out_df.empty:
        return out_df, summary

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_df.to_csv(US_OVERNIGHT_PATH, index=False, encoding="utf-8-sig")
    sync_csv(US_OVERNIGHT_PATH)
    return out_df, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate US overnight dashboard signal.")
    parser.parse_args()
    out_df, summary = generate_us_overnight_signal()
    print(f"美股隔夜：{summary.get('stage', '无数据')}，评分 {summary.get('score', 0)}，日期 {summary.get('date', '')}")
    return 0 if not out_df.empty else 1


if __name__ == "__main__":
    raise SystemExit(main())
