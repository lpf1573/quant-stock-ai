"""
Fast repair for dashboard-visible signals when the full market dataset is broken.

It uses yesterday's signal files as the feature baseline, fetches today's
BaoStock close/pct_change for those symbols, and writes refreshed signal files.
This is a stopgap to keep the dashboard current while the full history dataset
is rebuilt separately.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from db_store import sync_csv

try:
    import baostock as bs
except ImportError:
    bs = None


OUTPUT_DIR = Path("output")
HISTORY_DIR = Path("history")
DAILY_SIGNAL_DIR = HISTORY_DIR / "daily_signals"

LATEST_PATH = OUTPUT_DIR / "latest_stock_signals.csv"
YAOGU_PATH = OUTPUT_DIR / "yaogu_model_v3_signals.csv"
FAILED_PATH = OUTPUT_DIR / "repair_today_failed_symbols.csv"


def normalize_symbol(symbol: str) -> str:
    text = str(symbol).replace("sh.", "").replace("sz.", "").replace(".SH", "").replace(".SZ", "")
    text = text.replace(".0", "")
    return text.zfill(6)[-6:]


def to_bs_code(symbol: str) -> str:
    symbol = normalize_symbol(symbol)
    if symbol.startswith(("600", "601", "603", "605", "688")):
        return f"sh.{symbol}"
    return f"sz.{symbol}"


def login() -> None:
    if bs is None:
        raise ImportError("缺少 baostock")
    result = bs.login()
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock 登录失败：{result.error_msg}")


def logout() -> None:
    try:
        bs.logout()
    except Exception:
        pass


def fetch_one_day(symbol: str, date_text: str, attempts: int = 3) -> dict | None:
    code = to_bs_code(symbol)
    fields = "date,code,close,pctChg,turn,tradestatus"

    for attempt in range(1, attempts + 1):
        rs = bs.query_history_k_data_plus(
            code,
            fields,
            start_date=date_text,
            end_date=date_text,
            frequency="d",
            adjustflag="2",
        )
        if rs.error_code == "0":
            while rs.next():
                row = dict(zip(rs.fields, rs.get_row_data()))
                if str(row.get("tradestatus", "")) == "1" and str(row.get("close", "")).strip():
                    return {
                        "symbol": normalize_symbol(row.get("code", symbol)),
                        "date": row.get("date", date_text),
                        "close": row.get("close"),
                        "pct_change": row.get("pctChg"),
                        "turnover": row.get("turn"),
                    }
            return None

        print(f"{code} 第 {attempt} 次抓取失败：{rs.error_msg}", flush=True)
        time.sleep(1.5)
    return None


def refresh_frame(df: pd.DataFrame, prices: pd.DataFrame, date_text: str) -> pd.DataFrame:
    out = df.copy()
    out["symbol"] = out["symbol"].map(normalize_symbol)
    out = out.merge(prices, on="symbol", how="left", suffixes=("", "_today"))

    for col in ["date", "close", "pct_change", "turnover"]:
        today_col = f"{col}_today"
        if today_col in out.columns:
            if col in out.columns:
                out[col] = out[today_col].combine_first(out[col])
            else:
                out[col] = out[today_col]
            out = out.drop(columns=[today_col])

    out["date"] = date_text
    for col in ["close", "pct_change", "turnover"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--min-success", type=int, default=200)
    parser.add_argument("--archive-limit", type=int, default=30)
    args = parser.parse_args()

    if not LATEST_PATH.exists():
        raise FileNotFoundError(LATEST_PATH)

    latest = pd.read_csv(LATEST_PATH, dtype=str)
    yaogu = pd.read_csv(YAOGU_PATH, dtype=str) if YAOGU_PATH.exists() else pd.DataFrame()

    symbols = sorted(set(latest["symbol"].map(normalize_symbol)))
    print(f"准备快速修复 {args.date} 信号，股票数：{len(symbols)}", flush=True)

    rows = []
    failed = []
    login()
    try:
        for idx, symbol in enumerate(symbols, start=1):
            row = fetch_one_day(symbol, args.date)
            if row is None:
                failed.append({"symbol": symbol, "reason": "no_today_bar"})
            else:
                rows.append(row)
            if idx % 25 == 0 or idx == len(symbols):
                print(f"进度 {idx}/{len(symbols)}，成功 {len(rows)}", flush=True)
    finally:
        logout()

    if failed:
        pd.DataFrame(failed).to_csv(FAILED_PATH, index=False, encoding="utf-8-sig")

    prices = pd.DataFrame(rows)
    if len(prices) < args.min_success:
        raise RuntimeError(f"24日行情成功数太少：{len(prices)}，拒绝写入")

    latest_out = refresh_frame(latest, prices, args.date)
    latest_out = latest_out.sort_values("model_score", ascending=False) if "model_score" in latest_out.columns else latest_out
    latest_out.to_csv(LATEST_PATH, index=False, encoding="utf-8-sig")
    sync_csv(LATEST_PATH)
    print(f"已更新 {LATEST_PATH}：{len(latest_out)} 行", flush=True)

    if not yaogu.empty:
        yaogu_out = refresh_frame(yaogu, prices, args.date)
        sort_col = "yaogu_v3_score" if "yaogu_v3_score" in yaogu_out.columns else "model_score"
        if sort_col in yaogu_out.columns:
            yaogu_out = yaogu_out.sort_values(sort_col, ascending=False)
        yaogu_out.to_csv(YAOGU_PATH, index=False, encoding="utf-8-sig")
        sync_csv(YAOGU_PATH)
        print(f"已更新 {YAOGU_PATH}：{len(yaogu_out)} 行", flush=True)

    DAILY_SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = DAILY_SIGNAL_DIR / f"{args.date}_predictions.csv"
    latest_out.head(args.archive_limit).to_csv(archive_path, index=False, encoding="utf-8-sig")
    sync_csv(archive_path, table="prediction_archives", key_cols=["date", "symbol"], replace=False)
    print(f"已写入今日预测存档：{archive_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
