"""
run_prediction_archive_auto.py

Archive today's prediction candidates for the Streamlit review page.

This writes:
    history/daily_signals/YYYY-MM-DD_predictions.csv

Typical usage:
    ./bin/python run_prediction_archive_auto.py
    ./bin/python run_prediction_archive_auto.py --allow-stale-date
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from db_store import sync_csv
from prediction_archive import load_best_signal


ROOT = Path(__file__).resolve().parent
HISTORY_DIR = ROOT / "history"
DAILY_SIGNAL_DIR = HISTORY_DIR / "daily_signals"
STATE_DIR = ROOT / "logs" / "prediction_archive_auto"
LOG_PATH = STATE_DIR / "prediction_archive_auto.log"
STATE_PATH = STATE_DIR / "state.json"


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now_text()}] {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_state() -> dict:
    if not STATE_PATH.exists():
        return {}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def infer_trade_date(df: pd.DataFrame) -> str:
    if "date" in df.columns:
        date_value = pd.to_datetime(df["date"], errors="coerce").max()
        if pd.notna(date_value):
            return date_value.strftime("%Y-%m-%d")
    return datetime.now().strftime("%Y-%m-%d")


def rank_predictions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["optimized_score", "yaogu_v3_score", "model_score", "rainbow_score", "main_force_score", "prob_up"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if "is_clean_pool" not in df.columns:
        df["is_clean_pool"] = False

    if "optimized_score" not in df.columns or df["optimized_score"].eq(0).all():
        df["optimized_score"] = (
            df["yaogu_v3_score"].where(df["yaogu_v3_score"] > 0, df["model_score"])
            + df["rainbow_score"] * 0.15
            + df["main_force_score"] * 0.15
            + df["prob_up"] * 20
            + np.where(df["is_clean_pool"].astype(bool), 5, 0)
        )

    if "执行等级" in df.columns:
        df["included_in_default"] = df["执行等级"].fillna("").astype(str).isin(["可交易", "观察"])

    return df.sort_values("optimized_score", ascending=False).reset_index(drop=True)


def archive_predictions(limit: int, allow_stale_date: bool, overwrite: bool) -> Path | None:
    df = rank_predictions(load_best_signal())
    if df.empty:
        raise ValueError("没有可存档的预测数据")

    trade_date = infer_trade_date(df)
    today = datetime.now().strftime("%Y-%m-%d")
    if not allow_stale_date and trade_date != today:
        log(f"信号日期是 {trade_date}，今天是 {today}，跳过以避免旧数据误存为今日预测。")
        return None

    DAILY_SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
    path = DAILY_SIGNAL_DIR / f"{trade_date}_predictions.csv"
    if path.exists() and not overwrite:
        log(f"{path} 已存在，跳过。")
        return path

    df.head(limit).to_csv(path, index=False, encoding="utf-8-sig")
    sync_csv(path, table="prediction_archives", key_cols=["date", "symbol"], replace=False)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Archive today's predictions for review.")
    parser.add_argument("--limit", type=int, default=30, help="Number of predictions to archive.")
    parser.add_argument("--allow-stale-date", action="store_true", help="Archive the latest signal date even if it is not today.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing archive for the same signal date.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    state = load_state()
    state.update({"last_attempt_at": now_text()})
    save_state(state)

    log("今日预测自动存档检查启动。")
    try:
        path = archive_predictions(limit=args.limit, allow_stale_date=args.allow_stale_date, overwrite=args.overwrite)
    except Exception as exc:
        state.update({"last_status": "error", "last_error": str(exc), "last_finished_at": now_text()})
        save_state(state)
        log(f"今日预测自动存档失败：{exc}")
        return 1

    if path is None:
        state.update({"last_status": "skipped", "last_finished_at": now_text()})
        save_state(state)
        return 0

    archive_date = path.name.replace("_predictions.csv", "")
    state.update(
        {
            "last_status": "success",
            "last_success_date": archive_date,
            "last_archive_path": str(path),
            "last_finished_at": now_text(),
        }
    )
    save_state(state)
    log(f"今日预测自动存档完成：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
