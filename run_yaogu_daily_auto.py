"""
run_yaogu_daily_auto.py

Refresh the daily Yaogu Top10 independently from the full market pipeline.

Typical usage:
    ./bin/python run_yaogu_daily_auto.py
    ./bin/python run_yaogu_daily_auto.py --date 2026-06-09 --force
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


try:
    import baostock as bs
except ImportError:
    bs = None


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
STATE_DIR = ROOT / "logs" / "yaogu_daily_auto"
LOG_PATH = STATE_DIR / "yaogu_daily_auto.log"
STATE_PATH = STATE_DIR / "state.json"
LATEST_SUMMARY_PATH = OUTPUT_DIR / "yaogu_daily_summary.json"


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


def latest_summary_date() -> str:
    if not LATEST_SUMMARY_PATH.exists():
        return ""
    try:
        payload = json.loads(LATEST_SUMMARY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return ""
    return str(payload.get("date", "")).strip()


def is_a_share_trade_day(date_text: str) -> tuple[bool, str]:
    if bs is None:
        weekday = datetime.strptime(date_text, "%Y-%m-%d").weekday()
        return weekday < 5, "未安装 baostock，按工作日判断"

    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"BaoStock 登录失败：{login.error_msg}")

    try:
        rs = bs.query_trade_dates(start_date=date_text, end_date=date_text)
        if rs.error_code != "0":
            raise RuntimeError(f"查询交易日失败：{rs.error_msg}")
        while rs.next():
            row = dict(zip(rs.fields, rs.get_row_data()))
            is_trade_day = str(row.get("is_trading_day", "0")) == "1"
            return is_trade_day, "BaoStock 交易日校验"
        return False, "BaoStock 未返回交易日记录"
    finally:
        try:
            bs.logout()
        except Exception:
            pass


def run_picker(date_text: str) -> None:
    cmd = [sys.executable, "yaogu_daily_picker.py", "--date", date_text]
    log("开始执行：" + " ".join(cmd[1:]))
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if result.stdout:
        log(result.stdout[-4000:])
    if result.stderr:
        log(result.stderr[-4000:])
    if result.returncode != 0:
        raise RuntimeError(f"yaogu_daily_picker.py 失败，退出码 {result.returncode}")
    log("执行完成：yaogu_daily_picker.py --date " + date_text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refresh daily Yaogu Top10 on a schedule.")
    parser.add_argument("--date", default="", help="Override date, format YYYY-MM-DD.")
    parser.add_argument("--force", action="store_true", help="Run even if the date is not an A-share trade day.")
    parser.add_argument("--skip-if-current", action="store_true", help="Skip when latest summary already matches the target date.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    date_text = args.date or datetime.now().strftime("%Y-%m-%d")

    log("妖股Top10自动刷新检查启动。")
    state = load_state()
    state.update({"last_attempt_date": date_text, "last_attempt_at": now_text()})
    save_state(state)

    if args.skip_if_current and latest_summary_date() == date_text:
        log(f"{date_text} 妖股Top10已存在，跳过。")
        return 0

    is_trade_day, reason = is_a_share_trade_day(date_text)
    log(reason)
    if not is_trade_day and not args.force:
        log(f"{date_text} 不是 A股交易日，跳过。")
        return 0

    try:
        run_picker(date_text)
    except Exception as exc:
        state.update({"last_status": "error", "last_error": str(exc), "last_finished_at": now_text()})
        save_state(state)
        log(f"妖股Top10自动刷新失败：{exc}")
        return 1

    state.update({"last_success_date": date_text, "last_status": "success", "last_finished_at": now_text()})
    save_state(state)
    log(f"{date_text} 妖股Top10自动刷新完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
