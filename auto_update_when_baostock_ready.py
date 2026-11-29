"""
auto_update_when_baostock_ready.py

Poll BaoStock and run the local daily pipeline once BaoStock has today's
A-share daily bar available.

Typical usage:
    ./bin/python auto_update_when_baostock_ready.py --once
    ./bin/python auto_update_when_baostock_ready.py --watch --interval-minutes 15
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


try:
    import baostock as bs
except ImportError:
    bs = None


ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / "logs" / "auto_update"
STATE_PATH = STATE_DIR / "state.json"
LOG_PATH = STATE_DIR / "auto_update.log"
LOCK_PATH = STATE_DIR / "auto_update.lock"

DEFAULT_READY_SYMBOLS = ["sh.000001", "sh.688006", "sh.688009"]
BAOSTOCK_REQUEST_TIMEOUT_SECONDS = 180
DEFAULT_TASKS = [
    ["update_market_dataset.py", "--end-date", "{date}"],
    ["train_model.py"],
    ["yaogu_model_v3.py"],
    ["sync_latest_signals_from_yaogu.py"],
    ["run_prediction_archive_auto.py", "--limit", "30", "--allow-stale-date"],
    ["refresh_dashboard_outputs.py", "--date", "{date}"],
    ["git_daily_snapshot.py", "--date", "{date}"],
]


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


def timeout_handler(signum, frame) -> None:
    raise TimeoutError("BaoStock 请求超时")


def start_timeout() -> None:
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(BAOSTOCK_REQUEST_TIMEOUT_SECONDS)


def clear_timeout() -> None:
    signal.alarm(0)


def acquire_lock(max_age_hours: int = 8) -> bool:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            age_seconds = time.time() - LOCK_PATH.stat().st_mtime
            if age_seconds > max_age_hours * 3600:
                LOCK_PATH.unlink()
                return acquire_lock(max_age_hours=max_age_hours)
        except Exception:
            pass
        log(f"已有自动更新进程在运行，跳过。本锁文件：{LOCK_PATH}")
        return False

    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(f"pid={os.getpid()}\n")
        fh.write(f"started_at={now_text()}\n")
    return True


def release_lock() -> None:
    try:
        LOCK_PATH.unlink()
    except FileNotFoundError:
        pass
    except Exception as exc:
        log(f"释放锁失败：{exc}")


def login() -> None:
    if bs is None:
        raise ImportError("缺少 baostock，请先安装 baostock。")
    start_timeout()
    try:
        result = bs.login()
    finally:
        clear_timeout()
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock 登录失败：{result.error_msg}")


def logout() -> None:
    if bs is None:
        return
    try:
        bs.logout()
    except Exception:
        pass


def is_trade_day(date_text: str) -> bool:
    start_timeout()
    try:
        rs = bs.query_trade_dates(start_date=date_text, end_date=date_text)
        if rs.error_code != "0":
            raise RuntimeError(f"查询交易日失败：{rs.error_msg}")
        while rs.next():
            row = dict(zip(rs.fields, rs.get_row_data()))
            return str(row.get("is_trading_day", "0")) == "1"
        return False
    finally:
        clear_timeout()


def symbol_has_today_bar(symbol: str, date_text: str) -> bool:
    fields = "date,code,close,tradestatus"
    start_timeout()
    try:
        rs = bs.query_history_k_data_plus(
            symbol,
            fields,
            start_date=date_text,
            end_date=date_text,
            frequency="d",
            adjustflag="2",
        )
        if rs.error_code != "0":
            log(f"{symbol} 查询失败：{rs.error_msg}")
            return False

        while rs.next():
            row = dict(zip(rs.fields, rs.get_row_data()))
            close_text = str(row.get("close", "")).strip()
            trade_status = str(row.get("tradestatus", "")).strip()
            if row.get("date") == date_text and trade_status == "1" and close_text not in ["", "0", "0.0"]:
                return True
        return False
    finally:
        clear_timeout()


def baostock_ready(date_text: str, symbols: list[str]) -> tuple[bool, str]:
    login()
    try:
        if not is_trade_day(date_text):
            return False, f"{date_text} 不是 A股交易日"

        ready_symbols = []
        for symbol in symbols:
            if symbol_has_today_bar(symbol, date_text):
                ready_symbols.append(symbol)

        if ready_symbols:
            return True, f"已检测到当日行情：{', '.join(ready_symbols)}"
        return False, "baostock 暂无当日日线"
    finally:
        logout()


def render_task(task: list[str], date_text: str) -> list[str]:
    return [part.format(date=date_text) for part in task]


def run_task(task: list[str], date_text: str) -> None:
    rendered = render_task(task, date_text)
    cmd = [sys.executable, *rendered]
    log("开始执行：" + " ".join(rendered))

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        cmd,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        env=env,
    )

    assert process.stdout is not None
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        for line in process.stdout:
            text = line.rstrip("\n")
            print(text, flush=True)
            fh.write(text + "\n")

    returncode = process.wait()
    if returncode != 0:
        raise RuntimeError(f"{' '.join(rendered)} 失败，退出码 {returncode}")
    log("执行完成：" + " ".join(rendered))


def run_pipeline(date_text: str, tasks: list[list[str]]) -> None:
    for task in tasks:
        run_task(task, date_text)


def should_skip_by_window(start_hour: int, end_hour: int) -> bool:
    hour = datetime.now().hour
    if start_hour <= end_hour:
        return not (start_hour <= hour <= end_hour)
    return end_hour < hour < start_hour


def check_and_run(args: argparse.Namespace) -> bool:
    date_text = args.date or datetime.now().strftime("%Y-%m-%d")
    state = load_state()
    if state.get("last_success_date") == date_text and not args.force:
        log(f"{date_text} 已成功更新过，跳过。")
        return True

    if not args.force and should_skip_by_window(args.start_hour, args.end_hour):
        log(f"当前不在检测窗口 {args.start_hour}:00-{args.end_hour}:59，跳过。")
        return False

    ready, reason = baostock_ready(date_text, args.symbol)
    log(reason)
    if not ready and not args.force:
        return False

    state.update(
        {
            "last_attempt_date": date_text,
            "last_attempt_at": now_text(),
            "last_ready_reason": reason,
        }
    )
    save_state(state)

    run_pipeline(date_text, DEFAULT_TASKS)

    state.update(
        {
            "last_success_date": date_text,
            "last_success_at": now_text(),
            "last_status": "success",
        }
    )
    save_state(state)
    log(f"{date_text} 自动更新完成。")
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run daily update after BaoStock publishes today's data.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Check once and exit.")
    mode.add_argument("--watch", action="store_true", help="Keep polling until updated.")
    parser.add_argument("--date", default="", help="Override date, format YYYY-MM-DD.")
    parser.add_argument("--force", action="store_true", help="Run pipeline without readiness and once-per-day guards.")
    parser.add_argument("--interval-minutes", type=int, default=15, help="Polling interval for --watch.")
    parser.add_argument("--start-hour", type=int, default=12, help="Earliest local hour to check.")
    parser.add_argument("--end-hour", type=int, default=14, help="Latest local hour to check.")
    parser.add_argument("--symbol", action="append", default=[], help="BaoStock symbol used for readiness probe.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.once and not args.watch:
        args.once = True
    if not args.symbol:
        args.symbol = DEFAULT_READY_SYMBOLS

    if not acquire_lock():
        return 0

    log("自动更新检查启动。")
    try:
        while True:
            try:
                done = check_and_run(args)
            except Exception as exc:
                log(f"自动更新失败：{exc}")
                done = False

            if args.once or done:
                return 0 if done else 1
            time.sleep(max(args.interval_minutes, 1) * 60)
    finally:
        release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
