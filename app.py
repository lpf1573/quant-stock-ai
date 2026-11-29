"""
app_v6_12345.py

A股量化交易终端 V6：核心模块增强版

新增：
1. 一键更新流水线
2. 主线识别系统
3. 龙头识别系统
4. 连板梯队雏形
5. 自动交易日报

运行：
    streamlit run app.py

建议：
    下载后改名为 app.py，替换旧版。
"""

import os
import json
import html
import subprocess
import sqlite3
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta

MPL_CACHE_DIR = Path(".cache/matplotlib")
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR.resolve()))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from db_store import (
    DB_PATH,
    connect as connect_db,
    quote_ident,
    read_path as read_db_path,
    sync_csv,
    table_exists,
    table_for_path,
)
from focus_stock_helpers import symbols_requiring_remote_history
from review_learning import (
    apply_winrate_default_filter,
    build_winrate_rule_stats,
    eligible_review_archive_dates,
    filter_review_history_for_learning,
    score_candidates_with_winrate,
)


# =========================
# 基础配置
# =========================

st.set_page_config(
    page_title="A股量化交易终端 V6",
    page_icon="🚀",
    layout="wide",
)

DATA_DIR = Path(os.environ.get("STOCKENV_DATA_DIR", "."))
OUTPUT_DIR = DATA_DIR / "output"
HISTORY_DIR = DATA_DIR / "history"
REPORT_DIR = DATA_DIR / "reports"
DAILY_SIGNAL_DIR = HISTORY_DIR / "daily_signals"
REVIEW_PATH = HISTORY_DIR / "prediction_review.csv"
REVIEW_DIR = HISTORY_DIR / "reviews"

SIGNAL_PATH = OUTPUT_DIR / "latest_stock_signals.csv"
YAOGU_PATH = OUTPUT_DIR / "yaogu_model_v3_signals.csv"
YAOGU_DAILY_TOP10_PATH = OUTPUT_DIR / "yaogu_daily_top10.csv"
YAOGU_DAILY_SUMMARY_PATH = OUTPUT_DIR / "yaogu_daily_summary.json"
CLEAN_POOL_PATH = OUTPUT_DIR / "clean_stock_pool.csv"
META_PATH = OUTPUT_DIR / "stock_meta_map.csv"
TRADE_PLAN_PATH = OUTPUT_DIR / "trade_plan.csv"
MARKET_DATA_PATH = OUTPUT_DIR / "a_share_labeled_dataset_with_auto_manual_label.csv"
PRECLOSE_SIGNAL_PATH = OUTPUT_DIR / "preclose_stock_signals.csv"
US_OVERNIGHT_PATH = OUTPUT_DIR / "us_overnight_signal.csv"
GLOBAL_RISK_CSV_PATH = OUTPUT_DIR / "global_risk_appetite.csv"
GLOBAL_RISK_JSON_PATH = OUTPUT_DIR / "global_risk_appetite_summary.json"
SECTOR_ROTATION_DAILY_PATH = OUTPUT_DIR / "sector_rotation_daily.csv"
SECTOR_ROTATION_MONTHLY_PATH = OUTPUT_DIR / "sector_rotation_monthly.csv"
SECTOR_ROTATION_LATEST_PATH = OUTPUT_DIR / "sector_rotation_latest.csv"
MARKET_INTEL_DIR = REPORT_DIR / "market_intel"
MARKET_INTEL_LATEST_PATH = MARKET_INTEL_DIR / "latest_market_intel.json"
AUTO_UPDATE_STATE_DIR = Path("logs") / "auto_update"
AUTO_UPDATE_STATE_PATH = AUTO_UPDATE_STATE_DIR / "state.json"
AUTO_UPDATE_LOCK_PATH = AUTO_UPDATE_STATE_DIR / "auto_update.lock"
AUTO_UPDATE_LOG_PATH = AUTO_UPDATE_STATE_DIR / "auto_update.log"

UPDATE_SCRIPT = "update_market_dataset.py"
AUTO_UPDATE_SCRIPT = "auto_update_when_baostock_ready.py"
TRAIN_SCRIPT = "train_model.py"
YAOGU_SCRIPT = "yaogu_model_v3.py"
SYNC_LATEST_SCRIPT = "sync_latest_signals_from_yaogu.py"
YAOGU_DAILY_SCRIPT = "yaogu_daily_picker.py"
FILTER_SCRIPT = "filter_stock_pool.py"
PRECLOSE_SCRIPT = "preclose_snapshot.py"
MARKET_INTEL_SCRIPT = "daily_market_intel.py"
GLOBAL_RISK_SCRIPT = "global_risk_appetite.py"
SECTOR_ROTATION_SCRIPT = "sector_rotation.py"

FOCUS_STOCKS = [
    {"symbol": "688012", "name": "中微公司", "baostock_code": "sh.688012", "theme": "半导体设备"},
    {"symbol": "002594", "name": "比亚迪", "baostock_code": "sz.002594", "theme": "新能源汽车"},
    {"symbol": "603501", "name": "豪威集团", "baostock_code": "sh.603501", "theme": "CIS/半导体"},
    {"symbol": "688206", "name": "概伦电子", "baostock_code": "sh.688206", "theme": "EDA软件"},
    {"symbol": "601689", "name": "拓普集团", "baostock_code": "sh.601689", "theme": "汽车零部件"},
]
FOCUS_SYMBOLS = [item["symbol"] for item in FOCUS_STOCKS]
FOCUS_NAME_MAP = {item["symbol"]: item["name"] for item in FOCUS_STOCKS}
FOCUS_THEME_MAP = {item["symbol"]: item["theme"] for item in FOCUS_STOCKS}


# =========================
# 样式
# =========================

def inject_css():
    st.markdown(
        """
        <style>
        .stApp {
            background:#070b12;
            color:#e5e7eb;
            color-scheme:dark;
        }
        [data-testid="stSidebar"] {
            background:#0b1220;
        }
        .hero {
            background:linear-gradient(135deg,#0f172a,#172033);
            border:1px solid #334155;
            border-radius:10px;
            padding:16px 20px;
            margin-bottom:16px;
            box-shadow:0 6px 18px rgba(0,0,0,0.24);
        }
        .hero-title {
            font-size:28px;
            font-weight:750;
            color:#f8fafc;
        }
        .hero-sub {
            color:#cbd5e1;
            margin-top:10px;
            font-size:15px;
        }
        .stApp h2,
        .stApp h3,
        .stApp h4 {
            font-weight:700;
            letter-spacing:-0.01em;
        }
        .metric-card {
            background:#0f172a;
            border:1px solid #26344f;
            border-radius:10px;
            padding:14px 16px;
            min-height:104px;
            box-shadow:0 4px 14px rgba(0,0,0,0.18);
            display:flex;
            flex-direction:column;
            justify-content:space-between;
        }
        .metric-label {
            color:#94a3b8;
            font-weight:650;
            font-size:12px;
            line-height:1.25;
            min-height:16px;
        }
        .metric-value {
            font-size:21px;
            font-weight:750;
            line-height:1.15;
            margin-top:8px;
            word-break:keep-all;
            overflow-wrap:normal;
            white-space:normal;
        }
        .metric-note {
            color:#94a3b8;
            margin-top:8px;
            font-size:12px;
            line-height:1.35;
            min-height:30px;
        }
        .metric-row-spacer {
            height:14px;
        }
        .strategy-heading {
            margin-top:34px;
        }
        .battle-card {
            background:#0f172a;
            border:1px solid #2f4265;
            border-radius:12px;
            padding:22px 24px;
            min-height:330px;
            box-shadow:0 6px 18px rgba(0,0,0,0.22);
        }
        .rank {
            color:#94a3b8;
            font-weight:700;
        }
        .stock-title {
            color:#fbbf24;
            font-size:30px;
            font-weight:750;
            margin:16px 0 14px 0;
        }
        .section-card {
            background:#0f172a;
            border:1px solid #26344f;
            border-radius:10px;
            padding:20px 22px;
            margin-bottom:16px;
        }
        .strategy-card {
            background:#0f172a;
            border:1px solid #26344f;
            border-radius:10px;
            padding:14px 16px;
            min-height:116px;
            margin:10px 0 16px 0;
            box-shadow:0 3px 12px rgba(0,0,0,0.16);
        }
        .strategy-label {
            color:#94a3b8;
            font-size:12px;
            font-weight:650;
            line-height:1.3;
        }
        .strategy-value {
            font-size:24px;
            font-weight:750;
            line-height:1.2;
            margin-top:8px;
        }
        .strategy-note {
            color:#cbd5e1;
            font-size:12px;
            line-height:1.45;
            margin-top:8px;
        }
        .muted {
            color:#94a3b8;
        }
        .score {
            color:#fb7185;
            font-weight:700;
        }
        .good {
            color:#4ade80;
            font-weight:700;
        }
        .bad {
            color:#fb7185;
            font-weight:700;
        }
        .up {
            color:#ef4444;
            font-weight:700;
        }
        .down {
            color:#22c55e;
            font-weight:700;
        }
        .flat {
            color:#cbd5e1;
            font-weight:700;
        }
        .warn {
            color:#facc15;
            font-weight:700;
        }
        @media (max-width: 900px) {
            .hero-title {
                font-size:24px;
            }
            .hero-sub {
                line-height:1.55;
            }
        }
        div[role="radiogroup"] label {
            border-radius:8px;
        }
        div[role="radiogroup"] {
            display:flex;
            flex-wrap:wrap;
            gap:6px 10px;
        }
        .stButton > button {
            border-radius:8px;
            border:1px solid #334155;
        }
        hr {
            border-color:#1f2937;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css()


# =========================
# 通用函数
# =========================

def schedule_browser_autorefresh(enabled, interval_seconds):
    if not enabled:
        return

    try:
        interval_ms = max(int(interval_seconds), 30) * 1000
    except Exception:
        interval_ms = 300 * 1000

    components.html(
        f"""
        <script>
        window.setTimeout(function() {{
            window.parent.location.reload();
        }}, {interval_ms});
        </script>
        """,
        height=0,
    )

def safe_read(path):
    path = Path(path)
    db_df = read_db_path(path)
    if db_df is not None and not db_df.empty:
        return db_df
    if not path.exists():
        return None
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return pd.read_csv(path, encoding=enc, dtype=str)
        except Exception:
            pass
    try:
        return pd.read_csv(path, dtype=str)
    except Exception:
        return None


def safe_read_numeric(path, numeric_cols=None):
    df = safe_read(path)
    if df is None:
        return pd.DataFrame()
    for col in numeric_cols or []:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def file_version(path):
    path = Path(path)
    if not path.exists():
        return 0, 0
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def dir_csv_version(path):
    path = Path(path)
    if not path.exists():
        return 0, 0, 0
    mtime_ns = 0
    total_size = 0
    count = 0
    for item in path.glob("*.csv"):
        try:
            stat = item.stat()
        except OSError:
            continue
        mtime_ns = max(mtime_ns, stat.st_mtime_ns)
        total_size += stat.st_size
        count += 1
    return mtime_ns, total_size, count


def run_command(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def run_python_script(script):
    result = subprocess.run([sys.executable, script], capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def read_auto_update_state():
    if not AUTO_UPDATE_STATE_PATH.exists():
        return {}
    try:
        return json.loads(AUTO_UPDATE_STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_auto_update_lock(max_age_hours=8):
    if not AUTO_UPDATE_LOCK_PATH.exists():
        return {"active": False, "stale": False, "age_minutes": 0, "text": ""}
    try:
        stat = AUTO_UPDATE_LOCK_PATH.stat()
        age_minutes = max(0, int((time.time() - stat.st_mtime) / 60))
        text = AUTO_UPDATE_LOCK_PATH.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return {"active": True, "stale": False, "age_minutes": 0, "text": ""}
    return {
        "active": True,
        "stale": age_minutes > max_age_hours * 60,
        "age_minutes": age_minutes,
        "text": text,
    }


def tail_auto_update_log(lines=8):
    if not AUTO_UPDATE_LOG_PATH.exists():
        return ""
    try:
        return "\n".join(AUTO_UPDATE_LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()[-lines:])
    except Exception:
        return ""


def start_background_auto_update(target_date, force=False):
    AUTO_UPDATE_STATE_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        AUTO_UPDATE_SCRIPT,
        "--once",
        "--date",
        target_date,
        "--start-hour",
        "9",
        "--end-hour",
        "23",
    ]
    if force:
        cmd.append("--force")
    subprocess.Popen(
        cmd,
        cwd=Path.cwd(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def ensure_daily_auto_update(target_date):
    state = read_auto_update_state()
    lock = read_auto_update_lock()
    signal_date = read_csv_max_date(SIGNAL_PATH)
    yaogu_date = read_csv_max_date(YAOGU_PATH)
    dataset_date = read_csv_max_date(MARKET_DATA_PATH)

    status = {
        "target_date": target_date,
        "signal_date": signal_date,
        "yaogu_date": yaogu_date,
        "dataset_date": dataset_date,
        "state": state,
        "lock": lock,
        "started": False,
        "message": "",
    }

    if not target_date:
        status["message"] = "无法判断目标交易日"
        return status
    if is_date_current(signal_date, target_date) and is_date_current(yaogu_date, target_date):
        status["message"] = f"正式信号已是 {target_date}"
        return status
    if lock["active"] and not lock["stale"]:
        status["message"] = f"后台更新运行中，已运行约 {lock['age_minutes']} 分钟"
        return status

    today_text = datetime.now().strftime("%Y-%m-%d")
    if target_date != today_text:
        status["message"] = f"目标日期 {target_date} 不是今天，不自动启动"
        return status

    start_key = f"auto_update_started_{target_date}"
    force = state.get("last_success_date") == target_date
    last_start_at = float(st.session_state.get(start_key, 0) or 0)
    if time.time() - last_start_at > 300:
        start_background_auto_update(target_date, force=force)
        st.session_state[start_key] = time.time()
        status["started"] = True
        status["message"] = f"已启动 {target_date} 后台自动更新"
        if force:
            status["message"] += "（状态显示成功但文件日期落后，已强制重跑）"
    else:
        status["message"] = f"{target_date} 后台更新已请求启动，等待锁文件或日志刷新"
    return status


@st.cache_data(show_spinner=False)
def load_sector_rotation_cached(daily_version, monthly_version, latest_version):
    numeric_cols = [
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
        "trading_days",
        "avg_rotation_score",
        "max_rotation_score",
        "avg_rank",
        "best_rank",
        "top3_days",
        "top5_days",
        "avg_weighted_pct",
        "avg_amount_share",
        "max_amount_share",
        "avg_amount_share_delta_5d",
        "total_amount",
        "avg_up_ratio",
        "avg_strong_ratio",
        "monthly_return_proxy",
        "monthly_rotation_score",
        "rank_month",
    ]
    daily = safe_read_numeric(SECTOR_ROTATION_DAILY_PATH, numeric_cols)
    monthly = safe_read_numeric(SECTOR_ROTATION_MONTHLY_PATH, numeric_cols)
    latest = safe_read_numeric(SECTOR_ROTATION_LATEST_PATH, numeric_cols)
    return daily, monthly, latest


def load_sector_rotation_data():
    return load_sector_rotation_cached(
        file_version(SECTOR_ROTATION_DAILY_PATH),
        file_version(SECTOR_ROTATION_MONTHLY_PATH),
        file_version(SECTOR_ROTATION_LATEST_PATH),
    )


def normalize_date_text(value):
    date_value = pd.to_datetime(value, errors="coerce")
    if pd.isna(date_value):
        return ""
    return date_value.strftime("%Y-%m-%d")


@st.cache_data(show_spinner=False)
def read_json_date_cached(path_text, version):
    path = Path(path_text)
    if not path.exists():
        return ""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return ""
    return normalize_date_text(payload.get("date", ""))


def read_json_date(path):
    return read_json_date_cached(str(path), file_version(path))


@st.cache_data(show_spinner=False)
def read_csv_max_date_cached(path_text, version):
    path = Path(path_text)
    config = table_for_path(path)
    if config and DB_PATH.exists():
        table = config.get("table")
        try:
            with connect_db() as conn:
                if table and table_exists(conn, table):
                    row = conn.execute(
                        f"SELECT MAX({quote_ident('date')}) FROM {quote_ident(table)}"
                    ).fetchone()
                    if row and row[0]:
                        return normalize_date_text(row[0])
        except Exception:
            pass

    if not path.exists():
        return ""
    try:
        date_df = pd.read_csv(path, encoding="utf-8-sig", usecols=["date"], dtype=str)
    except Exception:
        try:
            date_df = pd.read_csv(path, usecols=["date"], dtype=str)
        except Exception:
            return ""
    if date_df.empty or "date" not in date_df.columns:
        return ""
    return normalize_date_text(pd.to_datetime(date_df["date"], errors="coerce").max())


def read_csv_max_date(path):
    return read_csv_max_date_cached(str(path), file_version(path))


def is_date_current(current_date, target_date):
    if not current_date or not target_date:
        return False
    return pd.to_datetime(current_date, errors="coerce") >= pd.to_datetime(target_date, errors="coerce")


def latest_available_target_date():
    today_text = datetime.now().strftime("%Y-%m-%d")
    if datetime.now().weekday() < 5:
        return today_text
    dataset_date = read_csv_max_date(MARKET_DATA_PATH)
    signal_date = read_csv_max_date(SIGNAL_PATH)
    yaogu_date = read_csv_max_date(YAOGU_PATH)
    known_dates = [d for d in [dataset_date, signal_date, yaogu_date] if d]
    if today_text in known_dates:
        return today_text
    return max(known_dates, default=today_text)


def is_output_current(path, target_date):
    return is_date_current(read_csv_max_date(path), target_date)


def should_default_use_preclose_snapshot():
    if not PRECLOSE_SIGNAL_PATH.exists():
        return False
    preclose_date = read_csv_max_date(PRECLOSE_SIGNAL_PATH)
    signal_date = read_csv_max_date(SIGNAL_PATH)
    if not preclose_date:
        return False
    if not signal_date:
        return True
    return is_date_current(preclose_date, signal_date)


def append_skip_log(logs, name, message):
    logs.append((name, 0, message, ""))


def quick_baostock_ready(date_text):
    try:
        import baostock as bs
    except Exception as exc:
        return False, f"未安装/无法导入 BaoStock：{exc}"

    ready_symbols = []
    lg = bs.login()
    try:
        if getattr(lg, "error_code", "0") != "0":
            return False, f"BaoStock 登录失败：{getattr(lg, 'error_msg', '')}"

        rs = bs.query_trade_dates(start_date=date_text, end_date=date_text)
        if getattr(rs, "error_code", "0") != "0":
            return False, f"查询交易日失败：{getattr(rs, 'error_msg', '')}"
        is_trade_day_value = "0"
        while rs.next():
            row = dict(zip(rs.fields, rs.get_row_data()))
            is_trade_day_value = str(row.get("is_trading_day", "0"))
            break
        if is_trade_day_value != "1":
            return False, f"{date_text} 不是 A股交易日"

        for symbol in ["sh.000001", "sh.688006", "sh.688009"]:
            rs = bs.query_history_k_data_plus(
                symbol,
                "date,code,close,tradestatus",
                start_date=date_text,
                end_date=date_text,
                frequency="d",
                adjustflag="2",
            )
            if getattr(rs, "error_code", "0") != "0":
                continue
            while rs.next():
                row = dict(zip(rs.fields, rs.get_row_data()))
                close_text = str(row.get("close", "")).strip()
                if row.get("date") == date_text and str(row.get("tradestatus", "")).strip() == "1" and close_text not in ["", "0", "0.0"]:
                    ready_symbols.append(symbol)
                    break
        if ready_symbols:
            return True, "已检测到当日行情：" + "、".join(ready_symbols)
        return False, "BaoStock 暂无当日日线"
    finally:
        try:
            bs.logout()
        except Exception:
            pass


def run_pipeline_fast(run_update=True, run_train=True, run_yaogu=True, run_filter=False):
    logs = []
    target_date = latest_available_target_date()
    update_skipped_not_ready = False

    if run_update:
        if is_output_current(MARKET_DATA_PATH, target_date):
            append_skip_log(logs, "更新行情", f"已是最新：{read_csv_max_date(MARKET_DATA_PATH)}，跳过行情更新。")
        else:
            ready, reason = quick_baostock_ready(target_date)
            if not ready:
                update_skipped_not_ready = True
                append_skip_log(logs, "更新行情", f"{reason}，未启动耗时更新。")
            else:
                append_skip_log(logs, "更新行情预检", reason)
                logs.extend(run_pipeline(run_update=True, run_train=False, run_yaogu=False, run_filter=False))

    if run_train:
        if update_skipped_not_ready:
            append_skip_log(logs, "训练模型", "行情未更新，跳过训练。")
        elif is_output_current(SIGNAL_PATH, target_date):
            append_skip_log(logs, "训练模型", f"信号已是最新：{read_csv_max_date(SIGNAL_PATH)}，跳过训练。")
        else:
            code, out, err = run_python_script(TRAIN_SCRIPT)
            logs.append(("训练模型", code, out, err))

    if run_yaogu:
        if update_skipped_not_ready:
            append_skip_log(logs, "生成妖股V3", "行情未更新，跳过妖股V3。")
        elif is_output_current(YAOGU_PATH, target_date):
            append_skip_log(logs, "生成妖股V3", f"妖股V3已是最新：{read_csv_max_date(YAOGU_PATH)}，跳过生成。")
        else:
            code, out, err = run_python_script(YAOGU_SCRIPT)
            logs.append(("生成妖股V3", code, out, err))

        signal_date_now = read_csv_max_date(SIGNAL_PATH)
        yaogu_date_now = read_csv_max_date(YAOGU_PATH)
        if (
            not update_skipped_not_ready
            and yaogu_date_now
            and (not signal_date_now or pd.to_datetime(signal_date_now, errors="coerce") < pd.to_datetime(yaogu_date_now, errors="coerce"))
        ):
            code, out, err = run_python_script(SYNC_LATEST_SCRIPT)
            logs.append(("同步正式信号", code, out, err))

    if run_filter:
        code, out, err = run_python_script(FILTER_SCRIPT)
        logs.append(("刷新优质池", code, out, err))

    if not logs:
        append_skip_log(logs, "一键流水线", f"已是最新：{target_date}")
    return logs


def refresh_current_day_side_outputs(target_date):
    if not target_date:
        return []

    refresh_key = f"side_outputs_refreshed_{target_date}"
    if st.session_state.get(refresh_key):
        return []

    logs = []

    def add_log(name, status, message=""):
        logs.append({"name": name, "status": status, "message": message})

    yaogu_daily_date = read_json_date(YAOGU_DAILY_SUMMARY_PATH) or read_csv_max_date(YAOGU_DAILY_TOP10_PATH)
    if not is_date_current(yaogu_daily_date, target_date):
        result = subprocess.run(
            [sys.executable, YAOGU_DAILY_SCRIPT, "--date", target_date],
            capture_output=True,
            text=True,
        )
        message = result.stdout[-800:] if result.returncode == 0 else (result.stderr or result.stdout)[-800:]
        add_log("妖股Top10", "ok" if result.returncode == 0 else "error", message)

    market_intel_date = read_json_date(MARKET_INTEL_LATEST_PATH)
    if not is_date_current(market_intel_date, target_date):
        result = subprocess.run(
            [sys.executable, MARKET_INTEL_SCRIPT, "--date", target_date],
            capture_output=True,
            text=True,
        )
        message = result.stdout[-800:] if result.returncode == 0 else (result.stderr or result.stdout)[-800:]
        add_log("每日市场情报", "ok" if result.returncode == 0 else "error", message)

    sector_rotation_date = read_csv_max_date(SECTOR_ROTATION_LATEST_PATH)
    if not is_date_current(sector_rotation_date, target_date):
        result = subprocess.run(
            [sys.executable, SECTOR_ROTATION_SCRIPT],
            capture_output=True,
            text=True,
        )
        message = result.stdout[-800:] if result.returncode == 0 else (result.stderr or result.stdout)[-800:]
        add_log("板块轮动", "ok" if result.returncode == 0 else "error", message)

    global_risk_date = read_json_date(GLOBAL_RISK_JSON_PATH) or read_csv_max_date(GLOBAL_RISK_CSV_PATH)
    if not is_date_current(global_risk_date, target_date):
        try:
            from global_risk_appetite import generate_global_risk_appetite

            out_df, summary = generate_global_risk_appetite()
            if out_df.empty:
                add_log("全球风险偏好", "error", "生成结果为空")
            else:
                add_log("全球风险偏好", "ok", f"{summary.get('date', '')} {summary.get('stage', '')} {summary.get('score', '')}")
        except Exception as exc:
            add_log("全球风险偏好", "error", str(exc))

    us_overnight_date = read_csv_max_date(US_OVERNIGHT_PATH)
    if not is_date_current(us_overnight_date, target_date):
        try:
            from us_daily_report_module import generate_us_daily_report

            _, _, index_df, sector_df, mega_df = generate_us_daily_report()
            out_df, summary = build_us_overnight_signal(index_df, sector_df, mega_df)
            if out_df.empty:
                add_log("美股隔夜", "error", "生成结果为空")
            else:
                US_OVERNIGHT_PATH.parent.mkdir(parents=True, exist_ok=True)
                out_df.to_csv(US_OVERNIGHT_PATH, index=False, encoding="utf-8-sig")
                sync_csv(US_OVERNIGHT_PATH)
                add_log("美股隔夜", "ok", f"{summary.get('date', '')} {summary.get('stage', '')} {summary.get('score', '')}")
        except Exception as exc:
            add_log("美股隔夜", "error", str(exc))

    st.session_state[refresh_key] = True
    st.session_state["side_outputs_refresh_logs"] = logs
    return logs


def normalize_symbol(s):
    s = str(s)
    s = s.replace("sh.", "").replace("sz.", "")
    s = s.replace(".SH", "").replace(".SZ", "")
    s = s.replace(".0", "")
    return s.zfill(6)[-6:]


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def normalize(df):
    df = df.copy()
    col = pick_col(df, ["symbol", "code", "股票代码", "证券代码", "ts_code"])
    if col is None:
        st.error(f"文件缺少股票代码列，当前列名：{list(df.columns)}")
        st.stop()
    df["symbol"] = df[col].apply(normalize_symbol)
    return df


def to_number(df, cols):
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def merge_meta(df):
    df = normalize(df)

    rename = {}
    name_col = pick_col(df, ["stock_name", "股票名称", "名称", "name", "证券简称"])
    industry_col = pick_col(df, ["industry", "所属行业", "申万行业", "行业", "sw_industry"])
    board_col = pick_col(df, ["board", "板块", "市场板块", "上市板", "market"])
    themes_col = pick_col(df, ["themes", "概念板块", "题材", "概念", "concepts"])

    if name_col and name_col != "stock_name":
        rename[name_col] = "stock_name"
    if industry_col and industry_col != "industry":
        rename[industry_col] = "industry"
    if board_col and board_col != "board":
        rename[board_col] = "board"
    if themes_col and themes_col != "themes":
        rename[themes_col] = "themes"

    if rename:
        df = df.rename(columns=rename)

    meta = safe_read(META_PATH)
    if meta is not None and not meta.empty:
        meta = normalize(meta)

        mrename = {}
        m_name = pick_col(meta, ["stock_name", "股票名称", "名称", "name", "证券简称"])
        m_industry = pick_col(meta, ["industry", "所属行业", "申万行业", "行业", "sw_industry"])
        m_board = pick_col(meta, ["board", "板块", "市场板块", "上市板", "market"])
        m_themes = pick_col(meta, ["themes", "概念板块", "题材", "概念", "concepts"])

        if m_name and m_name != "stock_name":
            mrename[m_name] = "stock_name"
        if m_industry and m_industry != "industry":
            mrename[m_industry] = "industry"
        if m_board and m_board != "board":
            mrename[m_board] = "board"
        if m_themes and m_themes != "themes":
            mrename[m_themes] = "themes"

        if mrename:
            meta = meta.rename(columns=mrename)

        keep = [c for c in ["symbol", "stock_name", "industry", "board", "themes"] if c in meta.columns]
        meta = meta[keep].drop_duplicates("symbol")

        df = df.merge(meta, on="symbol", how="left", suffixes=("", "_meta"))

        for col in ["stock_name", "industry", "board", "themes"]:
            meta_col = f"{col}_meta"
            if col not in df.columns:
                df[col] = np.nan
            if meta_col in df.columns:
                bad = df[col].isna() | df[col].astype(str).isin(["", "未知", "其他", "nan", "None"])
                df.loc[bad, col] = df.loc[bad, meta_col]
                df = df.drop(columns=[meta_col])

    defaults = {
        "stock_name": "",
        "industry": "其他",
        "board": "未知",
        "themes": "其他",
    }

    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].fillna(default).astype(str)
        df.loc[df[col].isin(["", "nan", "None"]), col] = default

    df["display_name"] = df["symbol"] + " " + df["stock_name"].astype(str)
    return df


def load_clean_symbols():
    clean = safe_read(CLEAN_POOL_PATH)
    if clean is None or clean.empty:
        return set()
    clean = normalize(clean)
    return set(clean["symbol"].tolist())


def get_num(row, col, default=0):
    try:
        v = row.get(col, default)
        if pd.isna(v):
            return default
        return float(v)
    except Exception:
        return default


def format_percent(x):
    try:
        x = float(x)
        if pd.isna(x):
            return "0.0%"
        if abs(x) <= 1:
            x *= 100
        return f"{x:.1f}%"
    except Exception:
        return "0.0%"


def format_score(value, total=100):
    try:
        value = float(value)
        if pd.isna(value):
            return f"N/A/{total}"
        return f"{value:.2f}/{total}"
    except Exception:
        return f"{value}/{total}"


def stock_change_class(value):
    try:
        value = float(value)
    except Exception:
        return "flat"
    if pd.isna(value) or value == 0:
        return "flat"
    return "up" if value > 0 else "down"


def parse_signed_number(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if not text:
        return np.nan
    text = text.replace("%", "").replace(",", "").replace("+", "")
    try:
        return float(text)
    except Exception:
        return np.nan


def is_signed_display_col(col):
    text = str(col).lower()
    keywords = [
        "涨跌", "涨幅", "收益", "均收", "回报", "斜率", "校准",
        "pct", "return", "change_rate", "change",
    ]
    return any(key in text for key in keywords)


def style_signed_numbers(df):
    if df is None or df.empty:
        return df

    color_cols = [col for col in df.columns if is_signed_display_col(col)]
    if not color_cols:
        return df

    def color_value(value):
        number = parse_signed_number(value)
        if pd.isna(number) or number == 0:
            return ""
        return "color: #ef4444; font-weight: 700;" if number > 0 else "color: #22c55e; font-weight: 700;"

    try:
        return df.style.map(color_value, subset=color_cols)
    except AttributeError:
        return df.style.applymap(color_value, subset=color_cols)


def render_dataframe(df, **kwargs):
    st.dataframe(style_signed_numbers(df), **kwargs)


# =========================
# 数据准备
# =========================

def prepare_signal_df(raw):
    df = merge_meta(raw)
    num_cols = [
        "close", "pct_change", "rainbow_score", "main_force_score",
        "pred_label", "prob_up", "prob_down", "model_score",
        "turnover", "volume_ratio_v3", "pct_5d", "pct_10d", "pct_20d",
        "limit_up_days", "连板数", "涨停天数",
    ]
    df = to_number(df, num_cols)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    else:
        df["date"] = pd.Timestamp.today().normalize()

    clean_symbols = load_clean_symbols()
    df["is_clean_pool"] = df["symbol"].isin(clean_symbols) if clean_symbols else False

    def status(row):
        model_score = get_num(row, "model_score")
        prob_up = get_num(row, "prob_up")
        prob_down = get_num(row, "prob_down")
        rainbow = get_num(row, "rainbow_score")
        main_force = get_num(row, "main_force_score")
        pred = get_num(row, "pred_label")
        pct = get_num(row, "pct_change")

        if model_score >= 60 and prob_up >= 0.6 and rainbow >= 80 and main_force >= 60 and pred == 1:
            return "强买观察"
        if pred == -1 or prob_down >= 0.5 or pct <= -3:
            return "风险"
        if model_score >= 30 and rainbow >= 60:
            return "观察"
        return "弱"

    df["signal_status"] = df.apply(status, axis=1)
    return df.sort_values("model_score", ascending=False).reset_index(drop=True)


def prepare_yaogu_df(raw):
    df = merge_meta(raw)
    num_cols = [
        "close", "pct_change", "turnover", "rainbow_score", "main_force_score",
        "model_score", "prob_up", "prob_down", "pred_label",
        "volume_ratio_v3", "pct_5d", "pct_10d", "pct_20d",
        "yaogu_v3_score", "yaogu_v3_raw_score", "yaogu_v3_risk",
        "limit_up_days", "连板数", "涨停天数",
    ]
    df = to_number(df, num_cols)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    else:
        df["date"] = pd.Timestamp.today().normalize()

    clean_symbols = load_clean_symbols()
    df["is_clean_pool"] = df["symbol"].isin(clean_symbols) if clean_symbols else False

    if "yaogu_v3_score" in df.columns:
        df = df.sort_values("yaogu_v3_score", ascending=False)

    return df.reset_index(drop=True)


def build_core_score(df):
    df = df.copy()
    for c in ["model_score", "rainbow_score", "main_force_score", "pct_change", "yaogu_v3_score"]:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    df["core_score"] = (
        df["model_score"].clip(0, 100) * 0.30
        + df["rainbow_score"].clip(0, 100) * 0.25
        + df["main_force_score"].clip(0, 100) * 0.20
        + df["yaogu_v3_score"].clip(0, 100) * 0.20
        + df["pct_change"].clip(-10, 20) * 0.05
    )
    return df.sort_values("core_score", ascending=False).reset_index(drop=True)


def score_bucket(value):
    try:
        v = float(value)
    except Exception:
        return "未知"
    if pd.isna(v):
        return "未知"
    if v < 30:
        return "0-30"
    if v < 50:
        return "30-50"
    if v < 70:
        return "50-70"
    if v < 85:
        return "70-85"
    return "85+"


def normalize_review_frame(df):
    df = df.copy()

    if "next_return_pct" not in df.columns and "real_return_pct" in df.columns:
        df["next_return_pct"] = df["real_return_pct"]
    if "prediction_date" not in df.columns:
        if "pick_date" in df.columns:
            df["prediction_date"] = df["pick_date"]
        elif "archive_date" in df.columns:
            df["prediction_date"] = df["archive_date"]

    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].apply(normalize_symbol)

    df = to_number(
        df,
        [
            "next_return_pct",
            "model_score",
            "rainbow_score",
            "main_force_score",
            "yaogu_v3_score",
            "core_score",
            "leader_score",
        ],
    )

    if "hit" not in df.columns:
        df["hit"] = df["next_return_pct"] > 0
    else:
        hit_text = df["hit"].astype(str).str.lower()
        df["hit"] = hit_text.isin(["true", "1", "yes", "y"])

    for col, default in [("industry", "其他"), ("signal_status", "未知")]:
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].fillna(default).astype(str)
        df.loc[df[col].isin(["", "nan", "None"]), col] = default

    if "model_score" in df.columns:
        df["model_score_bucket"] = df["model_score"].apply(score_bucket)

    return df.dropna(subset=["next_return_pct"])


@st.cache_data(show_spinner=False)
def load_review_history_cached(review_version, review_dir_version):
    frames = []

    review = safe_read(REVIEW_PATH)
    if review is not None and not review.empty:
        frames.append(review)

    if REVIEW_DIR.exists():
        for path in sorted(REVIEW_DIR.glob("*.csv")):
            item = safe_read(path)
            if item is not None and not item.empty:
                frames.append(item)

    if not frames:
        return pd.DataFrame()

    history = pd.concat(frames, ignore_index=True, sort=False)
    history = normalize_review_frame(history)

    dedupe_cols = [c for c in ["prediction_date", "symbol", "review_date", "date_now"] if c in history.columns]
    if dedupe_cols:
        history = history.drop_duplicates(dedupe_cols, keep="last")

    return history.reset_index(drop=True)


def load_review_history():
    return load_review_history_cached(file_version(REVIEW_PATH), dir_csv_version(REVIEW_DIR))


def build_review_group_stats(history):
    if history.empty:
        return pd.DataFrame()

    rows = []
    global_hit = float(history["hit"].mean())
    global_return = float(history["next_return_pct"].mean())

    for group_type, col in [
        ("行业", "industry"),
        ("状态", "signal_status"),
        ("模型分区间", "model_score_bucket"),
    ]:
        if col not in history.columns:
            continue
        grouped = history.groupby(col, dropna=False)
        for key, group in grouped:
            n = len(group)
            if n == 0:
                continue
            hit_rate = float(group["hit"].mean())
            avg_return = float(group["next_return_pct"].mean())
            shrink = min(n / 20, 1)
            adjustment = ((hit_rate - global_hit) * 18 + (avg_return - global_return) * 1.2) * shrink
            rows.append(
                {
                    "维度": group_type,
                    "分组": key,
                    "样本数": n,
                    "命中率": hit_rate * 100,
                    "平均收益%": avg_return,
                    "复盘校准分": float(np.clip(adjustment, -12, 12)),
                }
            )

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values(["复盘校准分", "样本数"], ascending=[False, False]).reset_index(drop=True)


def apply_review_calibration(df, history):
    df = df.copy()
    df["review_adjustment"] = 0.0
    df["review_sample_count"] = 0
    df["review_hit_rate"] = np.nan
    df["review_avg_return"] = np.nan

    if "leader_score" not in df.columns:
        df["leader_score"] = 0
    base_score = pd.to_numeric(df["leader_score"], errors="coerce").fillna(0)

    if df.empty or history.empty:
        df["optimized_score"] = base_score
        return df, pd.DataFrame()

    stats = build_review_group_stats(history)
    if stats.empty:
        df["optimized_score"] = base_score
        return df, stats

    if "model_score" not in df.columns:
        df["model_score"] = 0
    df["model_score_bucket"] = df["model_score"].apply(score_bucket)

    weight_map = {"行业": 0.45, "状态": 0.35, "模型分区间": 0.20}
    col_map = {"行业": "industry", "状态": "signal_status", "模型分区间": "model_score_bucket"}

    for group_type, col in col_map.items():
        part = stats[stats["维度"] == group_type]
        if part.empty or col not in df.columns:
            continue

        adj_map = part.set_index("分组")["复盘校准分"].to_dict()
        n_map = part.set_index("分组")["样本数"].to_dict()
        hit_map = part.set_index("分组")["命中率"].to_dict()
        ret_map = part.set_index("分组")["平均收益%"].to_dict()

        key = df[col].fillna("未知").astype(str)
        df["review_adjustment"] += key.map(adj_map).fillna(0) * weight_map[group_type]
        df["review_sample_count"] += key.map(n_map).fillna(0).astype(int)

        missing_hit = df["review_hit_rate"].isna()
        df.loc[missing_hit, "review_hit_rate"] = key.map(hit_map)[missing_hit]
        missing_ret = df["review_avg_return"].isna()
        df.loc[missing_ret, "review_avg_return"] = key.map(ret_map)[missing_ret]

    df["review_adjustment"] = df["review_adjustment"].clip(-10, 10)
    df["optimized_score"] = base_score + df["review_adjustment"]
    return df.sort_values("optimized_score", ascending=False).reset_index(drop=True), stats


def add_next_day_risk_control(df):
    df = df.copy()
    if df.empty:
        return df

    numeric_cols = [
        "pct_change",
        "pct_5d",
        "pct_10d",
        "pct_20d",
        "turnover",
        "volume_ratio_v3",
        "big_up_count_10d",
        "limit_like_count_20d",
        "position_60d",
        "optimized_score",
    ]
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    risk = pd.Series(0.0, index=df.index)
    reasons = pd.Series("", index=df.index, dtype="object")

    def add_risk(mask, points, label):
        nonlocal risk, reasons
        risk = risk + np.where(mask, points, 0)
        reasons = reasons.mask(mask, reasons + np.where(reasons == "", label, "；" + label))

    add_risk(df["pct_5d"] >= 25, 35, "5日涨幅过大")
    add_risk(df["pct_10d"] >= 45, 35, "10日涨幅过大")
    add_risk(df["pct_20d"] >= 60, 25, "20日涨幅过大")
    add_risk((df["position_60d"] >= 0.9) & (df["pct_20d"] >= 40), 35, "高位加速")
    add_risk(df["pct_change"] >= 9.5, 18, "当日涨停/近涨停")
    add_risk((df["pct_change"] >= 5) & (df["volume_ratio_v3"] >= 2.5), 16, "放量大涨")
    add_risk(df["turnover"] >= 20, 20, "换手过高")
    add_risk(df["big_up_count_10d"] >= 2, 18, "近期多次大涨")
    add_risk(df["limit_like_count_20d"] >= 3, 15, "涨停基因过密")

    cool_mask = (
        df["pct_5d"].between(-8, 12)
        & df["pct_change"].between(-3, 4)
        & (df["volume_ratio_v3"] <= 1.5)
    )
    risk = risk - np.where(cool_mask, 8, 0)

    df["next_day_risk_score"] = pd.Series(risk, index=df.index).clip(lower=0, upper=100)
    df["next_day_risk_reason"] = reasons.replace("", "正常")
    df["next_day_risk_level"] = pd.cut(
        df["next_day_risk_score"],
        bins=[-0.1, 24, 49, 100],
        labels=["低", "中", "高"],
    ).astype(str)
    df["optimized_score"] = df["optimized_score"] - df["next_day_risk_score"] * 0.45

    return df.sort_values("optimized_score", ascending=False).reset_index(drop=True)


def add_execution_gate(df):
    if df.empty:
        return df

    df = df.copy()
    for col in ["optimized_score", "model_score", "yaogu_v3_score", "next_day_risk_score", "pred_label"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    can_trade = (
        (df["optimized_score"] >= 55)
        & (df["model_score"] >= 30)
        & (df["yaogu_v3_score"] >= 50)
        & (df["next_day_risk_score"] <= 35)
        & (df["pred_label"] == 1)
    )
    watch = (
        ~can_trade
        & (df["optimized_score"] >= 35)
        & (df["next_day_risk_score"] <= 49)
        & (df["pred_label"] >= 0)
    )

    df["执行等级"] = np.select(
        [can_trade, watch],
        ["可交易", "观察"],
        default="不建议",
    )

    reason = np.select(
        [
            df["pred_label"] < 0,
            df["model_score"] < 20,
            df["next_day_risk_score"] > 49,
            df["optimized_score"] < 35,
        ],
        [
            "模型预测偏空",
            "模型分过低",
            "隔日风险过高",
            "综合分不足",
        ],
        default="等待确认",
    )
    df["执行过滤原因"] = reason
    return df


# =========================
# 核心模块 1：一键流水线
# =========================

def run_pipeline(run_update=True, run_train=True, run_yaogu=True, run_filter=False):
    jobs = []
    if run_update:
        jobs.append(("更新行情", UPDATE_SCRIPT))
    if run_train:
        jobs.append(("训练模型", TRAIN_SCRIPT))
    if run_yaogu:
        jobs.append(("生成妖股V3", YAOGU_SCRIPT))
        jobs.append(("同步正式信号", SYNC_LATEST_SCRIPT))
    if run_filter:
        jobs.append(("刷新优质池", FILTER_SCRIPT))

    logs = []
    for name, script in jobs:
        if not os.path.exists(script):
            logs.append((name, 1, "", f"找不到 {script}"))
            continue
        code, out, err = run_python_script(script)
        logs.append((name, code, out, err))
    return logs


# =========================
# 核心模块 2：主线识别
# =========================

def identify_mainlines(df):
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    for c in ["model_score", "rainbow_score", "main_force_score", "pct_change", "yaogu_v3_score", "core_score"]:
        if c not in work.columns:
            work[c] = 0
        work[c] = pd.to_numeric(work[c], errors="coerce").fillna(0)

    group_col = "industry"
    grouped = work.groupby(group_col, dropna=False).agg(
        股票数量=("symbol", "count"),
        平均综合分=("core_score", "mean"),
        平均模型分=("model_score", "mean"),
        平均趋势分=("rainbow_score", "mean"),
        平均主力分=("main_force_score", "mean"),
        平均涨跌幅=("pct_change", "mean"),
        强候选数=("signal_status", lambda s: (s == "强买观察").sum() if s is not None else 0),
        风险数=("signal_status", lambda s: (s == "风险").sum() if s is not None else 0),
    ).reset_index().rename(columns={group_col: "主线"})

    grouped["主线强度"] = (
        grouped["平均综合分"] * 0.45
        + grouped["平均趋势分"] * 0.20
        + grouped["平均主力分"] * 0.20
        + grouped["强候选数"] * 3
        - grouped["风险数"] * 1.5
    )

    def stage(row):
        if row["主线强度"] >= 75 and row["强候选数"] >= 2:
            return "主升"
        if row["主线强度"] >= 55:
            return "加强"
        if row["主线强度"] >= 40:
            return "轮动"
        return "弱"

    grouped["状态"] = grouped.apply(stage, axis=1)
    grouped = grouped.sort_values("主线强度", ascending=False)
    return grouped.round(2)


# =========================
# 核心模块 3：龙头识别
# =========================

def identify_leaders(df):
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    for c in ["core_score", "model_score", "rainbow_score", "main_force_score", "pct_change", "yaogu_v3_score"]:
        if c not in work.columns:
            work[c] = 0
        work[c] = pd.to_numeric(work[c], errors="coerce").fillna(0)

    work["leader_score"] = (
        work["core_score"] * 0.45
        + work["yaogu_v3_score"] * 0.25
        + work["main_force_score"] * 0.15
        + work["pct_change"].clip(-10, 20) * 0.15
    )

    def leader_type(row):
        symbol = str(row.get("symbol", ""))
        pct = get_num(row, "pct_change")
        yaogu = get_num(row, "yaogu_v3_score")
        main_force = get_num(row, "main_force_score")
        rainbow = get_num(row, "rainbow_score")

        if symbol.startswith("688") or symbol.startswith("300"):
            if yaogu >= 80:
                return "20cm妖股候选"
            return "20cm趋势候选"
        if pct >= 9.5:
            return "涨停龙头候选"
        if rainbow >= 85 and main_force >= 75:
            return "趋势龙头候选"
        return "核心候选"

    work["龙头类型"] = work.apply(leader_type, axis=1)
    return work.sort_values("leader_score", ascending=False).reset_index(drop=True)


# =========================
# 核心模块 4：连板梯队雏形
# =========================

def build_limit_up_ladder(df):
    if df.empty:
        return pd.DataFrame()

    work = df.copy()

    # 如果数据里有真实连板字段，优先使用；否则用涨跌幅估算
    ladder_col = None
    for c in ["limit_up_days", "连板数", "涨停天数"]:
        if c in work.columns:
            ladder_col = c
            break

    if ladder_col:
        work["ladder"] = pd.to_numeric(work[ladder_col], errors="coerce").fillna(0).astype(int)
    else:
        pct = pd.to_numeric(work.get("pct_change", 0), errors="coerce").fillna(0)
        work["ladder"] = np.where(pct >= 19.5, 1, np.where(pct >= 9.5, 1, 0))

    hot = work[work["ladder"] > 0].copy()
    if hot.empty:
        return pd.DataFrame(columns=["梯队", "股票数量", "代表股票"])

    out = (
        hot.groupby("ladder")
        .agg(
            股票数量=("symbol", "count"),
            代表股票=("display_name", lambda s: "、".join(s.astype(str).head(8))),
        )
        .reset_index()
        .sort_values("ladder", ascending=False)
    )
    out["梯队"] = out["ladder"].astype(int).astype(str) + "板"
    return out[["梯队", "股票数量", "代表股票"]]


# =========================
# 核心模块 5：自动日报
# =========================

def generate_daily_report(signal_df, leader_df, mainline_df, ladder_df, emotion, retail_radar=None, global_risk=None):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    date_text = pd.to_datetime(signal_df["date"].max()).strftime("%Y-%m-%d") if not signal_df.empty else datetime.now().strftime("%Y-%m-%d")
    path_md = REPORT_DIR / f"{date_text}_daily_report.md"

    top_mainlines = mainline_df.head(5) if not mainline_df.empty else pd.DataFrame()
    top_leaders = leader_df.head(10) if not leader_df.empty else pd.DataFrame()

    lines = []
    lines.append(f"# A股交易日报 - {date_text}")
    lines.append("")
    lines.append("## 一、市场状态")
    lines.append(f"- 市场阶段：{emotion.get('stage', '未知')}")
    lines.append(f"- 情绪分：{emotion.get('score', 0)}/100")
    lines.append(f"- 短线情绪：{emotion.get('short_stage', '未知')}（{emotion.get('short_score', 0)}/100）")
    lines.append(f"- 上涨占比：{emotion.get('rise_ratio', 0)}%")
    lines.append(f"- 隔日高风险占比：{emotion.get('high_risk_ratio', 0)}%")
    lines.append(f"- 强候选数量：{emotion.get('strong', 0)}")
    lines.append(f"- 风险票数量：{emotion.get('risk', 0)}")
    lines.append(f"- 最热行业：{emotion.get('hot_industry', '未知')}")
    lines.append(f"- 建议：{emotion.get('advice', '')}")
    if retail_radar:
        lines.append("")
        lines.append("### 散户情绪雷达")
        lines.append(f"- 散户阶段：{retail_radar.get('stage', '未知')}，散户温度：{retail_radar.get('score', 0)}/100")
        lines.append(f"- 追涨热度：{retail_radar.get('chase_heat', 0)}/100，亏钱效应：{retail_radar.get('loss_effect', 0)}/100")
        lines.append(f"- 参与广度：{retail_radar.get('participation', 0)}/100，拥挤风险：{retail_radar.get('crowding', 0)}/100")
        lines.append(f"- 风险等级：{retail_radar.get('risk_level', '未知')}，建议：{retail_radar.get('advice', '')}")
    if global_risk:
        lines.append("")
        lines.append("### 全球风险偏好")
        lines.append(f"- 全球阶段：{global_risk.get('stage', '未知')}，风险偏好评分：{global_risk.get('score', 0)}/100")
        lines.append(f"- 上涨扩散：{global_risk.get('positive_ratio', 0)}%，有效样本：{global_risk.get('sample_count', 0)}/6")
        lines.append(f"- 建议：{global_risk.get('advice', '')}")
    lines.append("")

    lines.append("## 二、主线方向")
    if top_mainlines.empty:
        lines.append("- 暂无主线数据")
    else:
        for _, r in top_mainlines.iterrows():
            lines.append(
                f"- {r['主线']}：状态={r['状态']}，主线强度={r['主线强度']}，"
                f"强候选={r['强候选数']}，平均涨跌幅={r['平均涨跌幅']}%"
            )
    lines.append("")

    lines.append("## 三、龙头候选")
    if top_leaders.empty:
        lines.append("- 暂无龙头候选")
    else:
        for _, r in top_leaders.iterrows():
            lines.append(
                f"- {r.get('display_name','')}：{r.get('龙头类型','')}，"
                f"leader_score={get_num(r, 'leader_score'):.2f}，"
                f"行业={r.get('industry','')}，涨跌幅={get_num(r, 'pct_change'):.2f}%"
            )
    lines.append("")

    lines.append("## 四、连板梯队")
    if ladder_df.empty:
        lines.append("- 暂无涨停/连板数据；如果需要精确连板，需要接入涨停板历史数据。")
    else:
        for _, r in ladder_df.iterrows():
            lines.append(f"- {r['梯队']}：{r['股票数量']}只，代表：{r['代表股票']}")
    lines.append("")

    lines.append("## 五、明日观察")
    lines.append("- 优先观察主线强度是否延续。")
    lines.append("- 高分个股只做低吸观察，不追一致高开。")
    lines.append("- 如果风险票明显增加，降低仓位。")
    lines.append("")
    lines.append("> 仅用于研究和复盘，不构成投资建议。")

    path_md.write_text("\n".join(lines), encoding="utf-8")
    return path_md


# =========================
# 复盘存档
# =========================

def save_today_predictions(df, limit=30):
    DAILY_SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
    if df.empty:
        return None
    last_date = pd.to_datetime(df["date"].max()).strftime("%Y-%m-%d")
    path = DAILY_SIGNAL_DIR / f"{last_date}_predictions.csv"
    df.head(limit).to_csv(path, index=False, encoding="utf-8-sig")
    sync_csv(path, table="prediction_archives", key_cols=["date", "symbol"], replace=False)
    return path


def available_archives():
    if not DAILY_SIGNAL_DIR.exists():
        return []
    return sorted(DAILY_SIGNAL_DIR.glob("*_predictions.csv"), reverse=True)


def query_review_prices_from_db(symbols, after_date):
    if pd.isna(after_date) or not DB_PATH.exists():
        return pd.DataFrame()

    symbols = sorted({normalize_symbol(symbol) for symbol in symbols if str(symbol).strip()})
    if not symbols:
        return pd.DataFrame()

    placeholders = ",".join("?" for _ in symbols)
    sql = f"""
        SELECT symbol, close, pct_change, date
        FROM market_daily
        WHERE date > ? AND symbol IN ({placeholders})
        ORDER BY symbol, date
    """
    params = [pd.to_datetime(after_date).strftime("%Y-%m-%d"), *symbols]

    try:
        with sqlite3.connect(DB_PATH) as conn:
            market = pd.read_sql_query(sql, conn, params=params, dtype=str)
    except Exception:
        return pd.DataFrame()

    if market.empty:
        return market

    market = normalize(market)
    market = to_number(market, ["close", "pct_change"])
    market["date"] = pd.to_datetime(market["date"], errors="coerce")
    return market.dropna(subset=["date"]).drop_duplicates("symbol", keep="first")


def review_archive(archive_path, current_df):
    old = safe_read(archive_path)
    if old is None or old.empty:
        return pd.DataFrame()

    old_date = archive_path.name.replace("_predictions.csv", "")
    old_date_ts = pd.to_datetime(old_date, errors="coerce")

    old = merge_meta(old)
    old_symbols = set(old["symbol"].dropna().astype(str))

    def build_review_prices_from_history():
        market = query_review_prices_from_db(old_symbols, old_date_ts)
        if market.empty:
            market = safe_read(MARKET_DATA_PATH)
        if market is None or market.empty or pd.isna(old_date_ts):
            return pd.DataFrame()

        market = normalize(market)
        market = to_number(market, ["close", "pct_change"])
        if "date" not in market.columns:
            return pd.DataFrame()

        market["date"] = pd.to_datetime(market["date"], errors="coerce")
        market = market[
            market["symbol"].isin(old_symbols)
            & market["date"].notna()
            & (market["date"] > old_date_ts)
        ]
        if market.empty:
            return pd.DataFrame()

        keep = [c for c in ["symbol", "close", "pct_change", "date"] if c in market.columns]
        market = market[keep].sort_values(["symbol", "date"])
        return market.drop_duplicates("symbol", keep="first")

    cur = build_review_prices_from_history()
    review_source = "完整历史行情"

    if cur.empty:
        if current_df is None or current_df.empty:
            cur = pd.DataFrame(columns=["symbol", "close", "pct_change", "date"])
        else:
            cur = normalize(current_df)
            cur = to_number(cur, ["close", "pct_change"])
            if "date" in cur.columns:
                cur["date"] = pd.to_datetime(cur["date"], errors="coerce")
                if not pd.isna(old_date_ts):
                    cur = cur[cur["date"] > old_date_ts]
            cur_keep = [c for c in ["symbol", "close", "pct_change", "date"] if c in cur.columns]
            cur = cur[cur_keep].drop_duplicates("symbol", keep="last")
        review_source = "当前信号文件"

    old = to_number(old, ["close", "model_score", "rainbow_score", "main_force_score", "yaogu_v3_score", "core_score"])

    merged = old.merge(cur, on="symbol", how="left", suffixes=("_pred", "_now"))

    if "pct_change_now" in merged.columns:
        merged["next_return_pct"] = pd.to_numeric(merged["pct_change_now"], errors="coerce")
        merged["return_calc_method"] = "next_day_pct_change"
    else:
        merged["next_return_pct"] = np.nan
        merged["return_calc_method"] = "missing_pct_change"

    close_return = pd.Series(np.nan, index=merged.index)
    if "close_pred" in merged.columns and "close_now" in merged.columns:
        close_return = (
            pd.to_numeric(merged["close_now"], errors="coerce")
            / pd.to_numeric(merged["close_pred"], errors="coerce")
            - 1
        ) * 100
        missing_pct = merged["next_return_pct"].isna()
        merged.loc[missing_pct, "next_return_pct"] = close_return.loc[missing_pct]
        merged.loc[missing_pct, "return_calc_method"] = "close_ratio_fallback"
    merged["close_ratio_return_pct"] = close_return

    merged["hit"] = merged["next_return_pct"] > 0
    merged["big_win"] = merged["next_return_pct"] >= 5
    merged["big_loss"] = merged["next_return_pct"] <= -5

    REVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged["prediction_date"] = old_date
    merged["review_date"] = datetime.now().strftime("%Y-%m-%d")
    merged["review_source"] = review_source

    old_review = safe_read(REVIEW_PATH)
    if old_review is not None and not old_review.empty:
        old_review = normalize_review_frame(old_review)
        new_keys = set(zip(merged["prediction_date"].astype(str), merged["symbol"].astype(str)))
        keep_mask = ~old_review.apply(
            lambda row: (str(row.get("prediction_date", "")), str(row.get("symbol", ""))) in new_keys,
            axis=1,
        )
        out = pd.concat([old_review[keep_mask], merged], ignore_index=True, sort=False)
    else:
        out = merged.copy()

    out.to_csv(REVIEW_PATH, index=False, encoding="utf-8-sig")

    return merged


# =========================
# 市场情绪
# =========================

def market_emotion(df, leader_df=None):
    if df.empty:
        return {
            "stage": "无数据",
            "score": 0,
            "short_score": 0,
            "short_stage": "无数据",
            "strong": 0,
            "risk": 0,
            "rise_ratio": 0,
            "big_up": 0,
            "big_down": 0,
            "high_risk_ratio": 0,
            "hot_industry": "无",
            "advice": "请先生成信号数据。",
        }

    df = df.copy()
    avg_model = float(df["model_score"].mean()) if "model_score" in df.columns else 0
    avg_rainbow = float(df["rainbow_score"].mean()) if "rainbow_score" in df.columns else 0
    avg_main = float(df["main_force_score"].mean()) if "main_force_score" in df.columns else 0

    strong = int((df["signal_status"] == "强买观察").sum()) if "signal_status" in df.columns else 0
    risk = int((df["signal_status"] == "风险").sum()) if "signal_status" in df.columns else 0

    score = round(avg_model * 0.45 + avg_rainbow * 0.35 + avg_main * 0.20, 2)

    pct = pd.to_numeric(df.get("pct_change", 0), errors="coerce").fillna(0)
    rise_ratio = float((pct > 0).mean() * 100) if len(pct) else 0
    avg_pct = float(pct.mean()) if len(pct) else 0
    big_up = int((pct >= 5).sum())
    big_down = int((pct <= -3).sum())

    high_risk_ratio = 0.0
    if leader_df is not None and not leader_df.empty and "next_day_risk_score" in leader_df.columns:
        risk_score = pd.to_numeric(leader_df["next_day_risk_score"], errors="coerce").fillna(0)
        high_risk_ratio = float((risk_score >= 50).mean() * 100) if len(risk_score) else 0

    short_score = (
        rise_ratio * 0.35
        + np.clip(avg_pct + 3, 0, 6) / 6 * 25
        + np.clip(big_up / max(len(df), 1) * 100, 0, 20)
        - np.clip(big_down / max(len(df), 1) * 100, 0, 25)
        - high_risk_ratio * 0.20
    )
    short_score = round(float(np.clip(short_score, 0, 100)), 2)

    if short_score >= 65 and high_risk_ratio < 25:
        short_stage = "短线强"
    elif short_score >= 45:
        short_stage = "短线分化"
    elif high_risk_ratio >= 35:
        short_stage = "高位退潮"
    else:
        short_stage = "短线弱"

    if score >= 65 and strong >= 5:
        stage = "进攻期"
        advice = "可以关注核心主线低吸机会，但不能追一致高潮。"
    elif score >= 45:
        stage = "修复/观察"
        advice = "轻仓试错，等待板块和个股共振。"
    else:
        stage = "防守期"
        advice = "控制仓位，优先保护本金。"

    hot_industry = "其他"
    if "industry" in df.columns and "model_score" in df.columns:
        tmp = df.groupby("industry")["model_score"].mean().sort_values(ascending=False)
        if not tmp.empty:
            hot_industry = str(tmp.index[0])

    return {
        "stage": stage,
        "score": score,
        "short_score": short_score,
        "short_stage": short_stage,
        "strong": strong,
        "risk": risk,
        "rise_ratio": round(rise_ratio, 1),
        "avg_pct": round(avg_pct, 2),
        "big_up": big_up,
        "big_down": big_down,
        "high_risk_ratio": round(high_risk_ratio, 1),
        "hot_industry": hot_industry,
        "advice": advice,
    }


@st.cache_data(show_spinner=False)
def build_base_market_context(active_signal_path_text, active_signal_version, yaogu_version, use_preclose_snapshot):
    raw_signal = safe_read(active_signal_path_text)
    if raw_signal is None or raw_signal.empty:
        return pd.DataFrame(), "", pd.DataFrame(), "", pd.DataFrame(), "无数据", pd.DataFrame(), {}

    signal_df = prepare_signal_df(raw_signal)
    signal_date = infer_df_trade_date(signal_df)

    yaogu_raw = safe_read(YAOGU_PATH)
    yaogu_df = prepare_yaogu_df(yaogu_raw) if yaogu_raw is not None and not yaogu_raw.empty else pd.DataFrame()
    yaogu_date = infer_df_trade_date(yaogu_df)

    if use_preclose_snapshot:
        base_df = signal_df.copy()
        active_data_label = "尾盘快照"
    elif not yaogu_df.empty:
        base_df = yaogu_df.copy()
        active_data_label = "妖股V3"
        if "signal_status" in signal_df.columns:
            sig_keep = signal_df[["symbol", "signal_status"]].drop_duplicates("symbol")
            base_df = base_df.merge(sig_keep, on="symbol", how="left")
    else:
        base_df = signal_df.copy()
        active_data_label = "收盘信号"

    base_df = build_core_score(base_df)
    leader_df = identify_leaders(base_df)
    emotion = market_emotion(base_df, leader_df)
    return signal_df, signal_date, yaogu_df, yaogu_date, base_df, active_data_label, leader_df, emotion


@st.cache_data(show_spinner=False)
def build_emotion_trend(days=60, market_version=None):
    data = safe_read(MARKET_DATA_PATH)
    if data is None or data.empty or "date" not in data.columns:
        return pd.DataFrame()

    data = to_number(data, ["pct_change", "rainbow_score", "main_force_score"])
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"])
    if data.empty:
        return pd.DataFrame()

    rows = []
    for date_value, group in data.groupby("date"):
        pct = pd.to_numeric(group.get("pct_change", 0), errors="coerce").fillna(0)
        rainbow = pd.to_numeric(group.get("rainbow_score", 0), errors="coerce").fillna(0)
        main_force = pd.to_numeric(group.get("main_force_score", 0), errors="coerce").fillna(0)

        rise_ratio = float((pct > 0).mean() * 100) if len(group) else 0
        avg_pct = float(pct.mean()) if len(group) else 0
        big_up = int((pct >= 5).sum())
        big_down = int((pct <= -3).sum())

        emotion_score = float(rainbow.mean() * 0.45 + main_force.mean() * 0.30 + rise_ratio * 0.25)
        short_score = (
            rise_ratio * 0.40
            + np.clip(avg_pct + 3, 0, 6) / 6 * 30
            + np.clip(big_up / max(len(group), 1) * 100, 0, 20)
            - np.clip(big_down / max(len(group), 1) * 100, 0, 25)
        )

        rows.append(
            {
                "date": date_value,
                "情绪分": round(float(np.clip(emotion_score, 0, 100)), 2),
                "短线分": round(float(np.clip(short_score, 0, 100)), 2),
                "上涨占比%": round(rise_ratio, 1),
                "平均涨跌%": round(avg_pct, 2),
                "强涨数": big_up,
                "大跌数": big_down,
                "样本数": int(len(group)),
            }
        )

    trend = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    trend["情绪MA3"] = trend["情绪分"].rolling(3).mean().round(2)
    trend["情绪MA5"] = trend["情绪分"].rolling(5).mean().round(2)
    trend["短线MA3"] = trend["短线分"].rolling(3).mean().round(2)
    trend["3日斜率"] = (trend["情绪MA3"] - trend["情绪MA3"].shift(3)).round(2)

    def trend_state(row):
        slope = row.get("3日斜率")
        ma3 = row.get("情绪MA3")
        short_ma3 = row.get("短线MA3")
        if pd.isna(slope) or pd.isna(ma3):
            return "样本不足"
        if ma3 >= 65 and slope > 3:
            return "加速上行"
        if slope > 5:
            return "修复上行"
        if slope < -8 and short_ma3 < 35:
            return "退潮加速"
        if slope < -4:
            return "转弱下行"
        if ma3 < 35:
            return "低位震荡"
        return "震荡"

    trend["趋势状态"] = trend.apply(trend_state, axis=1)
    trend["date"] = trend["date"].dt.strftime("%Y-%m-%d")
    return trend.tail(days).reset_index(drop=True)


def build_retail_sentiment_radar(df, leader_df=None, emotion_trend_df=None, market_intel=None):
    empty_summary = {
        "stage": "无数据",
        "score": 0,
        "chase_heat": 0,
        "loss_effect": 0,
        "participation": 0,
        "speculation": 0,
        "crowding": 0,
        "risk_level": "未知",
        "advice": "请先生成信号数据。",
        "sample_count": 0,
    }
    empty = pd.DataFrame()
    if df is None or df.empty:
        return empty_summary, empty, empty, empty, empty

    work = df.copy()
    if leader_df is not None and not leader_df.empty:
        merge_cols = [
            c for c in [
                "symbol", "next_day_risk_score", "next_day_risk_level",
                "next_day_risk_reason", "optimized_score", "执行等级",
            ]
            if c in leader_df.columns
        ]
        if merge_cols and "symbol" in work.columns:
            work = work.merge(leader_df[merge_cols].drop_duplicates("symbol"), on="symbol", how="left")

    numeric_cols = [
        "pct_change", "pct_5d", "pct_10d", "pct_20d", "turnover", "volume_ratio_v3",
        "position_60d", "red_count_3d", "big_up_count_10d", "limit_like_count_20d",
        "yaogu_v3_score", "model_score", "rainbow_score", "main_force_score",
        "prob_up", "prob_down", "next_day_risk_score",
    ]
    for col in numeric_cols:
        if col not in work.columns:
            work[col] = 0
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0)

    sample_count = len(work)
    pct = work["pct_change"]

    rise_ratio = float((pct > 0).mean() * 100)
    red_3d_ratio = float((work["red_count_3d"] >= 2).mean() * 100)
    big_up_ratio = float((pct >= 5).mean() * 100)
    big_down_ratio = float((pct <= -3).mean() * 100)
    limit_like_ratio = float((work["limit_like_count_20d"] >= 1).mean() * 100)
    high_turnover_ratio = float((work["turnover"] >= 10).mean() * 100)
    volume_burst_ratio = float((work["volume_ratio_v3"] >= 2).mean() * 100)
    high_position_ratio = float((work["position_60d"] >= 0.85).mean() * 100)
    high_risk_ratio = float((work["next_day_risk_score"] >= 50).mean() * 100)
    weak_model_ratio = float(((work["prob_down"] >= 0.45) | (work["model_score"] < 20)).mean() * 100)

    participation = rise_ratio * 0.60 + red_3d_ratio * 0.25 + np.clip(pct.mean() + 3, 0, 6) / 6 * 15
    chase_heat = (
        big_up_ratio * 0.35
        + np.clip(work["pct_5d"].gt(15).mean() * 100, 0, 100) * 0.20
        + volume_burst_ratio * 0.20
        + high_turnover_ratio * 0.15
        + high_position_ratio * 0.10
    )
    loss_effect = (
        big_down_ratio * 0.35
        + high_risk_ratio * 0.30
        + weak_model_ratio * 0.20
        + np.clip(-pct.mean(), 0, 5) / 5 * 15
    )
    speculation = (
        np.clip(work["yaogu_v3_score"].mean(), 0, 100) * 0.45
        + limit_like_ratio * 0.25
        + big_up_ratio * 0.15
        + volume_burst_ratio * 0.15
    )
    crowding = (
        chase_heat * 0.35
        + high_position_ratio * 0.25
        + high_turnover_ratio * 0.20
        + high_risk_ratio * 0.20
    )

    trend_bonus = 0.0
    if emotion_trend_df is not None and not emotion_trend_df.empty:
        latest = emotion_trend_df.iloc[-1]
        slope = pd.to_numeric(pd.Series([latest.get("3日斜率", 0)]), errors="coerce").fillna(0).iloc[0]
        trend_bonus = float(np.clip(slope, -8, 8) * 1.2)

    score = (
        participation * 0.25
        + chase_heat * 0.20
        + speculation * 0.20
        + (100 - loss_effect) * 0.25
        + (50 + trend_bonus) * 0.10
    )
    score = round(float(np.clip(score, 0, 100)), 2)

    if loss_effect >= 55 and crowding >= 45:
        stage = "亢奋退潮"
        advice = "追涨资金拥挤且亏钱效应扩散，优先降仓，等分歧释放后再看修复。"
    elif score >= 75 and crowding >= 60:
        stage = "散户亢奋"
        advice = "情绪温度偏高，适合兑现和去弱留强，不适合追高接力。"
    elif score >= 60:
        stage = "活跃进攻"
        advice = "散户参与度回升，可以围绕主线做低吸，但控制隔日高风险票。"
    elif score >= 42:
        stage = "分歧修复"
        advice = "情绪仍在摇摆，优先小仓位试错，观察亏钱效应是否继续收敛。"
    elif loss_effect >= 45:
        stage = "冰点防守"
        advice = "亏钱效应明显，等待放量止跌和主线重新聚焦。"
    else:
        stage = "低温观望"
        advice = "散户温度偏低，机会以观察为主，等待赚钱效应扩散。"

    if crowding >= 65 or loss_effect >= 60:
        risk_level = "高"
    elif crowding >= 45 or loss_effect >= 40:
        risk_level = "中"
    else:
        risk_level = "低"

    factor_df = pd.DataFrame(
        [
            {"指标": "散户温度", "分值": score, "满分": 100, "解释": "0-100；越高代表散户参与和赚钱效应越强，低分代表观望或退潮。"},
            {"指标": "追涨热度", "分值": round(float(np.clip(chase_heat, 0, 100)), 2), "满分": 100, "解释": "0-100；越高代表大涨、放量、高换手、高位追涨越集中。"},
            {"指标": "亏钱效应", "分值": round(float(np.clip(loss_effect, 0, 100)), 2), "满分": 100, "解释": "0-100；越高代表大跌、偏空模型和隔日风险越明显。"},
            {"指标": "参与广度", "分值": round(float(np.clip(participation, 0, 100)), 2), "满分": 100, "解释": "0-100；越高代表上涨股票占比、三日红盘和平均涨跌越强。"},
            {"指标": "投机活跃", "分值": round(float(np.clip(speculation, 0, 100)), 2), "满分": 100, "解释": "0-100；越高代表妖股分、涨停基因和量能爆发越活跃。"},
            {"指标": "拥挤风险", "分值": round(float(np.clip(crowding, 0, 100)), 2), "满分": 100, "解释": "0-100；越高代表高位、高换手、追涨和隔日风险越拥挤。"},
        ]
    )

    crowd_cols = [
        "display_name", "industry", "pct_change", "pct_5d", "turnover", "volume_ratio_v3",
        "position_60d", "yaogu_v3_score", "next_day_risk_score", "next_day_risk_reason",
    ]
    crowd_cols = [c for c in crowd_cols if c in work.columns]
    work["retail_crowding_score"] = (
        work["pct_change"].clip(-10, 20) * 1.5
        + work["pct_5d"].clip(-20, 40) * 0.8
        + work["turnover"].clip(0, 30) * 0.9
        + work["volume_ratio_v3"].clip(0, 5) * 6
        + work["position_60d"].clip(0, 1) * 20
        + work["next_day_risk_score"].clip(0, 100) * 0.35
    ).clip(0, 100)
    crowded_df = work.sort_values("retail_crowding_score", ascending=False).head(30)
    crowded_df = crowded_df[[*crowd_cols, "retail_crowding_score"]].rename(
        columns={
            "display_name": "股票",
            "industry": "行业",
            "pct_change": "涨跌幅%",
            "pct_5d": "5日涨跌%",
            "turnover": "换手率",
            "volume_ratio_v3": "量比",
            "position_60d": "60日位置",
            "yaogu_v3_score": "妖股分",
            "next_day_risk_score": "隔日风险分/100",
            "next_day_risk_reason": "风险原因",
            "retail_crowding_score": "散户拥挤分/100",
        }
    )

    risk_mask = (
        (work["next_day_risk_score"] >= 50)
        | ((work["pct_5d"] >= 20) & (work["turnover"] >= 10))
        | ((work["pct_change"] >= 5) & (work["volume_ratio_v3"] >= 2))
    )
    risk_cols = [
        "display_name", "industry", "pct_change", "pct_5d", "pct_10d",
        "turnover", "volume_ratio_v3", "next_day_risk_score", "next_day_risk_reason",
    ]
    risk_cols = [c for c in risk_cols if c in work.columns]
    risk_df = work.loc[risk_mask].sort_values("next_day_risk_score", ascending=False).head(30)
    risk_df = risk_df[risk_cols].rename(
        columns={
            "display_name": "股票",
            "industry": "行业",
            "pct_change": "涨跌幅%",
            "pct_5d": "5日涨跌%",
            "pct_10d": "10日涨跌%",
            "turnover": "换手率",
            "volume_ratio_v3": "量比",
            "next_day_risk_score": "隔日风险分/100",
            "next_day_risk_reason": "风险原因",
        }
    )

    industry_df = pd.DataFrame()
    if "industry" in work.columns:
        industry_df = work.groupby("industry", dropna=False).agg(
            样本数=("symbol", "count"),
            平均涨跌幅=("pct_change", "mean"),
            上涨占比=("pct_change", lambda s: (s > 0).mean() * 100),
            平均换手=("turnover", "mean"),
            追涨样本=("pct_change", lambda s: (s >= 5).sum()),
            高风险样本=("next_day_risk_score", lambda s: (s >= 50).sum()),
            平均妖股分=("yaogu_v3_score", "mean"),
        ).reset_index().rename(columns={"industry": "行业"})
        industry_df["跟风热度"] = (
            industry_df["上涨占比"] * 0.35
            + industry_df["平均换手"].clip(0, 20) * 2
            + industry_df["追涨样本"] / industry_df["样本数"].clip(lower=1) * 35
            + industry_df["平均妖股分"].clip(0, 100) * 0.20
        ).round(2)
        industry_df = industry_df.sort_values("跟风热度", ascending=False).head(20).round(2)

    summary = {
        "stage": stage,
        "score": score,
        "chase_heat": round(float(np.clip(chase_heat, 0, 100)), 2),
        "loss_effect": round(float(np.clip(loss_effect, 0, 100)), 2),
        "participation": round(float(np.clip(participation, 0, 100)), 2),
        "speculation": round(float(np.clip(speculation, 0, 100)), 2),
        "crowding": round(float(np.clip(crowding, 0, 100)), 2),
        "risk_level": risk_level,
        "advice": advice,
        "sample_count": sample_count,
        "rise_ratio": round(rise_ratio, 1),
        "big_up_ratio": round(big_up_ratio, 1),
        "big_down_ratio": round(big_down_ratio, 1),
        "high_risk_ratio": round(high_risk_ratio, 1),
    }
    return summary, factor_df, crowded_df.round(2), risk_df.round(2), industry_df


def build_us_overnight_signal(index_df, sector_df, mega_df):
    rows = []

    def add_rows(df, group):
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

    def pct(ticker):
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


@st.cache_data(show_spinner=False)
def load_us_overnight_signal_cached(us_version):
    data = safe_read(US_OVERNIGHT_PATH)
    if data is None or data.empty:
        return pd.DataFrame(), {
            "stage": "未生成",
            "score": 0,
            "date": "",
            "lead": "未知",
            "advice": "点击生成美股隔夜风向。",
        }

    data = to_number(data, ["close", "pct_change", "volume"])
    index_df = data[data["group"] == "index"].copy()
    sector_df = data[data["group"] == "sector"].copy()
    mega_df = data[data["group"] == "mega"].copy()
    return build_us_overnight_signal(index_df, sector_df, mega_df)


def load_us_overnight_signal():
    return load_us_overnight_signal_cached(file_version(US_OVERNIGHT_PATH))


@st.cache_data(show_spinner=False)
def load_global_risk_appetite_cached(csv_version, json_version):
    data = safe_read(GLOBAL_RISK_CSV_PATH)
    if data is None:
        data = pd.DataFrame()
    else:
        data = to_number(data, ["weight", "close", "pct_change", "pct_5d", "daily_score", "momentum_score", "asset_score"])

    summary = {
        "date": "",
        "score": 0,
        "stage": "未生成",
        "advice": "点击生成全球风险偏好指数。",
        "sample_count": 0,
        "positive_ratio": 0,
        "missing": [],
    }
    if GLOBAL_RISK_JSON_PATH.exists():
        try:
            summary.update(json.loads(GLOBAL_RISK_JSON_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    return data, summary


def load_global_risk_appetite():
    return load_global_risk_appetite_cached(file_version(GLOBAL_RISK_CSV_PATH), file_version(GLOBAL_RISK_JSON_PATH))


@st.cache_data(show_spinner=False)
def load_market_intel_cached(latest_version):
    if not MARKET_INTEL_LATEST_PATH.exists():
        return {}, {}
    try:
        payload = json.loads(MARKET_INTEL_LATEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}

    tables = {}
    for key, path_text in payload.get("files", {}).items():
        if key == "markdown" or not path_text:
            continue
        df = safe_read(path_text)
        if df is not None and not df.empty:
            tables[key] = df
    return payload, tables


def load_market_intel():
    return load_market_intel_cached(file_version(MARKET_INTEL_LATEST_PATH))


def read_market_intel_markdown(payload):
    path_text = payload.get("files", {}).get("markdown") if payload else None
    if not path_text:
        return ""
    path = Path(path_text)
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return ""


@st.cache_data(show_spinner=False)
def load_yaogu_daily_cached(top10_version, summary_version):
    df = safe_read(YAOGU_DAILY_TOP10_PATH)
    summary = {}
    if YAOGU_DAILY_SUMMARY_PATH.exists():
        try:
            summary = json.loads(YAOGU_DAILY_SUMMARY_PATH.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    return df if df is not None else pd.DataFrame(), summary


def load_yaogu_daily():
    return load_yaogu_daily_cached(file_version(YAOGU_DAILY_TOP10_PATH), file_version(YAOGU_DAILY_SUMMARY_PATH))


def display_yaogu_daily(df):
    if df is None or df.empty:
        return pd.DataFrame()
    show = df.copy()
    round_cols = [
        "yaogu_potential_score", "amount", "turnover", "lhb_net_buy",
        "next_day_premium_pct", "pct_change", "close", "seal_amount",
        "theme_strength_score", "board_status_score", "price_volume_score",
        "emotion_environment_score", "capital_chip_score",
        "previous_limit_avg_pct", "previous_limit_red_ratio",
    ]
    for col in round_cols:
        if col in show.columns:
            show[col] = pd.to_numeric(show[col], errors="coerce").round(2)

    cols = [
        "symbol", "stock_name", "date", "yaogu_potential_score", "score_reason",
        "theme_strength_score", "board_status_score", "price_volume_score",
        "emotion_environment_score", "capital_chip_score",
        "limit_up_days", "themes", "industry", "industry_limit_up_count",
        "amount", "turnover", "failed_limit_up_count", "is_lhb", "lhb_net_buy",
        "next_day_premium_pct", "previous_limit_avg_pct", "previous_limit_red_ratio",
        "lhb_reason",
    ]
    cols = [c for c in cols if c in show.columns]
    rename = {
        "symbol": "代码",
        "stock_name": "名称",
        "date": "日期",
        "yaogu_potential_score": "妖股潜力分/100",
        "score_reason": "入选逻辑",
        "theme_strength_score": "题材强度/100",
        "board_status_score": "板块地位/100",
        "price_volume_score": "量价结构/100",
        "emotion_environment_score": "情绪环境/100",
        "capital_chip_score": "资金筹码/100",
        "limit_up_days": "连板数",
        "themes": "所属概念",
        "industry": "板块",
        "industry_limit_up_count": "板块涨停数",
        "amount": "成交额",
        "turnover": "换手率",
        "failed_limit_up_count": "炸板次数",
        "is_lhb": "龙虎榜",
        "lhb_net_buy": "龙虎榜净买额",
        "next_day_premium_pct": "次日溢价%",
        "previous_limit_avg_pct": "昨日涨停均涨%",
        "previous_limit_red_ratio": "昨日涨停红盘%",
        "lhb_reason": "上榜原因",
    }
    return show[cols].rename(columns=rename)


@st.cache_data(ttl=60 * 10, show_spinner=False)
def fetch_focus_history_from_baostock(symbols, end_date=None, days=220):
    try:
        import baostock as bs
    except Exception:
        return pd.DataFrame(), "未安装 baostock，无法单独补拉重点个股历史。"

    end = pd.to_datetime(end_date or datetime.now().strftime("%Y-%m-%d"), errors="coerce")
    if pd.isna(end):
        end = pd.Timestamp.today()
    start = (end - timedelta(days=days * 2)).strftime("%Y-%m-%d")
    end_text = end.strftime("%Y-%m-%d")
    code_map = {item["symbol"]: item["baostock_code"] for item in FOCUS_STOCKS}

    lg = bs.login()
    if getattr(lg, "error_code", "0") != "0":
        return pd.DataFrame(), f"BaoStock 登录失败：{getattr(lg, 'error_msg', '')}"

    frames = []
    errors = []
    try:
        fields = "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg"
        for symbol in symbols:
            code = code_map.get(symbol)
            if not code:
                continue
            rs = bs.query_history_k_data_plus(
                code,
                fields,
                start_date=start,
                end_date=end_text,
                frequency="d",
                adjustflag="2",
            )
            if getattr(rs, "error_code", "0") != "0":
                errors.append(f"{symbol}: {getattr(rs, 'error_msg', '')}")
                continue

            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                continue

            part = pd.DataFrame(rows, columns=rs.fields)
            part = part.rename(columns={"code": "baostock_code", "turn": "turnover", "pctChg": "pct_change"})
            part["symbol"] = symbol
            frames.append(part)
    finally:
        bs.logout()

    if not frames:
        msg = "BaoStock 未返回重点个股历史。"
        if errors:
            msg += "；" + "；".join(errors)
        return pd.DataFrame(), msg

    data = pd.concat(frames, ignore_index=True, sort=False)
    data = to_number(data, ["open", "high", "low", "close", "preclose", "volume", "amount", "turnover", "pct_change"])
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"]).sort_values(["symbol", "date"]).groupby("symbol").tail(days)
    msg = "BaoStock 已补充重点个股历史。"
    if errors:
        msg += " 部分失败：" + "；".join(errors)
    return data.reset_index(drop=True), msg


@st.cache_data(ttl=60 * 60 * 6, show_spinner=False)
def load_focus_local_history_cached(mtime_ns, file_size):
    local_history = safe_read(MARKET_DATA_PATH)
    if local_history is None or local_history.empty:
        return pd.DataFrame()

    local_history = merge_meta(local_history)
    local_history = to_number(
        local_history,
        [
            "open", "high", "low", "close", "preclose", "volume", "amount",
            "turnover", "pct_change", "rainbow_score", "main_force_score",
            "volume_ratio",
        ],
    )
    local_history["date"] = pd.to_datetime(local_history["date"], errors="coerce")
    local_history["symbol"] = local_history["symbol"].apply(normalize_symbol)
    return local_history[local_history["symbol"].isin(FOCUS_SYMBOLS)].copy()


def resample_focus_chart_data(data, period):
    if period == "日线":
        return data.copy()
    rule = "W-FRI" if period == "周线" else "ME"
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "amount": "sum",
    }
    if "volume" in data.columns:
        agg["volume"] = "sum"
    period_df = (
        data.set_index("date")
        .resample(rule)
        .agg(agg)
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    period_df["pct_change"] = period_df["close"].pct_change() * 100
    return period_df


def score_focus_trade_signal(row):
    buy_score = 0
    sell_score = 0
    buy_reasons = []
    sell_reasons = []

    if row["prev_close"] <= row["prev_mid"] and row["close"] > row["BOLL中轨"]:
        buy_score += 30
        buy_reasons.append("站上中轨")
    if row["ma5"] > row["ma20"]:
        buy_score += 20
        buy_reasons.append("MA5强于MA20")
    if row["amount"] > row["amount_ma20"] * 1.10:
        buy_score += 20
        buy_reasons.append("放量确认")
    if 35 <= row["rsi6"] <= 65 and row["rsi6"] > row["rsi6_prev"]:
        buy_score += 15
        buy_reasons.append("RSI回升")
    if row["close"] <= row["BOLL下轨"] * 1.04 and row["pct_change"] > 0:
        buy_score += 15
        buy_reasons.append("下轨反弹")
    if row["pct_5d"] > 15:
        buy_score -= 25
        buy_reasons.append("5日过热")

    if row["prev_close"] >= row["prev_mid"] and row["close"] < row["BOLL中轨"]:
        sell_score += 30
        sell_reasons.append("跌破中轨")
    if row["ma5"] < row["ma20"]:
        sell_score += 20
        sell_reasons.append("MA5弱于MA20")
    if row["close"] < row["ma20"]:
        sell_score += 20
        sell_reasons.append("跌破MA20")
    if row["prev_close"] >= row["prev_upper"] and row["close"] < row["BOLL上轨"]:
        sell_score += 20
        sell_reasons.append("上轨回落")
    if row["pct_5d"] >= 18 and row["amount"] > row["amount_ma20"] * 1.20 and row["pct_change"] <= 1:
        sell_score += 20
        sell_reasons.append("放量滞涨")
    if row["rsi6"] > 75 and row["rsi6"] < row["rsi6_prev"]:
        sell_score += 10
        sell_reasons.append("RSI高位回落")

    buy_score = float(np.clip(buy_score, 0, 100))
    sell_score = float(np.clip(sell_score, 0, 100))
    if buy_score >= 70 and buy_score >= sell_score:
        return "强买", buy_score, sell_score, "；".join(buy_reasons[:3])
    if buy_score >= 50 and buy_score >= sell_score:
        return "观察买", buy_score, sell_score, "；".join(buy_reasons[:3])
    if sell_score >= 70:
        return "强卖", buy_score, sell_score, "；".join(sell_reasons[:3])
    if sell_score >= 50:
        return "减仓", buy_score, sell_score, "；".join(sell_reasons[:3])
    return "", buy_score, sell_score, ""


def build_focus_signal_frame(period_data):
    if period_data is None or period_data.empty:
        return pd.DataFrame()
    required = ["date", "close", "pct_change", "amount", "BOLL中轨", "BOLL上轨", "BOLL下轨"]
    if any(col not in period_data.columns for col in required):
        return pd.DataFrame()

    signal_data = period_data[required].copy()
    signal_data["ma5"] = signal_data["close"].rolling(5).mean()
    signal_data["ma20"] = signal_data["close"].rolling(20).mean()
    signal_data["amount_ma20"] = signal_data["amount"].rolling(20).mean()
    signal_data["pct_5d"] = (signal_data["close"] / signal_data["close"].shift(5) - 1) * 100
    delta = signal_data["close"].diff()
    gain = delta.clip(lower=0).rolling(6).mean()
    loss = (-delta.clip(upper=0)).rolling(6).mean()
    signal_data["rsi6"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    signal_data["rsi6_prev"] = signal_data["rsi6"].shift(1)
    signal_data["prev_close"] = signal_data["close"].shift(1)
    signal_data["prev_mid"] = signal_data["BOLL中轨"].shift(1)
    signal_data["prev_upper"] = signal_data["BOLL上轨"].shift(1)
    scored = signal_data.apply(score_focus_trade_signal, axis=1, result_type="expand")
    signal_data[["信号", "买点分", "卖点分", "原因"]] = scored
    return signal_data


@st.cache_data(ttl=60 * 60 * 6, show_spinner=False)
def prepare_focus_chart_bundle(focus_history_df, chart_stock, chart_period):
    chart_data = focus_history_df[focus_history_df["symbol"] == chart_stock].copy()
    if chart_data.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    chart_data["name"] = chart_data["symbol"].map(FOCUS_NAME_MAP).fillna(chart_data["symbol"])
    chart_data["date"] = pd.to_datetime(chart_data["date"], errors="coerce")
    chart_data = chart_data.dropna(subset=["date"]).sort_values("date")
    for price_col in ["open", "high", "low", "close"]:
        if price_col in chart_data.columns:
            chart_data[price_col] = pd.to_numeric(chart_data[price_col], errors="coerce")
    chart_data["close"] = pd.to_numeric(chart_data["close"], errors="coerce")
    chart_data["pct_change"] = pd.to_numeric(chart_data["pct_change"], errors="coerce")
    chart_data["amount"] = pd.to_numeric(chart_data.get("amount", 0), errors="coerce")

    period_data = resample_focus_chart_data(chart_data, chart_period)
    for ma_window in [5, 10, 20]:
        period_data[f"MA{ma_window}"] = period_data["close"].rolling(ma_window).mean()
    period_data["BOLL中轨"] = period_data["close"].rolling(20).mean()
    boll_std = period_data["close"].rolling(20).std()
    period_data["BOLL上轨"] = period_data["BOLL中轨"] + boll_std * 2
    period_data["BOLL下轨"] = period_data["BOLL中轨"] - boll_std * 2

    signal_data = build_focus_signal_frame(period_data)

    return period_data, period_data.tail(120).copy(), signal_data.tail(120).copy()


@st.cache_data(ttl=60 * 60 * 6, show_spinner=False)
def review_focus_trade_signals(focus_history_df, period="日线", min_samples=4):
    if focus_history_df is None or focus_history_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    horizons = [1, 3, 5, 10]
    rows = []
    for symbol in FOCUS_SYMBOLS:
        stock_data = focus_history_df[focus_history_df["symbol"] == symbol].copy()
        if stock_data.empty:
            continue
        stock_data["date"] = pd.to_datetime(stock_data["date"], errors="coerce")
        stock_data = stock_data.dropna(subset=["date"]).sort_values("date")
        for col in ["open", "high", "low", "close", "amount", "pct_change"]:
            if col in stock_data.columns:
                stock_data[col] = pd.to_numeric(stock_data[col], errors="coerce")
        period_data = resample_focus_chart_data(stock_data, period)
        if period_data.empty or len(period_data) < 40:
            continue
        for ma_window in [5, 10, 20]:
            period_data[f"MA{ma_window}"] = period_data["close"].rolling(ma_window).mean()
        period_data["BOLL中轨"] = period_data["close"].rolling(20).mean()
        boll_std = period_data["close"].rolling(20).std()
        period_data["BOLL上轨"] = period_data["BOLL中轨"] + boll_std * 2
        period_data["BOLL下轨"] = period_data["BOLL中轨"] - boll_std * 2
        signal_data = build_focus_signal_frame(period_data)
        if signal_data.empty:
            continue
        signal_data["symbol"] = symbol
        signal_data["name"] = FOCUS_NAME_MAP.get(symbol, symbol)
        signal_data["direction"] = np.where(signal_data["信号"].isin(["强买", "观察买"]), "买点", np.where(signal_data["信号"].isin(["强卖", "减仓"]), "卖点", ""))
        for horizon in horizons:
            signal_data[f"ret_{horizon}d"] = (signal_data["close"].shift(-horizon) / signal_data["close"] - 1) * 100
        future_high = signal_data["close"].rolling(10, min_periods=1).max().shift(-9)
        future_low = signal_data["close"].rolling(10, min_periods=1).min().shift(-9)
        signal_data["max_favorable_10d"] = (future_high / signal_data["close"] - 1) * 100
        signal_data["max_adverse_10d"] = (future_low / signal_data["close"] - 1) * 100
        rows.append(signal_data[signal_data["direction"] != ""].copy())

    if not rows:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    signals = pd.concat(rows, ignore_index=True, sort=False)
    signals = signals.dropna(subset=["ret_5d"])
    if signals.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    signals["direction_return_1d"] = np.where(signals["direction"] == "买点", signals["ret_1d"], -signals["ret_1d"])
    signals["direction_return_3d"] = np.where(signals["direction"] == "买点", signals["ret_3d"], -signals["ret_3d"])
    signals["direction_return_5d"] = np.where(signals["direction"] == "买点", signals["ret_5d"], -signals["ret_5d"])
    signals["direction_return_10d"] = np.where(signals["direction"] == "买点", signals["ret_10d"], -signals["ret_10d"])
    signals["direction_favorable_10d"] = np.where(signals["direction"] == "买点", signals["max_favorable_10d"], -signals["max_adverse_10d"])
    signals["direction_adverse_10d"] = np.where(signals["direction"] == "买点", signals["max_adverse_10d"], -signals["max_favorable_10d"])
    signals["hit_5d"] = signals["direction_return_5d"] > 0
    signals["hit_10d"] = signals["direction_return_10d"] > 0
    signals["signal_score"] = np.where(signals["direction"] == "买点", signals["买点分"], signals["卖点分"])

    summary = (
        signals.groupby(["direction", "信号"], as_index=False)
        .agg(
            样本数=("symbol", "count"),
            五日命中率=("hit_5d", lambda s: float(s.mean() * 100)),
            十日命中率=("hit_10d", lambda s: float(s.mean() * 100)),
            一日方向收益=("direction_return_1d", "mean"),
            三日方向收益=("direction_return_3d", "mean"),
            五日方向收益=("direction_return_5d", "mean"),
            十日方向收益=("direction_return_10d", "mean"),
            十日最大顺向=("direction_favorable_10d", "mean"),
            十日最大逆向=("direction_adverse_10d", "mean"),
        )
        .sort_values(["direction", "五日方向收益"], ascending=[True, False])
    )

    threshold_rows = []
    for direction, score_col in [("买点", "买点分"), ("卖点", "卖点分")]:
        direction_data = signals[signals["direction"] == direction].copy()
        if direction_data.empty:
            continue
        for threshold in range(45, 81, 5):
            picked = direction_data[pd.to_numeric(direction_data[score_col], errors="coerce").fillna(0) >= threshold]
            if len(picked) < min_samples:
                continue
            threshold_rows.append(
                {
                    "方向": direction,
                    "阈值": threshold,
                    "样本数": len(picked),
                    "五日命中率": picked["hit_5d"].mean() * 100,
                    "五日方向收益": picked["direction_return_5d"].mean(),
                    "十日方向收益": picked["direction_return_10d"].mean(),
                    "稳定性分": picked["hit_5d"].mean() * 60 + np.clip(picked["direction_return_5d"].mean() + 5, 0, 10) / 10 * 40,
                }
            )
    thresholds = pd.DataFrame(threshold_rows)
    if not thresholds.empty:
        thresholds = thresholds.sort_values(["方向", "稳定性分", "样本数"], ascending=[True, False, False])
    return signals, summary, thresholds


@st.fragment
def render_focus_chart_fragment(focus_history_df):
    chart_stock = st.selectbox(
        "图表股票",
        options=FOCUS_SYMBOLS,
        format_func=lambda s: f"{s} {FOCUS_NAME_MAP.get(s, '')}",
        key="focus_chart_stock",
    )
    chart_metric = st.radio(
        "走势图指标",
        ["蜡烛图", "布林图", "收盘价", "日涨跌%"],
        horizontal=True,
        key="focus_chart_metric",
    )
    chart_period = st.radio(
        "K线周期",
        ["日线", "周线", "月线"],
        horizontal=True,
        key="focus_chart_period",
    )

    if focus_history_df.empty:
        st.info("暂无可绘制的重点个股历史走势。")
        return

    period_data, plot_data, focus_trade_signals = prepare_focus_chart_bundle(
        focus_history_df,
        chart_stock,
        chart_period,
    )
    if period_data.empty:
        st.info("当前股票暂无可绘制的历史走势。")
        return

    chart_revision = f"{chart_stock}-{chart_metric}-{chart_period}-{plot_data['date'].max()}"

    def add_buy_sell_markers(fig, source):
        buys = source[source["信号"].isin(["强买", "观察买"])].copy()
        sells = source[source["信号"].isin(["强卖", "减仓"])].copy()
        if not buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=buys["date"],
                    y=buys["close"],
                    mode="markers+text",
                    name="买点",
                    text=buys["信号"],
                    textposition="bottom center",
                    customdata=np.stack([buys["买点分"], buys["原因"]], axis=-1),
                    hovertemplate="买点分：%{customdata[0]:.0f}/100<br>原因：%{customdata[1]}<extra></extra>",
                    marker=dict(symbol="triangle-up", size=13, color="#ef4444", line=dict(width=1, color="#fecaca")),
                )
            )
        if not sells.empty:
            fig.add_trace(
                go.Scatter(
                    x=sells["date"],
                    y=sells["close"],
                    mode="markers+text",
                    name="卖点",
                    text=sells["信号"],
                    textposition="top center",
                    customdata=np.stack([sells["卖点分"], sells["原因"]], axis=-1),
                    hovertemplate="卖点分：%{customdata[0]:.0f}/100<br>原因：%{customdata[1]}<extra></extra>",
                    marker=dict(symbol="triangle-down", size=13, color="#22c55e", line=dict(width=1, color="#bbf7d0")),
                )
            )
        return fig

    def apply_focus_chart_layout(fig, y_title, height=430):
        fig.update_layout(
            height=height,
            template="plotly_dark",
            margin=dict(l=12, r=12, t=20, b=8),
            hovermode="x unified",
            showlegend=True,
            uirevision=chart_revision,
            xaxis=dict(autorange=True, rangeslider=dict(visible=False)),
            yaxis=dict(title=y_title, autorange=True, fixedrange=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        return fig

    st.markdown(f"#### {FOCUS_NAME_MAP.get(chart_stock, chart_stock)} 走势")
    if chart_metric == "蜡烛图":
        missing_ohlc = [col for col in ["open", "high", "low", "close"] if col not in plot_data.columns]
        if missing_ohlc:
            st.info("当前历史数据缺少开高低收字段，暂时无法绘制蜡烛图。")
        else:
            fig = go.Figure()
            fig.add_trace(
                go.Candlestick(
                    x=plot_data["date"],
                    open=plot_data["open"],
                    high=plot_data["high"],
                    low=plot_data["low"],
                    close=plot_data["close"],
                    name="K线",
                    increasing_line_color="#ef4444",
                    increasing_fillcolor="#ef4444",
                    decreasing_line_color="#22c55e",
                    decreasing_fillcolor="#22c55e",
                )
            )
            ma_styles = {
                "MA5": ("#fbbf24", 1.4),
                "MA10": ("#60a5fa", 1.4),
                "MA20": ("#e5e7eb", 1.6),
            }
            for ma_col, (ma_color, ma_width) in ma_styles.items():
                if ma_col in plot_data.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=plot_data["date"],
                            y=plot_data[ma_col],
                            mode="lines",
                            name=ma_col,
                            line=dict(color=ma_color, width=ma_width),
                        )
                    )
            fig = add_buy_sell_markers(fig, focus_trade_signals)
            fig = apply_focus_chart_layout(fig, "价格")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "responsive": True})
    elif chart_metric == "布林图":
        boll = plot_data[["date", "close", "BOLL上轨", "BOLL中轨", "BOLL下轨"]].copy()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=boll["date"], y=boll["close"], mode="lines", name="收盘价", line=dict(width=2.4)))
        fig.add_trace(go.Scatter(x=boll["date"], y=boll["BOLL上轨"], mode="lines", name="BOLL上轨", line=dict(width=1.2, dash="dot")))
        fig.add_trace(go.Scatter(x=boll["date"], y=boll["BOLL中轨"], mode="lines", name="BOLL中轨", line=dict(width=1.4)))
        fig.add_trace(go.Scatter(x=boll["date"], y=boll["BOLL下轨"], mode="lines", name="BOLL下轨", line=dict(width=1.2, dash="dot")))
        fig = add_buy_sell_markers(fig, focus_trade_signals)
        fig = apply_focus_chart_layout(fig, "价格")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "responsive": True})
        st.caption("BOLL 参数：20日均线，正负2倍标准差。买卖点采用评分制，满分100；>=70为强信号，50-69为观察/减仓。")
    else:
        value_col = {"收盘价": "close", "日涨跌%": "pct_change"}[chart_metric]
        display_metric_name = chart_metric if chart_period == "日线" else f"{chart_period}涨跌%"
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=plot_data["date"],
                y=plot_data[value_col],
                mode="lines",
                name=display_metric_name,
                line=dict(width=2.3),
            )
        )
        if chart_metric == "收盘价":
            fig = add_buy_sell_markers(fig, focus_trade_signals)
        fig = apply_focus_chart_layout(fig, display_metric_name)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "responsive": True})

    st.markdown("#### 成交额")
    amount_fig = go.Figure()
    amount_fig.add_trace(
        go.Bar(
            x=plot_data["date"],
            y=plot_data["amount"] / 100000000,
            name="成交额/亿",
            marker_color="#38bdf8",
        )
    )
    amount_fig = apply_focus_chart_layout(amount_fig, "成交额/亿", height=260)
    st.plotly_chart(amount_fig, use_container_width=True, config={"displayModeBar": True, "responsive": True})

    signal_notes = focus_trade_signals[focus_trade_signals["信号"] != ""].copy()
    if not signal_notes.empty:
        signal_notes = signal_notes.tail(10).sort_values("date", ascending=False)
        signal_notes["日期"] = pd.to_datetime(signal_notes["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        signal_notes["收盘价"] = pd.to_numeric(signal_notes["close"], errors="coerce").round(2)
        signal_notes["买点分/100"] = pd.to_numeric(signal_notes["买点分"], errors="coerce").round(0).astype(int)
        signal_notes["卖点分/100"] = pd.to_numeric(signal_notes["卖点分"], errors="coerce").round(0).astype(int)
        signal_notes = signal_notes[["日期", "信号", "收盘价", "买点分/100", "卖点分/100", "原因"]]
        st.markdown("#### 最近买卖点备注")
        render_dataframe(signal_notes, use_container_width=True, hide_index=True)

def render_focus_recent_history(focus_history_df):
    recent = focus_history_df[focus_history_df["symbol"].isin(FOCUS_SYMBOLS)].copy()
    if recent.empty:
        return
    recent["name"] = recent["symbol"].map(FOCUS_NAME_MAP).fillna(recent["symbol"])
    recent = recent.sort_values(["symbol", "date"], ascending=[True, False]).groupby("symbol").head(15)
    show_cols = ["symbol", "name", "date", "close", "pct_change", "turnover", "amount", "volume"]
    show_cols = [c for c in show_cols if c in recent.columns]
    recent_show = recent[show_cols].copy()
    if "date" in recent_show.columns:
        recent_show["date"] = pd.to_datetime(recent_show["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for col in ["close", "pct_change", "turnover", "amount", "volume"]:
        if col in recent_show.columns:
            recent_show[col] = pd.to_numeric(recent_show[col], errors="coerce").round(2)
    if "amount" in recent_show.columns:
        recent_show["amount"] = (pd.to_numeric(recent_show["amount"], errors="coerce") / 100000000).round(2)
    recent_show = recent_show.rename(
        columns={
            "symbol": "代码",
            "name": "名称",
            "date": "日期",
            "close": "收盘价",
            "pct_change": "日涨跌%",
            "turnover": "换手率",
            "amount": "成交额/亿",
            "volume": "成交量",
        }
    )
    st.markdown("#### 最近交易明细")
    render_dataframe(recent_show, use_container_width=True, hide_index=True)


def build_focus_stock_data(signal_df, yaogu_df, leader_df, last_date):
    local_history = load_focus_local_history_cached(*file_version(MARKET_DATA_PATH))

    missing_symbols = symbols_requiring_remote_history(local_history, FOCUS_SYMBOLS, last_date)
    baostock_history = pd.DataFrame()
    history_source_note = "使用本地完整历史行情。"
    if missing_symbols:
        baostock_history, history_source_note = fetch_focus_history_from_baostock(tuple(missing_symbols), last_date)
        if not baostock_history.empty:
            baostock_history = merge_meta(baostock_history)

    history_frames = [df for df in [local_history, baostock_history] if df is not None and not df.empty]
    if history_frames:
        history = pd.concat(history_frames, ignore_index=True, sort=False)
        history["symbol"] = history["symbol"].apply(normalize_symbol)
        history["date"] = pd.to_datetime(history["date"], errors="coerce")
        history = history.dropna(subset=["date"]).sort_values(["symbol", "date"])
        history = history.drop_duplicates(["symbol", "date"], keep="last")
    else:
        history = pd.DataFrame()

    signal_latest = pd.DataFrame()
    signal_parts = []
    for src in [signal_df, yaogu_df, leader_df]:
        if src is not None and not src.empty:
            part = src.copy()
            if "symbol" in part.columns:
                part["symbol"] = part["symbol"].apply(normalize_symbol)
                signal_parts.append(part[part["symbol"].isin(FOCUS_SYMBOLS)])
    if signal_parts:
        signal_latest = pd.concat(signal_parts, ignore_index=True, sort=False)
        if "date" in signal_latest.columns:
            signal_latest["date"] = pd.to_datetime(signal_latest["date"], errors="coerce")
        sort_cols = [c for c in ["date", "optimized_score", "model_score"] if c in signal_latest.columns]
        if sort_cols:
            signal_latest = signal_latest.sort_values(sort_cols)
        signal_latest = signal_latest.drop_duplicates("symbol", keep="last")

    def format_focus_date(value):
        date_value = pd.to_datetime(value, errors="coerce")
        if pd.isna(date_value):
            return ""
        return date_value.strftime("%Y-%m-%d")

    baostock_symbols = set(baostock_history["symbol"].astype(str)) if not baostock_history.empty and "symbol" in baostock_history.columns else set()

    rows = []
    for item in FOCUS_STOCKS:
        symbol = item["symbol"]
        hist = history[history["symbol"] == symbol].copy() if not history.empty else pd.DataFrame()
        latest_hist = hist.iloc[-1] if not hist.empty else pd.Series(dtype="object")
        latest_signal = signal_latest[signal_latest["symbol"] == symbol].iloc[-1] if not signal_latest.empty and symbol in set(signal_latest["symbol"]) else pd.Series(dtype="object")

        close_series = pd.to_numeric(hist.get("close", pd.Series(dtype=float)), errors="coerce").dropna()
        pct_series = pd.to_numeric(hist.get("pct_change", pd.Series(dtype=float)), errors="coerce").dropna()
        volume_series = pd.to_numeric(hist.get("volume", pd.Series(dtype=float)), errors="coerce").dropna()

        latest_close = get_num(latest_hist, "close", np.nan)
        pct_change = get_num(latest_hist, "pct_change", np.nan)
        pct_5d = np.nan
        pct_20d = np.nan
        ma20_distance = np.nan
        volume_ratio = np.nan
        if len(close_series) >= 6:
            pct_5d = (close_series.iloc[-1] / close_series.iloc[-6] - 1) * 100
        if len(close_series) >= 21:
            pct_20d = (close_series.iloc[-1] / close_series.iloc[-21] - 1) * 100
            ma20 = close_series.tail(20).mean()
            if ma20:
                ma20_distance = (close_series.iloc[-1] / ma20 - 1) * 100
        if len(volume_series) >= 21 and volume_series.tail(20).mean():
            volume_ratio = volume_series.iloc[-1] / volume_series.tail(20).mean()

        signal_status = latest_signal.get("signal_status", "")
        risk_score = get_num(latest_signal, "next_day_risk_score", np.nan)
        optimized_score = get_num(latest_signal, "optimized_score", np.nan)
        model_score = get_num(latest_signal, "model_score", np.nan)
        yaogu_score = get_num(latest_signal, "yaogu_v3_score", np.nan)
        action = latest_signal.get("yaogu_v3_action", latest_signal.get("执行等级", ""))
        if pd.isna(risk_score) and pd.notna(pct_5d):
            risk_score = float(np.clip(max(pct_5d, 0) * 1.2 + max(pct_change, 0) * 2, 0, 100))

        if pd.notna(optimized_score) and optimized_score >= 55 and pd.notna(risk_score) and risk_score <= 35:
            focus_status = "重点跟踪"
        elif pd.notna(risk_score) and risk_score >= 50:
            focus_status = "风险观察"
        elif pd.notna(model_score) and model_score >= 30:
            focus_status = "观察"
        else:
            focus_status = "等待信号"

        rows.append(
            {
                "symbol": symbol,
                "股票": f"{symbol} {item['name']}",
                "主线": item["theme"],
                "日期": format_focus_date(latest_hist.get("date", pd.NaT)) if not hist.empty else "",
                "收盘价": latest_close,
                "日涨跌%": pct_change,
                "5日涨跌%": pct_5d,
                "20日涨跌%": pct_20d,
                "MA20偏离%": ma20_distance,
                "量比20日": volume_ratio,
                "模型分/100": model_score,
                "妖股分/100": yaogu_score,
                "复盘优化分/100": optimized_score,
                "隔日风险分/100": risk_score,
                "状态": focus_status,
                "信号状态": signal_status,
                "操作建议": action,
                "数据来源": "本地+BaoStock" if symbol in baostock_symbols else "本地",
            }
        )

    summary = pd.DataFrame(rows)
    round_cols = [
        "收盘价", "日涨跌%", "5日涨跌%", "20日涨跌%", "MA20偏离%",
        "量比20日", "模型分/100", "妖股分/100", "复盘优化分/100", "隔日风险分/100",
    ]
    for col in round_cols:
        if col in summary.columns:
            summary[col] = pd.to_numeric(summary[col], errors="coerce").round(2)
    return summary, history, history_source_note



def infer_df_trade_date(df):
    if df is None or df.empty or "date" not in df.columns:
        return None
    date_value = pd.to_datetime(df["date"], errors="coerce").max()
    if pd.isna(date_value):
        return None
    return date_value.strftime("%Y-%m-%d")


def get_current_trade_date_from_signal(path=SIGNAL_PATH):
    """
    从信号文件读取当前最新交易日。
    避免 reports 目录里旧日报被误认为最新。
    """
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    except Exception:
        try:
            df = pd.read_csv(path, dtype=str)
        except Exception:
            return datetime.now().strftime("%Y-%m-%d")

    return infer_df_trade_date(df) or datetime.now().strftime("%Y-%m-%d")


def get_current_daily_report_path(date_text=None):
    """
    只读取当前交易日对应的 A股日报。
    """
    if date_text is None:
        date_text = get_current_trade_date_from_signal()
    return REPORT_DIR / f"{date_text}_daily_report.md"


# =========================
# 展示函数
# =========================

def render_metric_card(label, value, note, color="#f8fafc"):
    st.markdown(
        metric_card_html(label, value, note, color),
        unsafe_allow_html=True,
    )


def metric_card_html(label, value, note, color="#f8fafc"):
    return f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(str(label))}</div>
            <div class="metric-value" style="color:{html.escape(str(color))};">{html.escape(str(value))}</div>
            <div class="metric-note">{html.escape(str(note))}</div>
        </div>
        """


def render_battle_card(row, rank):
    name = row.get("display_name", row.get("symbol", ""))
    industry = row.get("industry", "其他")
    board = row.get("board", "未知")
    themes = row.get("themes", "其他")

    score = get_num(row, "core_score")
    leader_score = get_num(row, "leader_score")
    optimized_score = get_num(row, "optimized_score", leader_score)
    review_adjustment = get_num(row, "review_adjustment")
    next_day_risk = get_num(row, "next_day_risk_score")
    close = get_num(row, "close")
    pct = get_num(row, "pct_change")
    rainbow = get_num(row, "rainbow_score")
    main_force = get_num(row, "main_force_score")
    model_score = get_num(row, "model_score")
    yaogu_score = get_num(row, "yaogu_v3_score")
    action = row.get("yaogu_v3_action", row.get("signal_status", "观察"))
    leader_type = row.get("龙头类型", "核心候选")
    pct_class = stock_change_class(pct)
    review_class = stock_change_class(review_adjustment)

    st.markdown(
        f"""
        <div class="battle-card">
            <div class="rank">#{rank} 核心作战卡 ｜ {leader_type}</div>
            <div class="stock-title">{name}</div>
            <div class="muted">行业：{industry} ｜ 板块：{board}</div>
            <hr>
            <div class="muted">综合分：<span class="score">{score:.2f}/100</span> ｜ 龙头分：<span class="warn">{leader_score:.2f}/100</span></div>
            <div class="muted" style="margin-top:10px;">复盘优化：<span class="score">{optimized_score:.2f}/100</span> ｜ 校准：<span class="{review_class}">{review_adjustment:+.2f}</span></div>
            <div class="muted" style="margin-top:10px;">隔日风险：<span class="bad">{next_day_risk:.0f}/100</span></div>
            <div class="muted" style="margin-top:10px;">模型：{model_score:.2f}/100 ｜ 妖股：{yaogu_score:.2f}/100</div>
            <div class="muted" style="margin-top:10px;">收盘：{close:.2f} ｜ 涨跌幅：<span class="{pct_class}">{pct:.2f}%</span></div>
            <div class="muted" style="margin-top:10px;">趋势：{rainbow:.1f} ｜ 主力：{main_force:.1f}</div>
            <div class="muted" style="margin-top:10px;">题材：{themes}</div>
            <div class="muted" style="margin-top:14px;">建议：<span class="warn">{action}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def display_table(df):
    show = df.copy()
    for date_col in ["date", "date_pred", "date_now"]:
        if date_col in show.columns:
            show[date_col] = pd.to_datetime(show[date_col], errors="coerce").dt.strftime("%Y-%m-%d")
    for col in ["prob_up", "prob_down"]:
        if col in show.columns:
            show[col] = show[col].apply(format_percent)
    if "is_clean_pool" in show.columns:
        show["is_clean_pool"] = np.where(show["is_clean_pool"], "✅", "")
    if "included_in_default" in show.columns:
        show["included_in_default"] = np.where(show["included_in_default"], "✅", "")

    round_cols = [
        "close", "pct_change", "turnover", "rainbow_score", "main_force_score",
        "close_pred", "close_now", "pct_change_now",
        "model_score", "volume_ratio_v3", "pct_5d", "pct_10d", "pct_20d",
        "yaogu_v3_score", "yaogu_v3_raw_score", "yaogu_v3_risk",
        "core_score", "leader_score", "next_return_pct",
        "optimized_score", "review_adjustment", "review_hit_rate", "review_avg_return",
        "review_winrate_score", "next_day_risk_score",
    ]
    for col in round_cols:
        if col in show.columns:
            show[col] = pd.to_numeric(show[col], errors="coerce").round(2)

    cols = [
        "display_name", "is_clean_pool", "龙头类型", "industry", "board", "themes", "date",
        "date_pred", "date_now", "close_pred", "close_now", "pct_change_now",
        "close", "pct_change", "turnover", "rainbow_score", "main_force_score",
        "included_in_default",
        "model_score", "core_score", "leader_score", "optimized_score", "review_adjustment",
        "next_day_risk_level", "next_day_risk_score", "next_day_risk_reason",
        "review_sample_count", "review_hit_rate", "review_avg_return",
        "review_winrate_level", "review_winrate_score", "review_rule_sample_count", "review_rule_reason",
        "执行等级", "执行过滤原因",
        "prob_up", "prob_down", "pred_label", "signal_status",
        "volume_ratio_v3", "pct_5d", "pct_10d", "pct_20d",
        "yaogu_v3_score", "yaogu_v3_raw_score", "yaogu_v3_risk",
        "yaogu_v3_level", "yaogu_v3_action", "yaogu_v3_reason",
        "next_return_pct", "close_ratio_return_pct", "return_calc_method",
        "hit", "big_win", "big_loss", "review_source",
    ]
    cols = [c for c in cols if c in show.columns]

    rename = {
        "display_name": "股票",
        "is_clean_pool": "优质池",
        "included_in_default": "默认展示",
        "industry": "行业",
        "board": "板块",
        "themes": "题材",
        "date": "日期",
        "date_pred": "预测日期",
        "date_now": "验证日期",
        "close": "收盘价",
        "close_pred": "预测日收盘",
        "close_now": "验证日收盘",
        "pct_change": "涨跌幅%",
        "pct_change_now": "验证日涨跌%",
        "turnover": "换手率",
        "rainbow_score": "趋势分/100",
        "main_force_score": "主力分/100",
        "model_score": "模型分/100",
        "core_score": "综合分/100",
        "leader_score": "龙头分/100",
        "optimized_score": "复盘优化分/100",
        "review_adjustment": "复盘校准分",
        "review_sample_count": "复盘样本",
        "review_hit_rate": "历史命中率%",
        "review_avg_return": "历史均收%",
        "review_winrate_level": "胜率等级",
        "review_winrate_score": "胜率加减分",
        "review_rule_sample_count": "胜率样本",
        "review_rule_reason": "胜率规则原因",
        "执行等级": "执行等级",
        "执行过滤原因": "过滤原因",
        "next_day_risk_level": "隔日风险",
        "next_day_risk_score": "隔日风险分/100",
        "next_day_risk_reason": "风险原因",
        "prob_up": "上涨概率",
        "prob_down": "下跌概率",
        "pred_label": "预测标签",
        "signal_status": "状态",
        "volume_ratio_v3": "量比v3",
        "pct_5d": "5日涨跌%",
        "pct_10d": "10日涨跌%",
        "pct_20d": "20日涨跌%",
        "yaogu_v3_score": "妖股v3分/100",
        "yaogu_v3_raw_score": "原始分",
        "yaogu_v3_risk": "风险扣分",
        "yaogu_v3_level": "等级",
        "yaogu_v3_action": "操作建议",
        "yaogu_v3_reason": "入选原因",
        "next_return_pct": "验证收益%",
        "close_ratio_return_pct": "收盘比收益%",
        "return_calc_method": "收益算法",
        "hit": "命中",
        "big_win": "大赚",
        "big_loss": "大亏",
        "review_source": "价格来源",
    }
    return show[cols].rename(columns=rename)


def score_tone(value, red_high=True):
    try:
        v = float(value)
        if pd.isna(v):
            return "#cbd5e1"
    except Exception:
        return "#cbd5e1"

    v = float(np.clip(v, 0, 100))
    if not red_high:
        v = 100 - v

    if v >= 75:
        return "#ef4444"
    if v >= 60:
        return "#f87171"
    if v >= 45:
        return "#cbd5e1"
    if v >= 30:
        return "#86efac"
    return "#22c55e"


def compact_score(value):
    try:
        v = float(value)
        if pd.isna(v):
            return "N/A"
        return f"{v:.0f}/100"
    except Exception:
        return "N/A"


def compact_stage(value):
    text = str(value or "").strip()
    replacements = {
        "全球风险释放": "风险释放",
        "科技强风险偏好": "科技偏强",
        "散户亢奋": "亢奋",
        "活跃进攻": "进攻",
        "分歧修复": "修复",
        "低温观望": "低温",
    }
    return replacements.get(text, text)


def build_emotion_strategy(emotion, retail_radar=None, global_risk=None):
    emotion_score = get_num(emotion, "score")
    short_score = get_num(emotion, "short_score")
    rise_ratio = get_num(emotion, "rise_ratio")
    high_risk = get_num(emotion, "high_risk_ratio")
    avg_pct = get_num(emotion, "avg_pct")

    retail_score = get_num(retail_radar or {}, "score")
    crowding = get_num(retail_radar or {}, "crowding")
    loss_effect = get_num(retail_radar or {}, "loss_effect")
    global_score = get_num(global_risk or {}, "score", 50)

    reasons = []
    if emotion_score <= 35:
        reasons.append("情绪低位")
    if short_score >= 45:
        reasons.append("短线修复")
    if rise_ratio >= 50:
        reasons.append("上涨扩散")
    if high_risk >= 35:
        reasons.append("高风险升温")
    if retail_score >= 70 or crowding >= 60:
        reasons.append("散户偏热")
    if loss_effect >= 45:
        reasons.append("亏钱效应")
    if global_score < 40:
        reasons.append("外盘压制")

    if (emotion_score <= 35 and short_score >= 35 and high_risk < 35 and global_score >= 35):
        cycle = "冰点试错"
        action = "小仓低吸"
        position = "2-3成"
        color = "#22c55e"
        advice = "只看抗跌核心，不追高。"
    elif 35 < emotion_score <= 60 and short_score >= 45 and high_risk < 35:
        cycle = "修复低吸"
        action = "低吸核心"
        position = "3-5成"
        color = "#86efac"
        advice = "围绕主线核心，等分歧买。"
    elif 60 < emotion_score <= 75 and high_risk < 30 and retail_score < 70:
        cycle = "进攻持有"
        action = "持有去弱"
        position = "5-7成"
        color = "#f87171"
        advice = "持强不追弱，分批兑现。"
    elif emotion_score > 75 or retail_score >= 70 or crowding >= 60:
        cycle = "高潮减仓"
        action = "卖给追高"
        position = "2-4成"
        color = "#ef4444"
        advice = "不追一致高潮，优先降仓。"
    elif high_risk >= 35 or loss_effect >= 50 or avg_pct <= -2:
        cycle = "退潮防守"
        action = "控制回撤"
        position = "0-2成"
        color = "#22c55e"
        advice = "等亏钱效应收敛再试错。"
    else:
        cycle = "震荡观察"
        action = "等待确认"
        position = "2-4成"
        color = "#cbd5e1"
        advice = "等情绪方向和主线共振。"

    return {
        "cycle": cycle,
        "action": action,
        "position": position,
        "color": color,
        "advice": advice,
        "reasons": "；".join(reasons[:4]) if reasons else "暂无明显触发",
    }


def render_strategy_card(label, value, note, color="#cbd5e1"):
    st.markdown(
        f"""
        <div class="strategy-card">
            <div class="strategy-label">{label}</div>
            <div class="strategy-value" style="color:{color};">{value}</div>
            <div class="strategy-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_module_nav(active_key):
    st.caption("模块导航")
    route_keys = [item["key"] for item in PAGE_ROUTES]
    selected_key = st.radio(
        "模块导航",
        route_keys,
        index=route_keys.index(active_key),
        format_func=lambda key: f"{PAGE_BY_KEY[key]['icon']} {PAGE_BY_KEY[key]['label']}",
        horizontal=True,
        key="module_nav_choice",
        label_visibility="collapsed",
    )
    if selected_key != active_key:
        st.session_state["current_page_key"] = selected_key
        st.rerun()


# =========================
# 侧边栏
# =========================

st.sidebar.markdown("## 🚀 V6 控制台")
st.sidebar.caption("日常更新")

with st.sidebar.expander("🔁 页面自动刷新", expanded=False):
    auto_reload_page = st.checkbox("自动刷新网页", value=False)
    auto_reload_minutes = st.number_input(
        "刷新间隔（分钟）",
        min_value=1,
        max_value=60,
        value=30,
        step=1,
    )
    st.caption(f"页面加载时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    schedule_browser_autorefresh(auto_reload_page, int(auto_reload_minutes) * 60)

with st.sidebar.expander("🔄 一键流水线", expanded=True):
    run_update = st.checkbox("更新行情", value=True)
    run_train = st.checkbox("训练模型", value=True)
    run_yaogu = st.checkbox("生成妖股V3", value=True)
    run_filter = st.checkbox("刷新优质池", value=False)
    auto_start_daily_update = st.checkbox("打开页面自动补齐当天数据", value=True)
    auto_refresh_side_outputs = st.checkbox("加载时补齐当天子页面数据", value=False)

    if st.button("执行一键更新", use_container_width=True):
        logs = run_pipeline_fast(run_update, run_train, run_yaogu, run_filter)
        with st.expander("运行日志", expanded=True):
            for name, code, out, err in logs:
                if code == 0:
                    st.success(f"{name} 完成")
                else:
                    st.error(f"{name} 失败")
                if out:
                    st.code(out[-4000:])
                if err:
                    st.code(err[-4000:])
        st.rerun()

st.sidebar.caption("专项工具")
with st.sidebar.expander("⏱ 尾盘快照", expanded=False):
    preclose_date = read_csv_max_date(PRECLOSE_SIGNAL_PATH) if PRECLOSE_SIGNAL_PATH.exists() else ""
    official_signal_date = read_csv_max_date(SIGNAL_PATH)
    use_preclose_snapshot = st.checkbox(
        "使用尾盘快照数据",
        value=should_default_use_preclose_snapshot(),
        disabled=not PRECLOSE_SIGNAL_PATH.exists(),
        key="use_preclose_snapshot_current_only",
    )
    if PRECLOSE_SIGNAL_PATH.exists():
        st.caption(f"当前文件：{PRECLOSE_SIGNAL_PATH} ｜ 快照日期：{preclose_date or '未知'} ｜ 正式信号：{official_signal_date or '未知'}")
        if official_signal_date and preclose_date and pd.to_datetime(preclose_date, errors="coerce") < pd.to_datetime(official_signal_date, errors="coerce"):
            st.caption("尾盘快照早于正式信号，默认展示正式收盘数据。")
    else:
        st.caption("暂无尾盘快照文件。")

    if st.button("生成14:50尾盘快照", use_container_width=True):
        if not os.path.exists(PRECLOSE_SCRIPT):
            st.error(f"找不到 {PRECLOSE_SCRIPT}")
        else:
            code, out, err = run_python_script(PRECLOSE_SCRIPT)
            if code == 0:
                st.success("尾盘快照已生成")
                if out:
                    st.code(out[-4000:])
                st.rerun()
            else:
                st.error("尾盘快照生成失败")
                if out:
                    st.code(out[-4000:])
                if err:
                    st.code(err[-4000:])

with st.sidebar.expander("🌍 全球风险偏好", expanded=False):
    if GLOBAL_RISK_CSV_PATH.exists():
        st.caption(f"当前文件：{GLOBAL_RISK_CSV_PATH}")
    else:
        st.caption("暂无全球风险偏好文件。")

    if st.button("生成全球风险偏好指数", use_container_width=True):
        try:
            from global_risk_appetite import generate_global_risk_appetite

            out_df, summary = generate_global_risk_appetite()
            if out_df.empty:
                st.error("全球风险偏好生成失败：数据为空")
            else:
                st.success(f"已生成：{summary['stage']}，评分 {format_score(summary['score'])}")
                if summary.get("missing"):
                    st.warning("缺失：" + "、".join(summary["missing"]))
                st.rerun()
        except Exception as exc:
            st.error(f"全球风险偏好生成失败：{exc}")

with st.sidebar.expander("🇺🇸 美股隔夜", expanded=False):
    if US_OVERNIGHT_PATH.exists():
        st.caption(f"当前文件：{US_OVERNIGHT_PATH}")
    else:
        st.caption("暂无美股隔夜风向文件。")

    if st.button("生成美股隔夜风向", use_container_width=True):
        try:
            from us_daily_report_module import generate_us_daily_report

            _, _, index_df, sector_df, mega_df = generate_us_daily_report()
            out_df, summary = build_us_overnight_signal(index_df, sector_df, mega_df)
            if out_df.empty:
                st.error("美股隔夜风向生成失败：数据为空")
            else:
                US_OVERNIGHT_PATH.parent.mkdir(parents=True, exist_ok=True)
                out_df.to_csv(US_OVERNIGHT_PATH, index=False, encoding="utf-8-sig")
                sync_csv(US_OVERNIGHT_PATH)
                st.success(f"已生成：{summary['stage']}，外盘分 {format_score(summary['score'])}")
                st.rerun()
        except Exception as exc:
            st.error(f"美股隔夜风向生成失败：{exc}")

with st.sidebar.expander("🧠 每日市场情报", expanded=False):
    intel_date = st.text_input("情报日期", datetime.now().strftime("%Y-%m-%d"))
    if MARKET_INTEL_LATEST_PATH.exists():
        st.caption(f"当前文件：{MARKET_INTEL_LATEST_PATH}")
    else:
        st.caption("暂无每日市场情报文件。")

    if st.button("生成每日市场情报", use_container_width=True):
        if not os.path.exists(MARKET_INTEL_SCRIPT):
            st.error(f"找不到 {MARKET_INTEL_SCRIPT}")
        else:
            result = subprocess.run(
                [sys.executable, MARKET_INTEL_SCRIPT, "--date", intel_date],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                st.success("每日市场情报已生成")
                if result.stdout:
                    st.code(result.stdout[-4000:])
                st.rerun()
            else:
                st.error("每日市场情报生成失败")
                if result.stdout:
                    st.code(result.stdout[-4000:])
                if result.stderr:
                    st.code(result.stderr[-4000:])

with st.sidebar.expander("🧨 妖股识别Top10", expanded=False):
    yaogu_daily_date = st.text_input("妖股识别日期", get_current_trade_date_from_signal())
    if YAOGU_DAILY_TOP10_PATH.exists():
        st.caption(f"当前文件：{YAOGU_DAILY_TOP10_PATH}")
    else:
        st.caption("暂无妖股Top10文件。")

    if st.button("生成妖股潜力Top10", use_container_width=True):
        if not os.path.exists(YAOGU_DAILY_SCRIPT):
            st.error(f"找不到 {YAOGU_DAILY_SCRIPT}")
        else:
            result = subprocess.run(
                [sys.executable, YAOGU_DAILY_SCRIPT, "--date", yaogu_daily_date],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                st.success("妖股潜力Top10已生成")
                if result.stdout:
                    st.code(result.stdout[-4000:])
                st.rerun()
            else:
                st.error("妖股潜力Top10生成失败")
                if result.stdout:
                    st.code(result.stdout[-4000:])
                if result.stderr:
                    st.code(result.stderr[-4000:])

PAGE_OPTIONS = [
    "🏆 作战总览",
    "🎯 个股与妖股",
    "📈 情绪雷达",
    "🔁 板块资金",
    "🌍 外盘情报",
    "📝 复盘日报",
    "📋 全部数据",
]
PAGE_ROUTES = [
    {"key": "ops", "label": "作战总览", "icon": "🏆", "page": "🏆 作战总览"},
    {"key": "stocks", "label": "个股与妖股", "icon": "🎯", "page": "🎯 个股与妖股"},
    {"key": "emotion", "label": "情绪雷达", "icon": "📈", "page": "📈 情绪雷达"},
    {"key": "sector", "label": "板块资金", "icon": "🔁", "page": "🔁 板块资金"},
    {"key": "intel", "label": "外盘情报", "icon": "🌍", "page": "🌍 外盘情报"},
    {"key": "review", "label": "复盘日报", "icon": "📝", "page": "📝 复盘日报"},
    {"key": "data", "label": "全部数据", "icon": "📋", "page": "📋 全部数据"},
]
PAGE_BY_KEY = {item["key"]: item for item in PAGE_ROUTES}
if "current_page_key" not in st.session_state:
    st.session_state["current_page_key"] = PAGE_ROUTES[0]["key"]
page_key = str(st.session_state.get("current_page_key", PAGE_ROUTES[0]["key"]))
if page_key not in PAGE_BY_KEY:
    page_key = PAGE_ROUTES[0]["key"]
    st.session_state["current_page_key"] = page_key
current_page = PAGE_BY_KEY[page_key]["page"]

st.sidebar.markdown("### 🔍 筛选条件")
only_clean_pool = st.sidebar.checkbox("只看优质池", value=False)
min_model_score = st.sidebar.slider("最低模型分（满分100）", 0, 100, 0)
min_rainbow_score = st.sidebar.slider("最低趋势分（满分100）", 0, 100, 0)
min_main_force_score = st.sidebar.slider("最低主力分（满分100）", 0, 100, 0)
keyword = st.sidebar.text_input("搜索股票/行业/题材", "")
use_review_calibration = st.sidebar.checkbox("启用复盘胜率校准", value=True)
exclude_high_next_day_risk = st.sidebar.checkbox("剔除隔日高回撤风险", value=True)
max_next_day_risk_score = st.sidebar.slider("最高隔日风险分（满分100）", 0, 100, 49)
only_actionable = st.sidebar.checkbox("只看可交易/观察候选", value=True)


# =========================
# 数据加载
# =========================

page_auto_update_status = None
if auto_start_daily_update:
    page_auto_update_status = ensure_daily_auto_update(latest_available_target_date())
    auto_message = page_auto_update_status.get("message", "")
    if page_auto_update_status.get("started"):
        st.sidebar.success(auto_message)
    elif page_auto_update_status.get("lock", {}).get("active"):
        st.sidebar.info(auto_message)
        latest_log = tail_auto_update_log(lines=5)
        if latest_log:
            with st.sidebar.expander("后台更新最新日志", expanded=False):
                st.code(latest_log)
    elif auto_message:
        st.sidebar.caption(auto_message)

active_signal_path = PRECLOSE_SIGNAL_PATH if use_preclose_snapshot and PRECLOSE_SIGNAL_PATH.exists() else SIGNAL_PATH
(
    signal_df,
    signal_date,
    yaogu_df,
    yaogu_date,
    base_df,
    active_data_label,
    leader_df,
    emotion,
) = build_base_market_context(
    str(active_signal_path),
    file_version(active_signal_path),
    file_version(YAOGU_PATH),
    use_preclose_snapshot,
)
if signal_df.empty:
    st.error(f"找不到 {active_signal_path}，请先生成信号数据")
    st.stop()
target_trade_date = yaogu_date or signal_date

if auto_refresh_side_outputs and target_trade_date and not use_preclose_snapshot:
    refresh_logs = refresh_current_day_side_outputs(target_trade_date)
else:
    refresh_logs = []

if auto_refresh_side_outputs:
    st.sidebar.caption(f"子页面目标日期：{target_trade_date or '未知'}")
    shown_logs = refresh_logs or st.session_state.get("side_outputs_refresh_logs", [])
    if refresh_logs:
        with st.sidebar.expander("当天子页面自动刷新结果", expanded=True):
            for item in refresh_logs:
                text = f"{item['name']}：{item['message']}"
                if item["status"] == "ok":
                    st.success(text)
                else:
                    st.error(text)
    elif shown_logs:
        st.sidebar.caption("当天子页面数据本轮已检查。")

need_review_history = use_review_calibration or current_page == "📝 复盘日报"
review_history = load_review_history() if need_review_history else pd.DataFrame()
learning_review_history = filter_review_history_for_learning(review_history) if not review_history.empty else pd.DataFrame()
review_stats = pd.DataFrame()
winrate_rule_stats = build_winrate_rule_stats(learning_review_history, min_samples=10) if not learning_review_history.empty else pd.DataFrame()
if use_review_calibration:
    leader_df, review_stats = apply_review_calibration(leader_df, review_history)
else:
    leader_df["optimized_score"] = pd.to_numeric(leader_df.get("leader_score", 0), errors="coerce").fillna(0)
    leader_df["review_winrate_score"] = 0.0
    leader_df["review_winrate_level"] = "中"
    leader_df["review_rule_sample_count"] = 0
    leader_df["review_rule_reason"] = "未启用复盘胜率校准"
leader_df = add_next_day_risk_control(leader_df)
leader_df = add_execution_gate(leader_df)
if use_review_calibration:
    leader_df = score_candidates_with_winrate(leader_df, winrate_rule_stats, min_samples=10)
    leader_df["optimized_score"] = (
        pd.to_numeric(leader_df.get("optimized_score", 0), errors="coerce").fillna(0)
        + pd.to_numeric(leader_df.get("review_winrate_score", 0), errors="coerce").fillna(0)
    )
    leader_df = leader_df.sort_values("optimized_score", ascending=False).reset_index(drop=True)
    leader_df = add_execution_gate(leader_df)
mainline_df = identify_mainlines(leader_df)
ladder_df = build_limit_up_ladder(leader_df)
emotion = market_emotion(base_df, leader_df)
emotion_trend_df = pd.DataFrame()
market_intel, market_intel_tables = {}, {}
yaogu_daily_df, yaogu_daily_summary = pd.DataFrame(), {}
sector_daily_df, sector_monthly_df, sector_latest_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
retail_radar, retail_factor_df, retail_crowded_df, retail_risk_df, retail_industry_df = build_retail_sentiment_radar(
    base_df,
    leader_df,
    None,
    None,
)
global_risk_df, global_risk = load_global_risk_appetite()
us_overnight_df, us_overnight = load_us_overnight_signal()

if current_page == "📈 情绪雷达":
    emotion_trend_df = build_emotion_trend(days=80, market_version=file_version(MARKET_DATA_PATH))
    market_intel, market_intel_tables = load_market_intel()
    retail_radar, retail_factor_df, retail_crowded_df, retail_risk_df, retail_industry_df = build_retail_sentiment_radar(
        base_df,
        leader_df,
        emotion_trend_df,
        market_intel,
    )
elif current_page == "🌍 外盘情报":
    market_intel, market_intel_tables = load_market_intel()
elif current_page == "🎯 个股与妖股":
    yaogu_daily_df, yaogu_daily_summary = load_yaogu_daily()
elif current_page == "🔁 板块资金":
    sector_daily_df, sector_monthly_df, sector_latest_df = load_sector_rotation_data()
emotion_strategy = build_emotion_strategy(emotion, retail_radar, global_risk)

filtered = leader_df.copy()
if use_review_calibration and "review_winrate_level" in filtered.columns:
    filtered, avoided_candidates = apply_winrate_default_filter(filtered)
else:
    avoided_candidates = pd.DataFrame()

for col, threshold in [
    ("model_score", min_model_score),
    ("rainbow_score", min_rainbow_score),
    ("main_force_score", min_main_force_score),
]:
    if col in filtered.columns:
        filtered = filtered[pd.to_numeric(filtered[col], errors="coerce").fillna(0) >= threshold]

if only_clean_pool and "is_clean_pool" in filtered.columns:
    filtered = filtered[filtered["is_clean_pool"] == True]

if exclude_high_next_day_risk and "next_day_risk_score" in filtered.columns:
    filtered = filtered[pd.to_numeric(filtered["next_day_risk_score"], errors="coerce").fillna(100) <= max_next_day_risk_score]

if only_actionable and "执行等级" in filtered.columns:
    filtered = filtered[filtered["执行等级"].isin(["可交易", "观察"])]

archive_candidates = leader_df.copy()
if "symbol" in archive_candidates.columns and "symbol" in filtered.columns:
    included_symbols = set(filtered["symbol"].astype(str))
    archive_candidates["included_in_default"] = archive_candidates["symbol"].astype(str).isin(included_symbols)
else:
    archive_candidates["included_in_default"] = False

if keyword.strip():
    key = keyword.strip()
    mask = (
        filtered["display_name"].astype(str).str.contains(key, case=False, na=False)
        | filtered["industry"].astype(str).str.contains(key, case=False, na=False)
        | filtered["board"].astype(str).str.contains(key, case=False, na=False)
        | filtered["themes"].astype(str).str.contains(key, case=False, na=False)
        | filtered["symbol"].astype(str).str.contains(key, case=False, na=False)
    )
    filtered = filtered[mask]

last_date = infer_df_trade_date(leader_df) or infer_df_trade_date(base_df) or signal_date or datetime.now().strftime("%Y-%m-%d")
focus_summary_df, focus_history_df, focus_source_note = pd.DataFrame(), pd.DataFrame(), ""

if auto_refresh_side_outputs and last_date:
    report_key = f"daily_report_autogen_{last_date}"
    report_path = get_current_daily_report_path(last_date)
    if not report_path.exists() and not st.session_state.get(report_key):
        try:
            report_retail_radar = retail_radar
            if report_retail_radar.get("stage") == "未展开":
                report_retail_radar, _, _, _, _ = build_retail_sentiment_radar(base_df, leader_df, None, None)
            generated_path = generate_daily_report(base_df, filtered, mainline_df, ladder_df, emotion, report_retail_radar, global_risk)
            st.session_state[report_key] = True
            st.session_state["daily_report_autogen_status"] = f"已生成当前交易日日报：{generated_path.name}"
        except Exception as exc:
            st.session_state[report_key] = True
            st.session_state["daily_report_autogen_status"] = f"当前交易日日报自动生成失败：{exc}"

if auto_refresh_side_outputs and st.session_state.get("daily_report_autogen_status"):
    st.sidebar.caption(st.session_state["daily_report_autogen_status"])

stale_signal_warning = (
    signal_date is not None
    and last_date is not None
    and pd.to_datetime(signal_date, errors="coerce") < pd.to_datetime(last_date, errors="coerce")
)


# =========================
# 顶部
# =========================

st.markdown(
    f"""
    <div class="hero">
        <div class="hero-title">🚀 A股量化交易终端 V6</div>
        <div class="hero-sub">
            最新交易日：{last_date} ｜ 数据源：{active_data_label} ｜ 一键流水线 + 主线识别 + 龙头识别 + 连板梯队 + 自动日报
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if stale_signal_warning:
    st.warning(f"latest_stock_signals.csv 日期仍是 {signal_date}，当前展示使用 {active_data_label} 的 {last_date} 数据。后续自动流水线会在妖股V3生成后同步正式信号文件；也可以在侧边栏执行一键更新。")

c1, c2, c3, c4 = st.columns(4, gap="small")
with c1:
    render_metric_card("市场阶段", compact_stage(emotion["stage"]), "模型/趋势/主力", score_tone(emotion["score"]))
with c2:
    render_metric_card("情绪分", compact_score(emotion["score"]), "越高越强", score_tone(emotion["score"]))
with c3:
    render_metric_card("高风险占比", f"{emotion['high_risk_ratio']}%", "越高越危险", score_tone(emotion["high_risk_ratio"]))
with c4:
    render_metric_card("全球风险", compact_stage(global_risk["stage"]), compact_score(global_risk["score"]), score_tone(global_risk["score"]))

st.markdown('<div class="metric-row-spacer"></div>', unsafe_allow_html=True)
m1, m2, m3, m4, m5 = st.columns(5, gap="small")
with m1:
    render_metric_card("短线情绪", compact_stage(emotion["short_stage"]), compact_score(emotion["short_score"]), score_tone(emotion["short_score"]))
with m2:
    render_metric_card("上涨占比", f"{emotion['rise_ratio']}%", f"均涨 {emotion.get('avg_pct', 0)}%", score_tone(emotion["rise_ratio"]))
with m3:
    render_metric_card("最热行业", emotion["hot_industry"], "平均模型分", "#cbd5e1")
with m4:
    render_metric_card("散户温度", compact_stage(retail_radar["stage"]), compact_score(retail_radar["score"]), score_tone(retail_radar["score"]))
with m5:
    render_metric_card("美股隔夜", compact_stage(us_overnight["stage"]), compact_score(us_overnight["score"]), score_tone(us_overnight["score"]))

if use_review_calibration and not avoided_candidates.empty:
    st.caption(f"胜率优先过滤：已从核心候选中暂避 {len(avoided_candidates)} 只历史低胜率组合，仍可在胜率学习诊断中查看。")

st.markdown('<h3 class="strategy-heading">今日执行策略</h3>', unsafe_allow_html=True)
s1, s2, s3, s4 = st.columns(4, gap="small")
with s1:
    render_strategy_card("情绪周期", emotion_strategy["cycle"], emotion_strategy["reasons"], emotion_strategy["color"])
with s2:
    render_strategy_card("交易动作", emotion_strategy["action"], emotion_strategy["advice"], emotion_strategy["color"])
with s3:
    render_strategy_card("建议仓位", emotion_strategy["position"], "随个股买卖点分批执行", emotion_strategy["color"])
with s4:
    render_strategy_card("执行纪律", "低吸/减仓", "低位回升买核心，高位亢奋卖核心", "#cbd5e1")

render_module_nav(page_key)


# =========================
# 主体
# =========================

if current_page == "🏆 作战总览":
    st.subheader("Top3 核心作战卡")
    top3 = filtered.head(3)
    if top3.empty:
        st.warning("当前没有符合交易门槛的候选。模型分、预测标签或隔日风险不支持时，系统应默认空仓/等待。")
    else:
        cols = st.columns(3)
        for i, (_, row) in enumerate(top3.iterrows()):
            with cols[i]:
                render_battle_card(row, i + 1)

    st.subheader("今日核心候选池")
    if "执行等级" in leader_df.columns:
        gate_counts = leader_df["执行等级"].value_counts().to_dict()
        st.caption(
            f"执行门槛统计：可交易 {gate_counts.get('可交易', 0)} ｜ "
            f"观察 {gate_counts.get('观察', 0)} ｜ 不建议 {gate_counts.get('不建议', 0)}"
        )
    render_dataframe(display_table(filtered.head(30)), use_container_width=True, hide_index=True)

elif current_page == "🎯 个股与妖股":
    stock_view = st.radio("个股视图", ["🧨 妖股Top10", "🎯 重点个股", "👑 龙头识别"], horizontal=True)
    if stock_view == "🧨 妖股Top10":
        st.subheader("今日妖股潜力 Top 10")
        if yaogu_daily_df.empty:
            st.info("暂无妖股识别结果。请在侧边栏点击“生成妖股潜力Top10”。")
        else:
            y1, y2, y3, y4 = st.columns(4)
            y1.metric("识别日期", yaogu_daily_summary.get("date", ""))
            y2.metric("涨停股", yaogu_daily_summary.get("total_limit_up", len(yaogu_daily_df)))
            y3.metric("龙虎榜涨停", yaogu_daily_summary.get("lhb_limit_up", 0))
            y4.metric("最强板块", yaogu_daily_summary.get("top_industry", ""))

            if yaogu_daily_summary.get("notes"):
                with st.expander("数据源说明", expanded=False):
                    for note in yaogu_daily_summary["notes"]:
                        st.info(note)
            if yaogu_daily_summary.get("errors"):
                with st.expander("抓取异常", expanded=False):
                    for err in yaogu_daily_summary["errors"]:
                        st.error(err)

            render_dataframe(display_yaogu_daily(yaogu_daily_df), use_container_width=True, hide_index=True)

    elif stock_view == "🎯 重点个股":
        focus_summary_df, focus_history_df, focus_source_note = build_focus_stock_data(signal_df, yaogu_df, leader_df, last_date)
        st.subheader("重点个股跟踪")
        st.caption("重点跟踪：中微公司、比亚迪、豪威集团、概伦电子、拓普集团。页面优先使用本地信号和历史行情；缺失或过期时会用 BaoStock 单独补拉历史日线。")
        if focus_source_note:
            st.info(focus_source_note)

        if focus_summary_df.empty:
            st.warning("暂无重点个股数据。")
        else:
            render_dataframe(focus_summary_df.drop(columns=["symbol"], errors="ignore"), use_container_width=True, hide_index=True)
            render_focus_chart_fragment(focus_history_df)
            st.markdown("#### 买卖点提醒复盘")
            review_period = st.radio("复盘口径", ["日线", "周线", "月线"], horizontal=True, key="focus_review_period")
            focus_signals, focus_review_summary, focus_thresholds = review_focus_trade_signals(focus_history_df, review_period)
            if focus_review_summary.empty:
                st.info("当前历史样本不足，暂时无法复盘买卖点准确率。")
            else:
                latest_signals = focus_signals.sort_values("date", ascending=False).head(12).copy()
                latest_signals["日期"] = pd.to_datetime(latest_signals["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                latest_signals["股票"] = latest_signals["name"]
                latest_signals["分数"] = pd.to_numeric(latest_signals["signal_score"], errors="coerce").round(0).astype(int)
                for col in ["ret_1d", "ret_3d", "ret_5d", "ret_10d", "direction_return_5d"]:
                    latest_signals[col] = pd.to_numeric(latest_signals[col], errors="coerce").round(2)
                show_latest_cols = ["日期", "股票", "信号", "分数", "原因", "ret_1d", "ret_3d", "ret_5d", "ret_10d", "direction_return_5d"]
                latest_show = latest_signals[show_latest_cols].rename(
                    columns={
                        "ret_1d": "后1日涨跌%",
                        "ret_3d": "后3日涨跌%",
                        "ret_5d": "后5日涨跌%",
                        "ret_10d": "后10日涨跌%",
                        "direction_return_5d": "5日方向收益%",
                    }
                )

                review_show = focus_review_summary.copy()
                for col in ["五日命中率", "十日命中率", "一日方向收益", "三日方向收益", "五日方向收益", "十日方向收益", "十日最大顺向", "十日最大逆向"]:
                    if col in review_show.columns:
                        review_show[col] = pd.to_numeric(review_show[col], errors="coerce").round(2)
                render_dataframe(review_show, use_container_width=True, hide_index=True)

                if not focus_thresholds.empty:
                    best_thresholds = focus_thresholds.groupby("方向", as_index=False).head(1).copy()
                    for col in ["五日命中率", "五日方向收益", "十日方向收益", "稳定性分"]:
                        best_thresholds[col] = pd.to_numeric(best_thresholds[col], errors="coerce").round(2)
                    st.markdown("#### 当前样本最优阈值")
                    render_dataframe(best_thresholds, use_container_width=True, hide_index=True)
                    advice_bits = []
                    for _, row in best_thresholds.iterrows():
                        advice_bits.append(
                            f"{row['方向']}分数 >= {int(row['阈值'])}（样本{int(row['样本数'])}，5日命中{row['五日命中率']:.1f}%）"
                        )
                    if advice_bits:
                        st.success("建议执行过滤：" + "；".join(advice_bits) + "。样本少时只作为复盘参考。")

                st.markdown("#### 最近信号事后表现")
                render_dataframe(latest_show, use_container_width=True, hide_index=True)
            render_focus_recent_history(focus_history_df)

    else:
        st.subheader("龙头识别系统")
        render_dataframe(display_table(filtered.head(50)), use_container_width=True, hide_index=True)

        if not filtered.empty:
            st.markdown("#### 龙头类型分布")
            st.bar_chart(filtered["龙头类型"].value_counts())

elif current_page == "📈 情绪雷达":
    emotion_view = st.radio("情绪视图", ["📈 情绪趋势", "📡 散户雷达"], horizontal=True)
    if emotion_view == "📈 情绪趋势":
        st.subheader("情绪趋势")
    else:
        st.subheader("散户情绪雷达")

    if emotion_view == "📈 情绪趋势":
        st.markdown("#### 情绪周期策略")
        e1, e2, e3, e4 = st.columns(4, gap="small")
        with e1:
            render_strategy_card("当前周期", emotion_strategy["cycle"], emotion_strategy["reasons"], emotion_strategy["color"])
        with e2:
            render_strategy_card("当前动作", emotion_strategy["action"], emotion_strategy["advice"], emotion_strategy["color"])
        with e3:
            render_strategy_card("仓位区间", emotion_strategy["position"], "按核心股买卖点分批", emotion_strategy["color"])
        with e4:
            render_strategy_card("交易原则", "反向情绪", "修复初期买，高位亢奋卖", "#cbd5e1")

        strategy_rules = pd.DataFrame(
            [
                {"情绪区间": "<30", "阶段": "冰点观察", "动作": "不急买", "重点": "等止跌和修复信号"},
                {"情绪区间": "30-45", "阶段": "冰点试错", "动作": "小仓低吸", "重点": "只看抗跌核心"},
                {"情绪区间": "45-65", "阶段": "修复确认", "动作": "跟主线核心", "重点": "分歧买，不追高"},
                {"情绪区间": "65-75", "阶段": "进攻持有", "动作": "持强去弱", "重点": "观察高风险占比"},
                {"情绪区间": ">75", "阶段": "高潮区", "动作": "逐步减仓", "重点": "卖给追高资金"},
            ]
        )
        render_dataframe(strategy_rules, use_container_width=True, hide_index=True)

        if emotion_trend_df.empty:
            st.info("暂无情绪趋势数据。")
        else:
            latest_trend = emotion_trend_df.iloc[-1]
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("趋势状态", latest_trend["趋势状态"])
            t2.metric("情绪MA3", format_score(latest_trend["情绪MA3"]) if pd.notna(latest_trend["情绪MA3"]) else "N/A")
            t3.metric("3日斜率", f"{latest_trend['3日斜率']:+.2f}" if pd.notna(latest_trend["3日斜率"]) else "N/A")
            t4.metric("短线MA3", format_score(latest_trend["短线MA3"]) if pd.notna(latest_trend["短线MA3"]) else "N/A")

            chart_df = emotion_trend_df.set_index("date")[["情绪分", "情绪MA3", "情绪MA5", "短线分"]]
            st.line_chart(chart_df, use_container_width=True)
            render_dataframe(emotion_trend_df.sort_values("date", ascending=False), use_container_width=True, hide_index=True)
    else:
        r1, r2, r3, r4, r5, r6 = st.columns(6)
        r1.metric("散户阶段", retail_radar["stage"])
        r2.metric("散户温度", format_score(retail_radar["score"]))
        r3.metric("追涨热度", format_score(retail_radar["chase_heat"]))
        r4.metric("亏钱效应", format_score(retail_radar["loss_effect"]))
        r5.metric("拥挤风险", format_score(retail_radar["crowding"]))
        r6.metric("风险等级", retail_radar["risk_level"])
        st.caption("所有散户雷达分值满分均为100。温度/参与/投机越高代表情绪越活跃；亏钱效应/拥挤风险越高代表风险越高。 " + retail_radar["advice"])

        if retail_factor_df.empty:
            st.info("暂无散户情绪数据。")
        else:
            factor_chart = retail_factor_df.set_index("指标")["分值"]
            st.bar_chart(factor_chart, use_container_width=True)
            render_dataframe(retail_factor_df, use_container_width=True, hide_index=True)

            left, right = st.columns(2)
            with left:
                st.markdown("#### 追涨拥挤个股")
                if retail_crowded_df.empty:
                    st.info("暂无明显追涨拥挤样本。")
                else:
                    render_dataframe(retail_crowded_df, use_container_width=True, hide_index=True)
            with right:
                st.markdown("#### 隔日风险样本")
                if retail_risk_df.empty:
                    st.info("暂无明显隔日风险样本。")
                else:
                    render_dataframe(retail_risk_df, use_container_width=True, hide_index=True)

            st.markdown("#### 板块跟风热度")
            if retail_industry_df.empty:
                st.info("暂无板块跟风数据。")
            else:
                st.bar_chart(retail_industry_df.set_index("行业")["跟风热度"], use_container_width=True)
                render_dataframe(retail_industry_df, use_container_width=True, hide_index=True)

elif current_page == "🔁 板块资金":
    sector_view = st.radio("板块视图", ["🔁 板块轮动", "📊 主线识别", "🔥 连板梯队"], horizontal=True)
    if sector_view == "📊 主线识别":
        st.subheader("主线识别系统")
        if mainline_df.empty:
            st.info("暂无主线数据。")
        else:
            render_dataframe(mainline_df, use_container_width=True, hide_index=True)
            st.bar_chart(mainline_df.set_index("主线").head(15)["主线强度"])
    elif sector_view == "🔥 连板梯队":
        st.subheader("连板梯队")
        if ladder_df.empty:
            st.info("当前没有可识别的涨停/连板数据。精确连板需要接入真实涨停板历史数据。")
        else:
            render_dataframe(ladder_df, use_container_width=True, hide_index=True)
    else:
        st.subheader("板块轮动与资金去向")
        st.caption("口径：用本地日线的成交额占比、成交额占比5日变化、板块涨跌幅和上涨扩散度做代理指标；这不是交易所真实净流入。")

        rotation_date = read_csv_max_date(SECTOR_ROTATION_DAILY_PATH)
        rotation_stale = last_date and (not rotation_date or pd.to_datetime(rotation_date, errors="coerce") < pd.to_datetime(last_date, errors="coerce"))

        rctrl1, rctrl2 = st.columns([1, 3])
        with rctrl1:
            if st.button("生成/刷新板块轮动", use_container_width=True):
                code, out, err = run_python_script(SECTOR_ROTATION_SCRIPT)
                if code == 0:
                    load_sector_rotation_cached.clear()
                    st.success((out or "板块轮动数据已刷新。")[-800:])
                    st.rerun()
                else:
                    st.error((err or out or "板块轮动生成失败。")[-1200:])
        with rctrl2:
            if sector_daily_df.empty or sector_monthly_df.empty:
                st.info("暂无板块轮动数据。点击左侧按钮生成。")
            elif rotation_stale:
                st.warning(f"板块轮动数据日期为 {rotation_date}，当前交易日为 {last_date}。建议刷新一次。")
            else:
                st.success(f"板块轮动数据已是最新：{rotation_date}")

        if not sector_daily_df.empty and not sector_monthly_df.empty:
            if "sector_type" not in sector_daily_df.columns:
                sector_daily_df["sector_type"] = "行业"
            if "sector_type" not in sector_monthly_df.columns:
                sector_monthly_df["sector_type"] = "行业"
            if "sector_type" not in sector_latest_df.columns:
                sector_latest_df["sector_type"] = "行业"
            sector_types = sorted(sector_daily_df["sector_type"].dropna().astype(str).unique())
            preferred_type = "行业" if "行业" in sector_types else sector_types[0]
            sector_type = st.selectbox("统计口径", sector_types, index=sector_types.index(preferred_type))
            sector_daily_view = sector_daily_df[sector_daily_df["sector_type"].astype(str) == sector_type].copy()
            sector_monthly_view = sector_monthly_df[sector_monthly_df["sector_type"].astype(str) == sector_type].copy()
            sector_latest_view = sector_latest_df[sector_latest_df["sector_type"].astype(str) == sector_type].copy()
            if sector_daily_view.empty or sector_monthly_view.empty:
                st.info(f"{sector_type} 口径暂无可展示数据。")
                st.stop()

            latest_rotation_date = sector_daily_view["date"].max()
            latest_show = sector_latest_view.copy()
            if latest_show.empty:
                latest_show = sector_daily_view[sector_daily_view["date"] == latest_rotation_date].copy()

            k1, k2, k3, k4 = st.columns(4)
            top_sector = latest_show.sort_values("rotation_score", ascending=False).head(1)
            flow_sector = latest_show.sort_values("amount_share", ascending=False).head(1)
            weak_sector = latest_show.sort_values("weighted_pct", ascending=True).head(1)
            k1.metric("轮动日期", latest_rotation_date)
            k2.metric("最强板块", top_sector["sector"].iloc[0] if not top_sector.empty else "N/A")
            k3.metric("成交额占比最高", flow_sector["sector"].iloc[0] if not flow_sector.empty else "N/A")
            k4.metric("最弱板块", weak_sector["sector"].iloc[0] if not weak_sector.empty else "N/A")

            left, right = st.columns(2)
            with left:
                st.markdown("#### 今日资金去向 Top 15")
                flow_cols = [
                    "sector", "amount_share", "amount_share_delta_5d", "weighted_pct",
                    "up_ratio", "strong_ratio", "rotation_score", "rank_rotation",
                ]
                flow_cols = [col for col in flow_cols if col in latest_show.columns]
                flow_table = latest_show.sort_values("amount_share", ascending=False).head(15)[flow_cols].copy()
                flow_table = flow_table.rename(columns={
                    "sector": "板块",
                    "amount_share": "成交额占比%",
                    "amount_share_delta_5d": "占比5日变化",
                    "weighted_pct": "成交额加权涨跌%",
                    "up_ratio": "上涨占比%",
                    "strong_ratio": "强势股占比%",
                    "rotation_score": "轮动分",
                    "rank_rotation": "轮动排名",
                })
                render_dataframe(flow_table.round(2), use_container_width=True, hide_index=True)

            with right:
                st.markdown("#### 今日强弱分化")
                bar_df = latest_show.sort_values("rotation_score", ascending=False).head(12).copy()
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=bar_df["sector"],
                    y=bar_df["rotation_score"],
                    marker_color="#38bdf8",
                    name="轮动分",
                ))
                fig.update_layout(
                    height=360,
                    margin=dict(l=10, r=10, t=20, b=90),
                    yaxis_title="轮动分",
                    xaxis_tickangle=-35,
                    template="plotly_dark",
                )
                st.plotly_chart(fig, use_container_width=True)

            available_months = sorted(sector_monthly_view["month"].dropna().astype(str).unique(), reverse=True)
            selected_month = st.selectbox("选择月份", available_months, index=0)
            month_daily = sector_daily_view[sector_daily_view["month"].astype(str) == selected_month].copy()
            month_rank = sector_monthly_view[sector_monthly_view["month"].astype(str) == selected_month].copy()

            st.markdown("#### 月度板块强弱榜")
            month_cols = [
                "sector", "stage", "monthly_rotation_score", "rank_month", "monthly_return_proxy",
                "avg_amount_share", "top3_days", "avg_up_ratio", "limit_like_count",
            ]
            month_cols = [col for col in month_cols if col in month_rank.columns]
            month_table = month_rank.sort_values("rank_month").head(30)[month_cols].copy()
            month_table = month_table.rename(columns={
                "sector": "板块",
                "stage": "阶段",
                "monthly_rotation_score": "月度轮动分",
                "rank_month": "月度排名",
                "monthly_return_proxy": "月度收益代理%",
                "avg_amount_share": "平均成交额占比%",
                "top3_days": "进前三天数",
                "avg_up_ratio": "平均上涨占比%",
                "limit_like_count": "涨停代理数",
            })
            render_dataframe(month_table.round(2), use_container_width=True, hide_index=True)

            st.markdown("#### 月度轮动热力图")
            top_n = st.slider("热力图显示板块数", 8, 30, 18)
            top_sectors = month_rank.sort_values("monthly_rotation_score", ascending=False)["sector"].head(top_n).tolist()
            heat = month_daily[month_daily["sector"].isin(top_sectors)].copy()
            if heat.empty:
                st.info("该月份暂无可展示的日度轮动数据。")
            else:
                heat_pivot = heat.pivot_table(index="sector", columns="date", values="rotation_score", aggfunc="mean")
                heat_pivot = heat_pivot.reindex(top_sectors)
                heat_fig = go.Figure(data=go.Heatmap(
                    z=heat_pivot.values,
                    x=heat_pivot.columns,
                    y=heat_pivot.index,
                    colorscale="RdYlGn",
                    colorbar=dict(title="轮动分"),
                ))
                heat_fig.update_layout(
                    height=max(420, top_n * 24),
                    margin=dict(l=100, r=10, t=20, b=80),
                    template="plotly_dark",
                    xaxis_tickangle=-45,
                )
                st.plotly_chart(heat_fig, use_container_width=True)

            st.markdown("#### 资金占比与轮动强度走势")
            default_sectors = month_rank.sort_values("monthly_rotation_score", ascending=False)["sector"].head(5).tolist()
            selected_sectors = st.multiselect("选择板块", sorted(sector_daily_view["sector"].dropna().unique()), default=default_sectors)
            trend_days = st.slider("回看交易日", 20, 180, 60)
            if selected_sectors:
                trend = sector_daily_view[sector_daily_view["sector"].isin(selected_sectors)].copy()
                trend["date_dt"] = pd.to_datetime(trend["date"], errors="coerce")
                latest_dt = trend["date_dt"].max()
                if pd.notna(latest_dt):
                    trend = trend[trend["date_dt"] >= latest_dt - pd.Timedelta(days=trend_days * 2)]
                    keep_dates = sorted(trend["date"].dropna().unique())[-trend_days:]
                    trend = trend[trend["date"].isin(keep_dates)]

                line_fig = go.Figure()
                for sector in selected_sectors:
                    one = trend[trend["sector"] == sector].sort_values("date")
                    line_fig.add_trace(go.Scatter(
                        x=one["date"],
                        y=one["amount_share"],
                        mode="lines",
                        name=f"{sector} 成交额占比",
                    ))
                line_fig.update_layout(
                    height=360,
                    margin=dict(l=10, r=10, t=20, b=70),
                    yaxis_title="成交额占比%",
                    template="plotly_dark",
                    xaxis_tickangle=-35,
                )
                st.plotly_chart(line_fig, use_container_width=True)

                score_fig = go.Figure()
                for sector in selected_sectors:
                    one = trend[trend["sector"] == sector].sort_values("date")
                    score_fig.add_trace(go.Scatter(
                        x=one["date"],
                        y=one["rotation_score"],
                        mode="lines",
                        name=f"{sector} 轮动分",
                    ))
                score_fig.update_layout(
                    height=320,
                    margin=dict(l=10, r=10, t=20, b=70),
                    yaxis_title="轮动分",
                    template="plotly_dark",
                    xaxis_tickangle=-35,
                )
                st.plotly_chart(score_fig, use_container_width=True)

            with st.expander("生成的数据结构", expanded=False):
                st.markdown(
                    """
                    - `output/sector_rotation_daily.csv`：每日 × 板块，包含成交额占比、占比5日变化、加权涨跌幅、上涨扩散、轮动分和日排名。
                    - `output/sector_rotation_monthly.csv`：月份 × 板块，包含月度收益代理、平均成交额占比、进前三天数、月度轮动分和阶段。
                    - `output/sector_rotation_latest.csv`：最新交易日板块强弱快照，用于快速展示当天资金去向。
                    """
                )

elif current_page == "🌍 外盘情报":
    intel_view = st.radio("情报视图", ["🌍 全球风险", "🇺🇸 美股隔夜", "🧠 每日情报"], horizontal=True)
    if intel_view == "🌍 全球风险":
        st.subheader("全球风险偏好指数")
        if global_risk_df.empty:
            st.info("暂无全球风险偏好数据。请在侧边栏点击“生成全球风险偏好指数”。")
        else:
            g1, g2, g3, g4, g5 = st.columns(5)
            g1.metric("全球阶段", global_risk.get("stage", "未知"))
            g2.metric("风险偏好评分", format_score(global_risk.get("score", 0)))
            g3.metric("上涨扩散", f"{global_risk.get('positive_ratio', 0)}%")
            g4.metric("有效样本", f"{global_risk.get('sample_count', 0)}/6")
            g5.metric("日期", global_risk.get("date", ""))
            st.caption("风险偏好评分满分100；越高代表全球风险资产越强，越低代表全球风险释放。 " + global_risk.get("advice", ""))

            score_cols = ["name", "asset_score", "daily_score", "momentum_score"]
            score_cols = [c for c in score_cols if c in global_risk_df.columns]
            if score_cols:
                chart_df = global_risk_df[score_cols].dropna(subset=["asset_score"]).set_index("name")
                if not chart_df.empty:
                    st.bar_chart(chart_df[["asset_score"]], use_container_width=True)

            show = global_risk_df.copy()
            round_cols = ["weight", "close", "pct_change", "pct_5d", "daily_score", "momentum_score", "asset_score"]
            for col in round_cols:
                if col in show.columns:
                    show[col] = pd.to_numeric(show[col], errors="coerce").round(2)
            if not show.empty:
                show["score_scale"] = "满分100，越高越偏风险偏好"
            cols = [
                "name", "ticker", "region", "date", "close", "pct_change", "pct_5d",
                "daily_score", "momentum_score", "asset_score", "score_scale", "status", "weight",
            ]
            cols = [c for c in cols if c in show.columns]
            rename = {
                "name": "指数",
                "ticker": "代码",
                "region": "区域",
                "date": "日期",
                "close": "收盘",
                "pct_change": "日涨跌%",
                "pct_5d": "5日涨跌%",
                "daily_score": "日内分/100",
                "momentum_score": "动量分/100",
                "asset_score": "资产分/100",
                "score_scale": "评分说明",
                "status": "状态",
                "weight": "权重",
            }
            render_dataframe(show[cols].rename(columns=rename), use_container_width=True, hide_index=True)

            if global_risk.get("missing"):
                st.warning("缺失：" + "、".join(global_risk["missing"]))
    elif intel_view == "🇺🇸 美股隔夜":
        st.subheader("美股隔夜风向")
        if us_overnight_df.empty:
            st.info("暂无美股隔夜数据。请在侧边栏点击“生成美股隔夜风向”。")
        else:
            u1, u2, u3, u4 = st.columns(4)
            u1.metric("外盘阶段", us_overnight["stage"])
            u2.metric("外盘分", format_score(us_overnight["score"]))
            u3.metric("QQQ", f"{us_overnight.get('qqq', 0):+.2f}%")
            u4.metric("SMH", f"{us_overnight.get('smh', 0):+.2f}%")
            st.caption(us_overnight["advice"])

            index_show = us_overnight_df[us_overnight_df["group"] == "index"]
            sector_show = us_overnight_df[us_overnight_df["group"] == "sector"]
            mega_show = us_overnight_df[us_overnight_df["group"] == "mega"]

            st.markdown("#### 指数")
            render_dataframe(index_show, use_container_width=True, hide_index=True)
            st.markdown("#### 板块 ETF")
            render_dataframe(sector_show.sort_values("pct_change", ascending=False), use_container_width=True, hide_index=True)
            st.markdown("#### 大型科技股")
            render_dataframe(mega_show.sort_values("pct_change", ascending=False), use_container_width=True, hide_index=True)
    else:
        st.subheader("每日市场情报")
        if not market_intel:
            st.info("暂无每日市场情报。请在侧边栏点击“生成每日市场情报”。")
        else:
            intel_emotion = market_intel.get("emotion", {})
            i1, i2, i3, i4, i5, i6 = st.columns(6)
            i1.metric("情报日期", market_intel.get("date", ""))
            i2.metric("情绪阶段", intel_emotion.get("stage", "未知"))
            i3.metric("情绪分", format_score(intel_emotion.get("score", 0)))
            i4.metric("样本", f"{intel_emotion.get('sample_count', 0)}只")
            i5.metric("涨停数", intel_emotion.get("limit_up_count", 0))
            i6.metric("上涨占比", f"{intel_emotion.get('rise_ratio', 0)}%")

            summary_text = read_market_intel_markdown(market_intel)
            if summary_text:
                st.markdown(summary_text)

            if market_intel.get("notes"):
                with st.expander("数据源说明", expanded=False):
                    for note in market_intel["notes"]:
                        st.info(note)

            if market_intel.get("errors"):
                with st.expander("仍未解决的抓取异常", expanded=False):
                    for err in market_intel["errors"]:
                        st.error(err)

            labels = {
                "limit_up": "涨停股",
                "lhb": "龙虎榜",
                "hot_concepts": "热门概念",
                "amount_anomalies": "成交额异动",
                "hot_rank": "热股榜",
            }
            for key, label in labels.items():
                df = market_intel_tables.get(key)
                if df is not None and not df.empty:
                    with st.expander(label, expanded=key in ["hot_concepts", "amount_anomalies"]):
                        render_dataframe(df.head(80), use_container_width=True, hide_index=True)

elif current_page == "📝 复盘日报":
    review_view = st.radio("复盘视图", ["💾 存档复盘", "🧠 胜率学习", "📝 自动日报"], horizontal=True)
    if review_view == "💾 存档复盘":
        st.subheader("今日预测存档")
        save_count = len(archive_candidates)
        st.caption(f"存档会保留全量评分候选 {save_count} 只，并用 included_in_default 标记默认展示候选。")
        if st.button("保存今日推荐", use_container_width=True):
            path = save_today_predictions(archive_candidates, save_count)
            if path:
                st.success(f"已保存：{path}")
            else:
                st.error("没有可保存的数据。")

        st.markdown("---")
        st.subheader("次日复盘验证")

        archives = available_archives()
        if not archives:
            st.info("暂无历史推荐存档。")
        else:
            current_review_dt = pd.to_datetime(last_date, errors="coerce")
            archive_dates = [archive.name.replace("_predictions.csv", "") for archive in archives]
            reviewable_dates = [
                date_text
                for date_text in archive_dates
                if pd.isna(current_review_dt)
                or pd.to_datetime(date_text, errors="coerce") < current_review_dt
            ]
            if reviewable_dates:
                st.caption(f"可验证历史存档 {len(reviewable_dates)} 天：{', '.join(reviewable_dates)}")

            default_archive_index = 0
            for idx, archive in enumerate(archives):
                archive_dt = pd.to_datetime(archive.name.replace("_predictions.csv", ""), errors="coerce")
                if pd.notna(archive_dt) and pd.notna(current_review_dt) and archive_dt < current_review_dt:
                    default_archive_index = idx
                    break

            selected = st.selectbox(
                "选择要验证的预测日期",
                archives,
                index=default_archive_index,
                format_func=lambda p: p.name.replace("_predictions.csv", ""),
            )
            selected_date = selected.name.replace("_predictions.csv", "")
            selected_dt = pd.to_datetime(selected_date, errors="coerce")
            can_review_selected = pd.isna(selected_dt) or pd.isna(current_review_dt) or selected_dt < current_review_dt
            if not can_review_selected:
                st.warning(
                    f"{selected_date} 是当前最新交易日，暂时没有后续行情可验证。"
                    f"请等下一个交易日数据更新后再复盘，或选择更早的预测日期。"
                )

            if st.button("用当前行情验证这一天推荐", use_container_width=True, disabled=not can_review_selected):
                review_df = review_archive(selected, signal_df)
                if review_df.empty:
                    st.error("复盘失败，数据为空。")
                else:
                    valid_review = review_df["next_return_pct"].notna()
                    valid_count = int(valid_review.sum())
                    total_count = int(len(review_df))
                    if valid_count == 0:
                        st.error("复盘失败：没有找到预测日之后的行情价格。请先更新行情数据。")
                        render_dataframe(display_table(review_df), use_container_width=True, hide_index=True)
                        st.stop()

                    hit_rate = review_df.loc[valid_review, "hit"].mean() * 100
                    avg_ret = review_df.loc[valid_review, "next_return_pct"].mean()
                    review_source = review_df["review_source"].iloc[0] if "review_source" in review_df.columns else "未知"
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("命中率", f"{hit_rate:.1f}%")
                    k2.metric("平均收益", f"{avg_ret:.2f}%")
                    k3.metric("有效样本", f"{valid_count}/{total_count}")
                    k4.metric("大亏数量", int(review_df.loc[valid_review, "big_loss"].sum()))
                    st.caption(f"复盘价格来源：{review_source}。只统计已匹配到后续行情价格的样本。")
                    render_dataframe(display_table(review_df), use_container_width=True, hide_index=True)
    elif review_view == "🧠 胜率学习":
        st.subheader("复盘胜率学习")
        reviewed_dates = set()
        if not review_history.empty and "prediction_date" in review_history.columns:
            reviewed_dates = set(review_history["prediction_date"].dropna().astype(str))
        archive_paths = available_archives()
        archive_by_date = {path.name.replace("_predictions.csv", ""): path for path in archive_paths}
        eligible_dates = eligible_review_archive_dates(archive_by_date.keys(), reviewed_dates, last_date)

        if eligible_dates:
            st.caption(f"还有 {len(eligible_dates)} 个历史预测存档未进入胜率学习：{', '.join(eligible_dates)}")
            if st.button("批量补齐可验证复盘", use_container_width=True):
                results = []
                for date_text in eligible_dates:
                    reviewed_df = review_archive(archive_by_date[date_text], signal_df)
                    valid_count = int(reviewed_df["next_return_pct"].notna().sum()) if "next_return_pct" in reviewed_df.columns else 0
                    results.append(f"{date_text}: {valid_count} 条")
                st.success("已补齐复盘样本：" + "；".join(results))
                st.rerun()
        else:
            st.caption("可验证历史存档已全部进入胜率学习。")

        if review_history.empty:
            st.info("暂无可学习的复盘样本。先在“存档复盘”里完成至少一次有效复盘。")
        else:
            valid_count = int(len(review_history))
            hit_rate = review_history["hit"].mean() * 100
            avg_return = review_history["next_return_pct"].mean()
            k1, k2, k3 = st.columns(3)
            k1.metric("学习样本", valid_count)
            k2.metric("历史命中率", f"{hit_rate:.1f}%")
            k3.metric("历史均收", f"{avg_return:.2f}%")

            if not winrate_rule_stats.empty:
                strong_rules = winrate_rule_stats[
                    (winrate_rule_stats["rule_level"] == "强")
                    & (winrate_rule_stats["sample_count"] >= 10)
                ].copy()
                avoid_rules = winrate_rule_stats[
                    (winrate_rule_stats["rule_level"] == "回避")
                    & (winrate_rule_stats["sample_count"] >= 10)
                ].copy()
                r1, r2 = st.columns(2)
                r1.metric("高胜率规则", len(strong_rules))
                r2.metric("回避规则", len(avoid_rules))

            if review_stats.empty:
                st.info("复盘样本不足，暂未形成校准表。")
            else:
                st.markdown("#### 分组校准表")
                render_dataframe(review_stats.round(2), use_container_width=True, hide_index=True)

            if winrate_rule_stats.empty:
                st.info("复盘样本尚不足以形成胜率规则，仅保留候选供研究与复盘。")
            else:
                st.markdown("#### 高胜率规则")
                strong_view = winrate_rule_stats[
                    (winrate_rule_stats["rule_level"] == "强")
                    & (winrate_rule_stats["sample_count"] >= 10)
                ].head(20)
                if strong_view.empty:
                    st.info("暂无样本足够的高胜率规则。")
                else:
                    render_dataframe(strong_view.round(2), use_container_width=True, hide_index=True)

                st.markdown("#### 低胜率回避规则")
                avoid_view = winrate_rule_stats[
                    (winrate_rule_stats["rule_level"] == "回避")
                    & (winrate_rule_stats["sample_count"] >= 10)
                ].sort_values(["hit_rate", "sample_count"], ascending=[True, False]).head(20)
                if avoid_view.empty:
                    st.info("暂无样本足够的回避规则。")
                else:
                    render_dataframe(avoid_view.round(2), use_container_width=True, hide_index=True)

        st.markdown("#### 当前候选优化对比")
        compare_cols = [
            "display_name", "industry", "signal_status", "执行等级", "yaogu_v3_level", "龙头类型",
            "leader_score", "optimized_score", "review_adjustment",
            "review_winrate_level", "review_winrate_score", "review_rule_sample_count", "review_rule_reason",
            "review_sample_count", "review_hit_rate", "review_avg_return",
        ]
        comparison_candidates = filtered if use_review_calibration else leader_df
        compare_cols = [c for c in compare_cols if c in comparison_candidates.columns]
        render_dataframe(
            display_table(comparison_candidates[compare_cols].head(50)),
            use_container_width=True,
            hide_index=True,
        )

        if use_review_calibration and not avoided_candidates.empty:
            st.markdown("#### 胜率回避候选")
            avoid_cols = [
                "display_name", "industry", "signal_status", "执行等级", "yaogu_v3_level", "龙头类型",
                "leader_score", "review_winrate_score", "review_rule_reason",
            ]
            avoid_cols = [c for c in avoid_cols if c in avoided_candidates.columns]
            render_dataframe(
                display_table(avoided_candidates[avoid_cols].head(50)),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.subheader("自动交易日报")

        if st.button("生成今日交易日报", use_container_width=True):
            radar_for_report = retail_radar
            if radar_for_report.get("stage") == "未展开":
                radar_for_report, _, _, _, _ = build_retail_sentiment_radar(base_df, leader_df, None, None)
            path = generate_daily_report(base_df, filtered, mainline_df, ladder_df, emotion, radar_for_report, global_risk)
            st.success(f"已生成：{path}")

        latest_report = get_current_daily_report_path(last_date)

        if latest_report.exists():
            st.markdown(f"#### 当前交易日日报：{latest_report.name}")
            st.markdown(latest_report.read_text(encoding="utf-8"))
        else:
            current_date = last_date
            st.info(f"当前交易日 {current_date} 暂无日报，点击上方按钮生成。")

else:
    st.subheader("全部筛选结果")
    render_dataframe(display_table(filtered), use_container_width=True, hide_index=True)

st.caption("说明：本系统仅用于研究、复盘和交易辅助，不构成投资建议。")
