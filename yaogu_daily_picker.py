"""
Daily limit-up based Yaogu potential picker.

After market close, this script builds a Top 10 list from:
- limit-up pool
- continuous limit-up count
- concepts / industry
- industry limit-up count
- amount / turnover
- failed limit-up attempts
- Dragon-Tiger list
- next-day premium when the next trading day is already available
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import akshare as ak
import numpy as np
import pandas as pd

from db_store import sync_csv


OUTPUT_DIR = Path("output")
REPORT_DIR = Path("reports") / "yaogu_daily"
MARKET_INTEL_DIR = Path("reports") / "market_intel"
DATASET_PATH = OUTPUT_DIR / "a_share_labeled_dataset_with_auto_manual_label.csv"
META_PATH = OUTPUT_DIR / "stock_meta_map.csv"
LATEST_CSV = OUTPUT_DIR / "yaogu_daily_top10.csv"
LATEST_JSON = OUTPUT_DIR / "yaogu_daily_summary.json"
SAMPLE_HISTORY_PATH = OUTPUT_DIR / "yaogu_daily_samples.csv"


def normalize_symbol(value) -> str:
    text = str(value)
    text = text.replace("sh.", "").replace("sz.", "")
    text = text.replace(".SH", "").replace(".SZ", "")
    text = text.replace(".0", "")
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6)[-6:] if digits else text.zfill(6)[-6:]


def pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def num(series, default=0):
    return pd.to_numeric(series, errors="coerce").fillna(default)


def safe_read(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return pd.read_csv(path, dtype=str, encoding=enc)
        except Exception:
            pass
    return pd.DataFrame()


def safe_fetch(name: str, func: Callable, *args, **kwargs) -> tuple[pd.DataFrame, str | None]:
    last_error = None
    for attempt in range(2):
        try:
            df = func(*args, **kwargs)
            data = pd.DataFrame(df)
            if not data.empty:
                return data, None
            last_error = f"{name} 返回空表"
        except Exception as exc:
            last_error = f"{name} 抓取失败：{exc}"
        if attempt == 0:
            time.sleep(1)
    return pd.DataFrame(), last_error


def infer_latest_trade_date() -> str:
    if DATASET_PATH.exists():
        df = pd.read_csv(DATASET_PATH, dtype=str, usecols=["date"])
        dates = pd.to_datetime(df["date"], errors="coerce").dropna()
        if not dates.empty:
            return dates.max().strftime("%Y-%m-%d")
    return datetime.now().strftime("%Y-%m-%d")


def load_or_fetch_limit_up(date_text: str, notes: list[str], errors: list[str]) -> pd.DataFrame:
    path = MARKET_INTEL_DIR / f"{date_text}_limit_up.csv"
    df = safe_read(path)
    if not df.empty:
        notes.append(f"涨停股使用本地缓存：{path}")
        return df

    df, err = safe_fetch("涨停池", ak.stock_zt_pool_em, date=date_text.replace("-", ""))
    if err:
        errors.append(err)
    return df


def load_or_fetch_lhb(date_text: str, notes: list[str], errors: list[str]) -> pd.DataFrame:
    path = MARKET_INTEL_DIR / f"{date_text}_lhb.csv"
    df = safe_read(path)
    if not df.empty:
        notes.append(f"龙虎榜使用本地缓存：{path}")
        return df

    date_compact = date_text.replace("-", "")
    df, err = safe_fetch("龙虎榜", ak.stock_lhb_detail_em, start_date=date_compact, end_date=date_compact)
    if err:
        errors.append(err)
    return df


def load_meta() -> pd.DataFrame:
    meta = safe_read(META_PATH)
    if meta.empty:
        return pd.DataFrame(columns=["symbol", "stock_name", "industry", "board", "themes"])
    code_col = pick_col(meta, ["symbol", "code", "股票代码", "证券代码"])
    if code_col:
        meta["symbol"] = meta[code_col].apply(normalize_symbol)
    rename = {
        pick_col(meta, ["stock_name", "股票名称", "名称", "name", "证券简称"]): "stock_name",
        pick_col(meta, ["industry", "所属行业", "申万行业", "行业"]): "industry",
        pick_col(meta, ["board", "板块", "市场板块", "上市板", "market"]): "board",
        pick_col(meta, ["themes", "概念板块", "题材", "概念", "concepts"]): "themes",
    }
    rename = {k: v for k, v in rename.items() if k and k != v}
    meta = meta.rename(columns=rename)
    keep = [c for c in ["symbol", "stock_name", "industry", "board", "themes"] if c in meta.columns]
    return meta[keep].drop_duplicates("symbol")


def load_next_day_premium(date_text: str) -> pd.DataFrame:
    if not DATASET_PATH.exists():
        return pd.DataFrame(columns=["symbol", "next_date", "next_day_premium_pct"])

    df = pd.read_csv(DATASET_PATH, dtype=str, usecols=lambda c: c in ["symbol", "date", "pct_change"])
    if df.empty:
        return pd.DataFrame(columns=["symbol", "next_date", "next_day_premium_pct"])
    df["symbol"] = df["symbol"].apply(normalize_symbol)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["pct_change"] = pd.to_numeric(df["pct_change"], errors="coerce")
    base_date = pd.to_datetime(date_text, errors="coerce")
    df = df[df["date"] > base_date].sort_values(["symbol", "date"])
    if df.empty:
        return pd.DataFrame(columns=["symbol", "next_date", "next_day_premium_pct"])
    out = df.drop_duplicates("symbol", keep="first")[["symbol", "date", "pct_change"]].copy()
    out = out.rename(columns={"date": "next_date", "pct_change": "next_day_premium_pct"})
    out["next_date"] = out["next_date"].dt.strftime("%Y-%m-%d")
    return out


def load_market_emotion(date_text: str) -> dict:
    path = MARKET_INTEL_DIR / f"{date_text}_summary.json"
    if not path.exists():
        path = MARKET_INTEL_DIR / "latest_market_intel.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if str(payload.get("date", "")) != date_text and path.name != "latest_market_intel.json":
        return {}
    return payload.get("emotion", {}) or {}


def find_previous_trade_date(date_text: str) -> str | None:
    if not DATASET_PATH.exists():
        return None
    df = pd.read_csv(DATASET_PATH, dtype=str, usecols=["date"])
    dates = pd.to_datetime(df["date"], errors="coerce").dropna().drop_duplicates().sort_values()
    base = pd.to_datetime(date_text, errors="coerce")
    prev = dates[dates < base]
    if prev.empty:
        return None
    return prev.iloc[-1].strftime("%Y-%m-%d")


def load_previous_limit_up_performance_local(date_text: str) -> dict:
    prev_date = find_previous_trade_date(date_text)
    if not prev_date:
        return {}

    prev_limit = safe_read(MARKET_INTEL_DIR / f"{prev_date}_limit_up.csv")
    if prev_limit.empty or not DATASET_PATH.exists():
        return {}

    code_col = pick_col(prev_limit, ["代码", "symbol", "股票代码"])
    if not code_col:
        return {}
    symbols = set(prev_limit[code_col].apply(normalize_symbol))

    market = pd.read_csv(DATASET_PATH, dtype=str, usecols=lambda c: c in ["symbol", "date", "pct_change"])
    if market.empty:
        return {}
    market["symbol"] = market["symbol"].apply(normalize_symbol)
    market["date"] = pd.to_datetime(market["date"], errors="coerce")
    today = pd.to_datetime(date_text, errors="coerce")
    market = market[(market["date"] == today) & market["symbol"].isin(symbols)].copy()
    if market.empty:
        return {}

    pct = pd.to_numeric(market["pct_change"], errors="coerce").dropna()
    if pct.empty:
        return {}
    if len(pct) / max(len(symbols), 1) < 0.3:
        return {}
    return {
        "previous_limit_count": int(len(symbols)),
        "previous_limit_matched": int(len(pct)),
        "previous_limit_avg_pct": round(float(pct.mean()), 2),
        "previous_limit_red_ratio": round(float((pct > 0).mean() * 100), 2),
        "previous_limit_source": f"local:{prev_date}_limit_up + market:{date_text}",
    }


def load_previous_limit_up_performance(date_text: str, notes: list[str], errors: list[str]) -> dict:
    local = load_previous_limit_up_performance_local(date_text)
    if local:
        notes.append(f"昨日涨停今日表现使用本地缓存计算：{local.get('previous_limit_source')}")
        return local

    df, err = safe_fetch("昨日涨停今日表现", ak.stock_zt_pool_previous_em, date=date_text.replace("-", ""))
    if err:
        notes.append(err)
        return {"previous_limit_count": 0, "previous_limit_avg_pct": np.nan, "previous_limit_red_ratio": np.nan}

    pct_col = pick_col(df, ["涨跌幅", "涨幅", "pct_change"])
    if pct_col is None or df.empty:
        return {"previous_limit_count": int(len(df)), "previous_limit_avg_pct": np.nan, "previous_limit_red_ratio": np.nan}

    pct = pd.to_numeric(df[pct_col], errors="coerce").dropna()
    if pct.empty:
        return {"previous_limit_count": int(len(df)), "previous_limit_avg_pct": np.nan, "previous_limit_red_ratio": np.nan}

    return {
        "previous_limit_count": int(len(pct)),
        "previous_limit_avg_pct": round(float(pct.mean()), 2),
        "previous_limit_red_ratio": round(float((pct > 0).mean() * 100), 2),
    }


def normalize_limit_up(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    work = df.copy()
    rename = {
        pick_col(work, ["代码", "symbol", "股票代码"]): "symbol",
        pick_col(work, ["名称", "股票名称", "name"]): "stock_name",
        pick_col(work, ["涨跌幅", "pct_change"]): "pct_change",
        pick_col(work, ["最新价", "close"]): "close",
        pick_col(work, ["成交额", "amount"]): "amount",
        pick_col(work, ["换手率", "turnover"]): "turnover",
        pick_col(work, ["炸板次数"]): "failed_limit_up_count",
        pick_col(work, ["连板数", "limit_up_days"]): "limit_up_days",
        pick_col(work, ["涨停统计"]): "limit_up_stat",
        pick_col(work, ["所属行业", "行业", "industry"]): "industry",
        pick_col(work, ["首次封板时间"]): "first_limit_time",
        pick_col(work, ["最后封板时间"]): "last_limit_time",
        pick_col(work, ["封板资金"]): "seal_amount",
    }
    rename = {k: v for k, v in rename.items() if k and k != v}
    work = work.rename(columns=rename)
    if "symbol" not in work.columns:
        return pd.DataFrame()
    work["symbol"] = work["symbol"].apply(normalize_symbol)
    for col in ["pct_change", "close", "amount", "turnover", "failed_limit_up_count", "limit_up_days", "seal_amount"]:
        if col not in work.columns:
            work[col] = 0
        work[col] = num(work[col])
    if "stock_name" not in work.columns:
        work["stock_name"] = ""
    if "industry" not in work.columns:
        work["industry"] = "未知"
    return work


def normalize_lhb(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["symbol", "is_lhb", "lhb_net_buy", "lhb_reason"])
    work = df.copy()
    rename = {
        pick_col(work, ["代码", "symbol", "股票代码"]): "symbol",
        pick_col(work, ["龙虎榜净买额", "净买额"]): "lhb_net_buy",
        pick_col(work, ["上榜原因", "解读"]): "lhb_reason",
    }
    rename = {k: v for k, v in rename.items() if k and k != v}
    work = work.rename(columns=rename)
    if "symbol" not in work.columns:
        return pd.DataFrame(columns=["symbol", "is_lhb", "lhb_net_buy", "lhb_reason"])
    work["symbol"] = work["symbol"].apply(normalize_symbol)
    if "lhb_net_buy" not in work.columns:
        work["lhb_net_buy"] = 0
    if "lhb_reason" not in work.columns:
        work["lhb_reason"] = ""
    work["lhb_net_buy"] = num(work["lhb_net_buy"])
    out = work.groupby("symbol", as_index=False).agg(
        is_lhb=("symbol", lambda s: 1),
        lhb_net_buy=("lhb_net_buy", "sum"),
        lhb_reason=("lhb_reason", lambda s: "；".join(s.dropna().astype(str).head(3))),
    )
    return out


def infer_themes(row: pd.Series) -> str:
    raw = str(row.get("themes", ""))
    if raw and raw not in ["其他", "未知", "nan", "None"]:
        return raw

    text = f"{row.get('stock_name', '')} {row.get('industry', '')}"
    rules = [
        ("电力", "电力;绿色电力;公用事业"),
        ("房地产", "房地产;城中村改造;低价股"),
        ("一般零售", "零售;消费复苏;低价股"),
        ("装修建材", "基建;水利;地下管网"),
        ("汽车", "汽车零部件;新能源车"),
        ("消费电子", "消费电子;AI终端"),
        ("广告营销", "传媒;互联网营销;短剧"),
        ("专用设备", "高端制造;机器人;智能制造"),
        ("机器人", "机器人;智能制造"),
        ("人工智能", "人工智能;数据要素"),
        ("华电", "电力;国企改革"),
        ("粤电", "电力;绿色电力"),
        ("深南电", "电力;深圳本地股"),
        ("香江", "房地产;低价股"),
        ("步步高", "零售;消费复苏"),
    ]
    for key, themes in rules:
        if key in text:
            return themes
    industry = str(row.get("industry", "")).strip()
    return industry if industry and industry not in ["未知", "nan", "None"] else "其他"


def parse_first_limit_minutes(value) -> float:
    text = str(value).replace(":", "").strip()
    if not text or text.lower() in ["nan", "none"]:
        return np.nan
    text = text.zfill(6)
    try:
        hour = int(text[:2])
        minute = int(text[2:4])
        return hour * 60 + minute
    except Exception:
        return np.nan


def score_candidates(df: pd.DataFrame, market_emotion: dict, previous_perf: dict) -> pd.DataFrame:
    work = df.copy()
    work["industry_limit_up_count"] = work.groupby("industry")["symbol"].transform("count")
    work["first_limit_minutes"] = work.get("first_limit_time", pd.Series(index=work.index)).apply(parse_first_limit_minutes)

    amount_rank = work["amount"].rank(pct=True).fillna(0) * 100
    seal_rank = work["seal_amount"].rank(pct=True).fillna(0) * 100
    lhb_buy_rank = work["lhb_net_buy"].clip(lower=0).rank(pct=True).fillna(0) * 100

    second_board_bonus = np.select(
        [
            work["limit_up_days"] >= 4,
            work["limit_up_days"] == 3,
            work["limit_up_days"] == 2,
            work["limit_up_days"] == 1,
        ],
        [100, 90, 82, 45],
        default=30,
    )

    theme_score = (
        work["industry_limit_up_count"].clip(1, 8) / 8 * 55
        + second_board_bonus * 0.30
        + np.where(work["themes"].astype(str).isin(["", "其他", "未知", "nan", "None"]), 0, 15)
    ).clip(0, 100)

    board_status_score = (
        work["industry_limit_up_count"].clip(1, 10) / 10 * 55
        + np.where(work["limit_up_days"] >= work.groupby("industry")["limit_up_days"].transform("max"), 25, 0)
        + np.where(work["industry_limit_up_count"] >= 3, 20, 0)
    ).clip(0, 100)

    healthy_turnover = np.select(
        [
            work["turnover"].between(8, 25),
            work["turnover"].between(5, 35),
            work["turnover"] < 3,
            work["turnover"] > 45,
        ],
        [35, 25, -15, -20],
        default=5,
    )
    divergence_strength = np.select(
        [
            work["failed_limit_up_count"].between(1, 3),
            work["failed_limit_up_count"] == 0,
            work["failed_limit_up_count"] >= 4,
        ],
        [20, 5, -18],
        default=0,
    )
    price_volume_score = (
        amount_rank * 0.35
        + seal_rank * 0.20
        + healthy_turnover
        + divergence_strength
        + np.where(work["first_limit_minutes"] <= 10 * 60, 10, 0)
    ).clip(0, 100)

    emotion_score = float(market_emotion.get("score", 50) or 50)
    limit_up_count = float(market_emotion.get("limit_up_count", len(work)) or len(work))
    big_down_count = float(market_emotion.get("big_down_count", 0) or 0)
    previous_avg = previous_perf.get("previous_limit_avg_pct", np.nan)
    previous_red = previous_perf.get("previous_limit_red_ratio", np.nan)
    prev_component = 50
    if pd.notna(previous_avg):
        prev_component += np.clip(float(previous_avg), -5, 8) * 4
    if pd.notna(previous_red):
        prev_component += (float(previous_red) - 50) * 0.25
    market_component = (
        emotion_score * 0.45
        + np.clip(limit_up_count, 0, 100) / 100 * 30
        + np.clip(prev_component, 0, 100) * 0.25
        - np.clip(big_down_count / 1000, 0, 1) * 15
    )
    work["emotion_environment_score"] = round(float(np.clip(market_component, 0, 100)), 2)

    chip_score = (
        np.where(work["is_lhb"] == 1, 30, 0)
        + lhb_buy_rank * 0.35
        + np.where(work["lhb_net_buy"] > 0, 20, 0)
        + np.where(work["turnover"].between(8, 30), 15, 0)
        - np.where(work["turnover"] > 45, 25, 0)
    ).clip(0, 100)

    work["theme_strength_score"] = pd.Series(theme_score, index=work.index).round(2)
    work["board_status_score"] = pd.Series(board_status_score, index=work.index).round(2)
    work["price_volume_score"] = pd.Series(price_volume_score, index=work.index).round(2)
    work["capital_chip_score"] = pd.Series(chip_score, index=work.index).round(2)
    work["previous_limit_avg_pct"] = previous_perf.get("previous_limit_avg_pct", np.nan)
    work["previous_limit_red_ratio"] = previous_perf.get("previous_limit_red_ratio", np.nan)
    work["market_limit_up_count"] = int(limit_up_count)
    work["market_big_down_count"] = int(big_down_count)

    work["yaogu_potential_score"] = (
        work["theme_strength_score"] * 0.25
        + work["board_status_score"] * 0.20
        + work["price_volume_score"] * 0.20
        + work["emotion_environment_score"] * 0.20
        + work["capital_chip_score"] * 0.15
    ).clip(0, 100).round(2)

    reasons = []
    for _, row in work.iterrows():
        item = []
        if row["limit_up_days"] >= 2:
            item.append(f"{int(row['limit_up_days'])}连板")
        else:
            item.append("首板")
        if row["industry_limit_up_count"] >= 3:
            item.append(f"{row['industry']}板块{int(row['industry_limit_up_count'])}只涨停")
        if row["amount"] >= 1_000_000_000:
            item.append("成交额充足")
        if 5 <= row["turnover"] <= 25:
            item.append("换手健康")
        if row["failed_limit_up_count"] > 0:
            if row["failed_limit_up_count"] <= 3:
                item.append(f"炸板{int(row['failed_limit_up_count'])}次后回封")
            else:
                item.append(f"炸板{int(row['failed_limit_up_count'])}次，分歧偏大")
        if row["is_lhb"] == 1:
            item.append("上龙虎榜")
        if row["lhb_net_buy"] > 0:
            item.append("龙虎榜净买入")
        if row["emotion_environment_score"] < 35:
            item.append("市场情绪退潮，降仓观察")
        reasons.append("；".join(item) if item else "首板观察")
    work["score_reason"] = reasons
    return work.sort_values("yaogu_potential_score", ascending=False).reset_index(drop=True)


def build_yaogu_daily(date_text: str) -> tuple[pd.DataFrame, dict]:
    notes: list[str] = []
    errors: list[str] = []

    limit_up = normalize_limit_up(load_or_fetch_limit_up(date_text, notes, errors))
    lhb = normalize_lhb(load_or_fetch_lhb(date_text, notes, errors))
    meta = load_meta()
    premium = load_next_day_premium(date_text)
    market_emotion = load_market_emotion(date_text)
    previous_perf = load_previous_limit_up_performance(date_text, notes, errors)

    if limit_up.empty:
        summary = {
            "date": date_text,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_limit_up": 0,
            "notes": notes,
            "errors": errors or ["没有涨停池数据"],
            "files": {},
        }
        return pd.DataFrame(), summary

    df = limit_up.merge(lhb, on="symbol", how="left")
    df["is_lhb"] = df["is_lhb"].fillna(0).astype(int)
    df["lhb_net_buy"] = num(df["lhb_net_buy"])
    df["lhb_reason"] = df["lhb_reason"].fillna("")

    if not meta.empty:
        df = df.merge(meta, on="symbol", how="left", suffixes=("", "_meta"))
        for col in ["stock_name", "industry", "board", "themes"]:
            meta_col = f"{col}_meta"
            if meta_col in df.columns:
                bad = df[col].isna() | df[col].astype(str).isin(["", "nan", "None", "未知"])
                df.loc[bad, col] = df.loc[bad, meta_col]
                df = df.drop(columns=[meta_col])

    if not premium.empty:
        df = df.merge(premium, on="symbol", how="left")
    else:
        df["next_date"] = ""
        df["next_day_premium_pct"] = np.nan

    df["themes"] = df.get("themes", "其他").fillna("其他")
    df["themes"] = df.apply(infer_themes, axis=1)
    df["board"] = df.get("board", "未知").fillna("未知")
    df = score_candidates(df, market_emotion, previous_perf)

    output_cols = [
        "symbol", "stock_name", "date", "yaogu_potential_score", "score_reason",
        "theme_strength_score", "board_status_score", "price_volume_score",
        "emotion_environment_score", "capital_chip_score",
        "limit_up_days", "themes", "industry", "industry_limit_up_count",
        "amount", "turnover", "failed_limit_up_count", "is_lhb", "lhb_net_buy",
        "lhb_reason", "next_date", "next_day_premium_pct",
        "previous_limit_avg_pct", "previous_limit_red_ratio",
        "market_limit_up_count", "market_big_down_count",
        "pct_change", "close", "first_limit_time", "last_limit_time", "seal_amount",
    ]
    df["date"] = date_text
    output_cols = [c for c in output_cols if c in df.columns]
    top10 = df[output_cols].head(10).copy()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dated_csv = REPORT_DIR / f"{date_text}_yaogu_top10.csv"
    dated_md = REPORT_DIR / f"{date_text}_yaogu_top10.md"
    top10.to_csv(dated_csv, index=False, encoding="utf-8-sig")
    top10.to_csv(LATEST_CSV, index=False, encoding="utf-8-sig")
    sync_csv(LATEST_CSV)
    append_sample_history(df[output_cols].copy())

    lines = [
        f"# 今日妖股潜力 Top 10 - {date_text}",
        "",
        f"- 涨停股数量：{len(df)}",
        f"- 龙虎榜涨停股：{int(df['is_lhb'].sum())}",
        f"- 最强板块：{df.groupby('industry')['symbol'].count().sort_values(ascending=False).index[0]}",
        f"- 昨日涨停今日均涨：{previous_perf.get('previous_limit_avg_pct', np.nan)}%",
        f"- 市场涨停/大跌数：{int(df['market_limit_up_count'].iloc[0])}/{int(df['market_big_down_count'].iloc[0])}",
        "",
    ]
    for i, row in top10.iterrows():
        premium_text = ""
        if pd.notna(row.get("next_day_premium_pct")):
            premium_text = f"，次日溢价 {row.get('next_day_premium_pct'):.2f}%"
        lines.append(
            f"{i + 1}. {row['symbol']} {row['stock_name']}："
            f"{row['yaogu_potential_score']:.2f}分，{int(row['limit_up_days'])}板，"
            f"{row['industry']}，{row['score_reason']}{premium_text}"
        )
    if notes:
        lines.extend(["", "## 数据源说明"])
        lines.extend([f"- {note}" for note in notes])
    if errors:
        lines.extend(["", "## 抓取异常"])
        lines.extend([f"- {err}" for err in errors])
    lines.append("")
    lines.append("> 仅用于研究和复盘，不构成投资建议。")
    dated_md.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "date": date_text,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_limit_up": int(len(df)),
        "lhb_limit_up": int(df["is_lhb"].sum()),
        "top_industry": str(df.groupby("industry")["symbol"].count().sort_values(ascending=False).index[0]),
        "previous_limit_performance": previous_perf,
        "market_emotion": market_emotion,
        "files": {
            "latest_csv": str(LATEST_CSV),
            "dated_csv": str(dated_csv),
            "dated_markdown": str(dated_md),
        },
        "notes": notes,
        "errors": errors,
    }
    LATEST_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return top10, summary


def append_sample_history(df: pd.DataFrame) -> None:
    if df.empty:
        return
    history = safe_read(SAMPLE_HISTORY_PATH)
    clean_parts = [part.dropna(axis=1, how="all") for part in [history, df] if not part.empty]
    out = pd.concat(clean_parts, ignore_index=True, sort=False) if len(clean_parts) > 1 else df.copy()
    key_cols = [c for c in ["date", "symbol"] if c in out.columns]
    if key_cols:
        out = out.drop_duplicates(key_cols, keep="last")
    out.to_csv(SAMPLE_HISTORY_PATH, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="auto", help="trade date, YYYY-MM-DD; default uses latest local trading day")
    args = parser.parse_args()

    date_text = infer_latest_trade_date() if args.date == "auto" else args.date
    top10, summary = build_yaogu_daily(date_text)
    print(f"已生成妖股潜力Top10：{date_text}")
    print(f"涨停股数量：{summary.get('total_limit_up', 0)}")
    if top10.empty:
        print("没有可用结果")
    else:
        print(top10[["symbol", "stock_name", "yaogu_potential_score", "score_reason"]].to_string(index=False))
    if summary.get("errors"):
        print("抓取异常：")
        for err in summary["errors"]:
            print(f"- {err}")
    if summary.get("notes"):
        print("数据源说明：")
        for note in summary["notes"]:
            print(f"- {note}")


if __name__ == "__main__":
    main()
