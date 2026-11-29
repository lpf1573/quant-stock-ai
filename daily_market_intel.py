"""
Daily A-share market intelligence collector.

Fetches limit-up pool, Dragon-Tiger list, hot concepts, turnover anomalies,
and a market emotion snapshot. It writes CSV/JSON/Markdown artifacts under
reports/market_intel for the Streamlit dashboard.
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


REPORT_DIR = Path("reports") / "market_intel"
LATEST_JSON = REPORT_DIR / "latest_market_intel.json"
LOCAL_MARKET_DATA_PATH = Path("output") / "a_share_labeled_dataset_with_auto_manual_label.csv"
META_PATH = Path("output") / "stock_meta_map.csv"


def pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def safe_fetch(name: str, func: Callable, *args, **kwargs) -> tuple[pd.DataFrame, str | None]:
    last_error = None
    for attempt in range(2):
        try:
            df = func(*args, **kwargs)
            if df is None:
                last_error = f"{name} 返回空数据"
            else:
                data = pd.DataFrame(df)
                if not data.empty:
                    return data, None
                last_error = f"{name} 返回空表"
        except Exception as exc:
            last_error = f"{name} 抓取失败：{exc}"
        if attempt == 0:
            time.sleep(1)
    return pd.DataFrame(), last_error


def fetch_first(name: str, candidates: list[tuple[str, Callable, tuple, dict]]) -> tuple[pd.DataFrame, list[str], str]:
    errors = []
    for source_name, func, args, kwargs in candidates:
        df, err = safe_fetch(source_name, func, *args, **kwargs)
        if err:
            errors.append(err)
            continue
        return df, errors, source_name
    return pd.DataFrame(), errors or [f"{name} 没有可用数据源"], ""


def save_csv(df: pd.DataFrame, path: Path) -> str | None:
    if df.empty:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


def top_rows(df: pd.DataFrame, sort_candidates: list[str], n: int = 30) -> pd.DataFrame:
    if df.empty:
        return df
    sort_col = pick_col(df, sort_candidates)
    if sort_col is None:
        return df.head(n).copy()
    work = df.copy()
    work[sort_col] = to_number(work[sort_col])
    return work.sort_values(sort_col, ascending=False).head(n).copy()


def normalize_symbol(value) -> str:
    text = str(value)
    text = text.replace("sh.", "").replace("sz.", "")
    text = text.replace(".SH", "").replace(".SZ", "")
    text = text.replace(".0", "")
    return text.zfill(6)[-6:]


def load_local_latest_market(date_text: str) -> pd.DataFrame:
    if not LOCAL_MARKET_DATA_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(LOCAL_MARKET_DATA_PATH, dtype=str)
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    target_date = pd.to_datetime(date_text, errors="coerce")
    if pd.notna(target_date):
        df = df[df["date"] <= target_date]
    if df.empty:
        return pd.DataFrame()

    latest_date = df["date"].max()
    latest = df[df["date"] == latest_date].copy()
    if "symbol" in latest.columns:
        latest["symbol"] = latest["symbol"].apply(normalize_symbol)

    rename = {
        "symbol": "代码",
        "pct_change": "涨跌幅",
        "amount": "成交额",
        "turnover": "换手率",
        "volume_ratio": "量比",
        "close": "最新价",
    }
    latest = latest.rename(columns={k: v for k, v in rename.items() if k in latest.columns})

    if META_PATH.exists() and "代码" in latest.columns:
        meta = pd.read_csv(META_PATH, dtype=str)
        code_col = pick_col(meta, ["symbol", "code", "股票代码", "证券代码"])
        if code_col:
            meta["代码"] = meta[code_col].apply(normalize_symbol)
            meta_rename = {
                pick_col(meta, ["stock_name", "股票名称", "名称", "name", "证券简称"]): "名称",
                pick_col(meta, ["industry", "所属行业", "申万行业", "行业"]): "行业",
                pick_col(meta, ["themes", "概念板块", "题材", "概念", "concepts"]): "概念",
            }
            meta_rename = {k: v for k, v in meta_rename.items() if k and k != v}
            meta = meta.rename(columns=meta_rename)
            keep = [c for c in ["代码", "名称", "行业", "概念"] if c in meta.columns]
            latest = latest.merge(meta[keep].drop_duplicates("代码"), on="代码", how="left")

    return latest


def build_local_hot_concepts(local_df: pd.DataFrame) -> pd.DataFrame:
    if local_df.empty or "概念" not in local_df.columns:
        return pd.DataFrame()

    work = local_df.copy()
    work["涨跌幅"] = to_number(work.get("涨跌幅", pd.Series(dtype=float)))
    work["成交额"] = to_number(work.get("成交额", pd.Series(dtype=float)))
    rows = []
    for _, row in work.iterrows():
        raw = str(row.get("概念", ""))
        if raw in ["", "nan", "None", "其他"]:
            continue
        parts = raw.replace("，", ",").replace("、", ",").replace(";", ",").replace("；", ",").split(",")
        for part in parts:
            concept = part.strip()
            if not concept or concept in ["其他", "nan", "None"]:
                continue
            rows.append(
                {
                    "概念": concept,
                    "涨跌幅": row.get("涨跌幅", np.nan),
                    "成交额": row.get("成交额", np.nan),
                    "名称": row.get("名称", ""),
                }
            )

    if not rows:
        return pd.DataFrame()

    concept_df = pd.DataFrame(rows)
    grouped = concept_df.groupby("概念", dropna=False).agg(
        个股数=("名称", "count"),
        平均涨跌幅=("涨跌幅", "mean"),
        红盘数=("涨跌幅", lambda s: int((pd.to_numeric(s, errors="coerce") > 0).sum())),
        成交额合计=("成交额", "sum"),
        代表股=("名称", lambda s: "、".join([x for x in s.astype(str).head(5).tolist() if x and x != "nan"])),
    ).reset_index()
    grouped["热度分"] = (
        grouped["平均涨跌幅"].fillna(0).clip(-10, 10) * 4
        + grouped["个股数"].clip(0, 20) * 1.5
        + grouped["红盘数"].clip(0, 20) * 1.2
        + grouped["成交额合计"].rank(pct=True).fillna(0) * 25
    )
    return grouped.sort_values("热度分", ascending=False).head(40).round(2)


def normalize_spot_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.copy()
    rename = {}
    mapping = {
        "code": "代码",
        "symbol": "代码",
        "name": "名称",
        "trade": "最新价",
        "price": "最新价",
        "close": "最新价",
        "changepercent": "涨跌幅",
        "pct_change": "涨跌幅",
        "change_rate": "涨跌幅",
        "turnoverratio": "换手率",
        "turnover": "换手率",
        "volume": "成交量",
        "amount": "成交额",
    }
    for col in work.columns:
        key = str(col).strip().lower()
        if key in mapping and mapping[key] not in work.columns:
            rename[col] = mapping[key]
    if rename:
        work = work.rename(columns=rename)

    if "代码" in work.columns:
        work["代码"] = work["代码"].apply(normalize_symbol)
    return work


def build_amount_anomalies(spot_df: pd.DataFrame) -> pd.DataFrame:
    if spot_df.empty:
        return pd.DataFrame()

    amount_col = pick_col(spot_df, ["成交额", "amount", "成交额(元)"])
    pct_col = pick_col(spot_df, ["涨跌幅", "pct_change", "涨幅"])
    turnover_col = pick_col(spot_df, ["换手率", "turnover"])
    volume_ratio_col = pick_col(spot_df, ["量比", "volume_ratio"])

    work = spot_df.copy()
    for col in [amount_col, pct_col, turnover_col, volume_ratio_col]:
        if col:
            work[col] = to_number(work[col])

    if amount_col is None:
        return work.head(50)

    work = work.sort_values(amount_col, ascending=False).head(80).copy()
    work["成交额排名"] = np.arange(1, len(work) + 1)

    score = work[amount_col].rank(pct=True) * 50
    if pct_col:
        score += work[pct_col].fillna(0).clip(-10, 10) * 2
    if turnover_col:
        score += work[turnover_col].fillna(0).clip(0, 30) * 1.2
    if volume_ratio_col:
        score += work[volume_ratio_col].fillna(0).clip(0, 8) * 3
    work["异动强度"] = score.round(2)
    return work.sort_values("异动强度", ascending=False).head(50)


def build_emotion_snapshot(spot_df: pd.DataFrame, limit_up_df: pd.DataFrame) -> dict:
    pct_col = pick_col(spot_df, ["涨跌幅", "pct_change", "涨幅"])
    amount_col = pick_col(spot_df, ["成交额", "amount", "成交额(元)"])
    turnover_col = pick_col(spot_df, ["换手率", "turnover"])

    if spot_df.empty or pct_col is None:
        return {
            "stage": "无数据",
            "score": 0.0,
            "sample_count": 0,
            "sample_type": "无数据",
            "rise_ratio": 0.0,
            "avg_pct": 0.0,
            "limit_up_count": int(len(limit_up_df)),
            "big_up_count": 0,
            "big_down_count": 0,
            "high_amount_positive_ratio": 0.0,
            "advice": "行情数据为空，无法判断情绪。",
        }

    work = spot_df.copy()
    work[pct_col] = to_number(work[pct_col])
    pct = work[pct_col].dropna()
    total = max(len(pct), 1)
    rise_ratio = float((pct > 0).mean() * 100)
    avg_pct = float(pct.mean())
    big_up_count = int((pct >= 5).sum())
    big_down_count = int((pct <= -5).sum())
    limit_up_count = int(len(limit_up_df))

    high_amount_positive_ratio = 0.0
    if amount_col:
        work[amount_col] = to_number(work[amount_col])
        top_amount = work.sort_values(amount_col, ascending=False).head(100)
        high_amount_positive_ratio = float((top_amount[pct_col] > 0).mean() * 100) if not top_amount.empty else 0.0

    turnover_boost = 0.0
    if turnover_col:
        work[turnover_col] = to_number(work[turnover_col])
        turnover_boost = float(np.clip(work[turnover_col].median(), 0, 8) * 1.2)

    score = (
        rise_ratio * 0.36
        + np.clip(avg_pct + 3, 0, 6) / 6 * 22
        + np.clip(limit_up_count / max(total, 1) * 100, 0, 6) * 4
        + np.clip(big_up_count / max(total, 1) * 100, 0, 8) * 2.5
        + high_amount_positive_ratio * 0.18
        + turnover_boost
        - np.clip(big_down_count / max(total, 1) * 100, 0, 10) * 2.5
    )
    score = round(float(np.clip(score, 0, 100)), 2)
    sample_type = "全市场实时样本" if total >= 500 else "本地候选样本"
    if total < 500:
        score = round(float(min(score, 65)), 2)

    if score >= 70:
        stage = "强修复"
        advice = "情绪偏强，可以提高主线和龙头候选权重，但仍要回避高位加速后的隔日回撤。"
    elif score >= 55:
        stage = "偏暖"
        advice = "情绪可交易，优先选择放量但未明显过热的候选。"
    elif score <= 35:
        stage = "退潮"
        advice = "情绪偏弱，降低尾盘买入强度，重点防守和等待确认。"
    else:
        stage = "震荡"
        advice = "情绪方向不够明确，候选需要叠加复盘胜率和隔日风险过滤。"
    if total < 500:
        advice = f"当前使用本地候选样本，不等同全市场宽度。{advice}"

    return {
        "stage": stage,
        "score": score,
        "sample_count": int(total),
        "sample_type": sample_type,
        "rise_ratio": round(rise_ratio, 2),
        "avg_pct": round(avg_pct, 2),
        "limit_up_count": limit_up_count,
        "big_up_count": big_up_count,
        "big_down_count": big_down_count,
        "high_amount_positive_ratio": round(high_amount_positive_ratio, 2),
        "advice": advice,
    }


def summarize_names(df: pd.DataFrame, name_candidates: list[str], n: int = 8) -> list[str]:
    if df.empty:
        return []
    col = pick_col(df, name_candidates)
    if col is None:
        return []
    return [str(x) for x in df[col].dropna().astype(str).head(n).tolist()]


def build_summary(
    date_text: str,
    emotion: dict,
    limit_up_df: pd.DataFrame,
    lhb_df: pd.DataFrame,
    concept_df: pd.DataFrame,
    amount_df: pd.DataFrame,
    errors: list[str],
    notes: list[str],
) -> str:
    limit_names = summarize_names(limit_up_df, ["名称", "股票名称", "name"], 10)
    lhb_names = summarize_names(lhb_df, ["名称", "股票名称", "证券简称", "name"], 8)
    concept_names = summarize_names(concept_df, ["板块名称", "概念名称", "概念", "名称", "name"], 8)
    amount_names = summarize_names(amount_df, ["名称", "股票名称", "name"], 8)
    concept_metric_col = pick_col(concept_df, ["涨跌幅", "最新涨跌幅", "领涨股涨跌幅", "热度分"])
    concept_label = "热门概念" if concept_metric_col else "概念列表"

    lines = [
        f"# 每日市场情报 - {date_text}",
        "",
        "## 情绪结论",
        f"- 市场阶段：{emotion['stage']}，情绪分：{emotion['score']}，样本：{emotion.get('sample_type', '未知')} {emotion.get('sample_count', 0)}只",
        f"- 上涨占比：{emotion['rise_ratio']}%，平均涨跌：{emotion['avg_pct']}%",
        f"- 涨停数：{emotion['limit_up_count']}，强涨数：{emotion['big_up_count']}，大跌数：{emotion['big_down_count']}",
        f"- 成交额前排红盘占比：{emotion['high_amount_positive_ratio']}%",
        f"- 操作提示：{emotion['advice']}",
        "",
        "## 结构观察",
        f"- 涨停前排：{', '.join(limit_names) if limit_names else '暂无'}",
        f"- 龙虎榜活跃：{', '.join(lhb_names) if lhb_names else '暂无'}",
        f"- {concept_label}：{', '.join(concept_names) if concept_names else '暂无'}",
        f"- 成交额异动：{', '.join(amount_names) if amount_names else '暂无'}",
        "",
        "## AI总结",
    ]

    if emotion["score"] >= 55 and emotion["limit_up_count"] >= 20:
        lines.append("市场具备一定短线进攻性，适合把热门概念、涨停池和成交额异动做交叉验证。")
    elif emotion["score"] <= 35:
        lines.append("市场处在弱情绪区，涨停和龙虎榜更适合做观察样本，不适合无条件提高仓位。")
    else:
        lines.append("市场处在轮动或震荡区，单一热点持续性不足，需要用复盘胜率和隔日风险分二次过滤。")

    if concept_names and concept_metric_col:
        lines.append(f"今日题材线索集中在 {', '.join(concept_names[:3])}，需要观察明日是否继续有成交额承接。")
    elif concept_names:
        lines.append("当前概念备用源缺少涨跌幅热度，只能作为题材目录参考，不作为热点强度排序。")
    if amount_names:
        lines.append(f"成交额前排可重点跟踪 {', '.join(amount_names[:3])}，但放量大涨后的高位票要降权。")
    if notes:
        lines.extend(["", "## 数据源说明"])
        lines.extend([f"- {note}" for note in notes])
    if errors:
        lines.extend(["", "## 抓取异常"])
        lines.extend([f"- {err}" for err in errors])

    lines.append("")
    lines.append("> 说明：该总结用于交易辅助和复盘，不构成投资建议。")
    return "\n".join(lines)


def collect_market_intel(date_text: str) -> dict:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    date_compact = date_text.replace("-", "")
    prefix = REPORT_DIR / date_text
    errors: list[str] = []
    notes: list[str] = []

    limit_up_df, fetch_errors, limit_source = fetch_first(
        "涨停池",
        [
            ("东方财富涨停池", ak.stock_zt_pool_em, (), {"date": date_compact}),
        ],
    )
    if limit_up_df.empty:
        errors.extend(fetch_errors)
    elif fetch_errors:
        notes.append(f"涨停池已使用 {limit_source}，前置接口失败 {len(fetch_errors)} 次。")

    lhb_df, fetch_errors, lhb_source = fetch_first(
        "龙虎榜",
        [
            ("东方财富龙虎榜", ak.stock_lhb_detail_em, (), {"start_date": date_compact, "end_date": date_compact}),
            ("新浪龙虎榜", ak.stock_lhb_detail_daily_sina, (), {"date": date_compact}),
        ],
    )
    if lhb_df.empty:
        errors.extend(fetch_errors)
    elif fetch_errors:
        notes.append(f"龙虎榜已切换到 {lhb_source}，前置接口失败 {len(fetch_errors)} 次。")

    concept_df, fetch_errors, concept_source = fetch_first(
        "热门概念",
        [
            ("东方财富热门概念", ak.stock_board_concept_name_em, (), {}),
            ("同花顺热门概念", ak.stock_board_concept_name_ths, (), {}),
        ],
    )
    if concept_df.empty:
        errors.extend(fetch_errors)
    elif fetch_errors:
        notes.append(f"热门概念已切换到 {concept_source}，前置接口失败 {len(fetch_errors)} 次。")

    spot_df, fetch_errors, spot_source = fetch_first(
        "A股实时行情",
        [
            ("东方财富A股实时行情", ak.stock_zh_a_spot_em, (), {}),
            ("新浪A股实时行情", ak.stock_zh_a_spot, (), {}),
        ],
    )
    if spot_df.empty:
        errors.extend(fetch_errors)
    else:
        spot_df = normalize_spot_columns(spot_df)
        if fetch_errors:
            notes.append(f"A股实时行情已切换到 {spot_source}，前置接口失败 {len(fetch_errors)} 次。")

    hot_rank_df, fetch_errors, hot_source = fetch_first(
        "热股榜",
        [
            ("东方财富热股榜", ak.stock_hot_rank_em, (), {}),
        ],
    )
    if hot_rank_df.empty:
        notes.extend(fetch_errors)

    local_df = pd.DataFrame()
    if spot_df.empty:
        local_df = load_local_latest_market(date_text)
        if not local_df.empty:
            spot_df = local_df
            notes.append("A股实时行情接口不可用，已使用本地最新行情数据兜底计算情绪和成交额异动。")

    if concept_df.empty:
        if local_df.empty:
            local_df = load_local_latest_market(date_text)
        local_concepts = build_local_hot_concepts(local_df)
        if not local_concepts.empty:
            concept_df = local_concepts
            notes.append("热门概念接口不可用，已用本地题材标签和最新行情生成概念热度。")

    concept_top = top_rows(concept_df, ["涨跌幅", "最新涨跌幅", "领涨股涨跌幅"], 40)
    if "热度分" in concept_df.columns:
        concept_top = top_rows(concept_df, ["热度分"], 40)
    elif not pick_col(concept_top, ["涨跌幅", "最新涨跌幅", "领涨股涨跌幅"]):
        notes.append("当前概念备用源缺少涨跌幅热度，概念页仅作为列表参考，不代表真实热门排序。")
    amount_df = build_amount_anomalies(spot_df)
    emotion = build_emotion_snapshot(spot_df, limit_up_df)

    files = {
        "limit_up": save_csv(limit_up_df, Path(f"{prefix}_limit_up.csv")),
        "lhb": save_csv(lhb_df, Path(f"{prefix}_lhb.csv")),
        "hot_concepts": save_csv(concept_top, Path(f"{prefix}_hot_concepts.csv")),
        "amount_anomalies": save_csv(amount_df, Path(f"{prefix}_amount_anomalies.csv")),
        "hot_rank": save_csv(hot_rank_df, Path(f"{prefix}_hot_rank.csv")),
    }

    markdown = build_summary(date_text, emotion, limit_up_df, lhb_df, concept_top, amount_df, errors, notes)
    md_path = Path(f"{prefix}_market_intel.md")
    md_path.write_text(markdown, encoding="utf-8")
    files["markdown"] = str(md_path)

    result = {
        "date": date_text,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "emotion": emotion,
        "counts": {
            "limit_up": int(len(limit_up_df)),
            "lhb": int(len(lhb_df)),
            "hot_concepts": int(len(concept_top)),
            "amount_anomalies": int(len(amount_df)),
            "hot_rank": int(len(hot_rank_df)),
        },
        "files": files,
        "errors": errors,
        "notes": notes,
    }

    json_path = Path(f"{prefix}_summary.json")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    LATEST_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"), help="trade date, YYYY-MM-DD")
    args = parser.parse_args()
    result = collect_market_intel(args.date)
    print(f"已生成每日市场情报：{result['date']}")
    print(f"情绪阶段：{result['emotion']['stage']}，情绪分：{result['emotion']['score']}")
    print(f"报告文件：{result['files']['markdown']}")
    if result["errors"]:
        print("抓取异常：")
        for err in result["errors"]:
            print(f"- {err}")
    if result["notes"]:
        print("数据源说明：")
        for note in result["notes"]:
            print(f"- {note}")


if __name__ == "__main__":
    main()
