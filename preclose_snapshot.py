"""
preclose_snapshot.py

Generate a pre-close signal file from live Eastmoney quotes via AkShare.

Run near 14:50:
    ./bin/python preclose_snapshot.py

Output:
    output/preclose_stock_signals.csv
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from update_market_dataset import recalc_symbol_dataset


DATASET_PATH = Path("output/a_share_labeled_dataset_with_auto_manual_label.csv")
MODEL_PATH = Path("output/a_share_random_forest_model.joblib")
OUTPUT_PATH = Path("output/preclose_stock_signals.csv")


IGNORE_FEATURE_COLS = {
    "symbol",
    "date",
    "future_close",
    "future_return",
    "label",
    "manual_label",
    "final_label",
    "main_force_signal",
    "adjustflag",
}


def normalize_symbol(value) -> str:
    return str(value).replace("sh.", "").replace("sz.", "").replace(".0", "").zfill(6)[-6:]


def to_number(series):
    return pd.to_numeric(series, errors="coerce")


def load_live_quotes() -> pd.DataFrame:
    import akshare as ak

    errors = []
    raw = None
    for source_name, fetcher in [
        ("东方财富科创板实时行情", ak.stock_kc_a_spot_em),
        ("东方财富A股实时行情", ak.stock_zh_a_spot_em),
        ("新浪A股实时行情", ak.stock_zh_a_spot),
    ]:
        for attempt in range(1, 4):
            try:
                raw = fetcher()
                if raw is not None and not raw.empty:
                    print(f"实时行情来源：{source_name}")
                    break
            except Exception as exc:
                errors.append(f"{source_name} 第{attempt}次: {exc}")
                time.sleep(1.5 * attempt)
        if raw is not None and not raw.empty:
            break

    if raw is None or raw.empty:
        raise RuntimeError("实时行情获取失败：" + " | ".join(errors))

    rename = {
        "code": "symbol",
        "symbol": "symbol",
        "name": "stock_name",
        "trade": "close",
        "price": "close",
        "settlement": "preclose",
        "代码": "symbol",
        "名称": "stock_name",
        "最新价": "close",
        "涨跌幅": "pct_change",
        "涨跌额": "change",
        "成交量": "volume",
        "成交额": "amount",
        "振幅": "amplitude",
        "最高": "high",
        "最低": "low",
        "今开": "open",
        "昨收": "preclose",
        "换手率": "turnover",
        "turnoverratio": "turnover",
    }
    raw = raw.rename(columns=rename)

    if "turnover" not in raw.columns:
        raw["turnover"] = 0.0

    required = ["symbol", "close", "open", "high", "low", "preclose", "volume", "amount", "turnover"]
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"实时行情缺少字段：{missing}，当前字段：{raw.columns.tolist()}")

    live = raw[required + [c for c in ["stock_name", "pct_change", "change", "amplitude"] if c in raw.columns]].copy()
    live["symbol"] = live["symbol"].apply(normalize_symbol)
    live = live[live["symbol"].str.startswith("688")].copy()

    for col in ["close", "open", "high", "low", "preclose", "volume", "amount", "turnover", "pct_change", "change", "amplitude"]:
        if col in live.columns:
            live[col] = to_number(live[col])

    if "pct_change" not in live.columns:
        live["pct_change"] = (live["close"] / live["preclose"] - 1) * 100
    if "change" not in live.columns:
        live["change"] = live["close"] - live["preclose"]
    if "amplitude" not in live.columns:
        live["amplitude"] = (live["high"] - live["low"]) / live["preclose"] * 100

    # Eastmoney spot volume is usually in lots; BaoStock daily volume is in shares.
    live["volume"] = live["volume"] * 100

    live["date"] = pd.Timestamp.today().normalize()
    live["adjustflag"] = 2
    live["tradestatus"] = 1
    live["isST"] = 0

    live = live.dropna(subset=["close", "open", "high", "low", "preclose"])
    return live.drop_duplicates("symbol", keep="last")


def get_features(df: pd.DataFrame) -> list[str]:
    features = []
    for col in df.columns:
        if col in IGNORE_FEATURE_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            features.append(col)
    return features


def class_probability(model, probs: np.ndarray, label: int) -> np.ndarray:
    classes = list(model.classes_)
    if label not in classes:
        return np.zeros(len(probs))
    return probs[:, classes.index(label)]


def build_preclose_dataset(history: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    base_cols = [
        "symbol",
        "date",
        "open",
        "high",
        "low",
        "close",
        "preclose",
        "volume",
        "amount",
        "turnover",
        "pct_change",
        "change",
        "amplitude",
        "adjustflag",
        "tradestatus",
        "isST",
    ]

    history_base = history[[c for c in base_cols if c in history.columns]].copy()
    live_base = live[base_cols].copy()

    today = live_base["date"].max()
    history_base = history_base[pd.to_datetime(history_base["date"], errors="coerce") < today]

    frames = []
    for symbol, live_row in live_base.groupby("symbol", sort=False):
        old_g = history_base[history_base["symbol"] == symbol].copy()
        if old_g.empty:
            continue
        combined = pd.concat([old_g, live_row], ignore_index=True, sort=False)
        try:
            frames.append(recalc_symbol_dataset(combined))
        except Exception as exc:
            print(f"{symbol} 尾盘特征计算失败：{exc}")

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def generate_signals(preclose_df: pd.DataFrame) -> pd.DataFrame:
    model = joblib.load(MODEL_PATH)
    latest_date = preclose_df["date"].max()
    latest = preclose_df[preclose_df["date"] == latest_date].copy()

    features = get_features(preclose_df)
    model_features = getattr(model, "feature_names_in_", None)
    if model_features is not None:
        features = [f for f in model_features if f in latest.columns]

    X = latest[features].apply(pd.to_numeric, errors="coerce").fillna(0)
    probs = model.predict_proba(X)

    latest["prob_down"] = class_probability(model, probs, -1)
    latest["prob_mid"] = class_probability(model, probs, 0)
    latest["prob_up"] = class_probability(model, probs, 1)
    latest["pred_label"] = model.predict(X)
    latest["model_score"] = latest["prob_up"] * 100
    latest["snapshot_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    output_cols = [
        "symbol",
        "date",
        "close",
        "pct_change",
        "turnover",
        "rainbow_score",
        "main_force_score",
        "pred_label",
        "prob_up",
        "prob_down",
        "model_score",
        "snapshot_time",
    ]
    output_cols = [c for c in output_cols if c in latest.columns]
    return latest.sort_values("model_score", ascending=False)[output_cols]


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"找不到历史数据：{DATASET_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"找不到模型：{MODEL_PATH}")

    history = pd.read_csv(DATASET_PATH, encoding="utf-8-sig", dtype={"symbol": str})
    history["symbol"] = history["symbol"].apply(normalize_symbol)
    history["date"] = pd.to_datetime(history["date"], errors="coerce")

    live = load_live_quotes()
    preclose_df = build_preclose_dataset(history, live)
    if preclose_df.empty:
        raise RuntimeError("没有生成任何尾盘样本，请检查实时行情源或股票池。")

    signals = generate_signals(preclose_df)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    signals.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"已生成尾盘快照信号：{OUTPUT_PATH}")
    print(signals.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
