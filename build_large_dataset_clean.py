"""
build_large_dataset.py

BaoStock 稳定版：
- 使用 baostock 获取 A 股日线数据
- 生成技术特征
- 生成 rainbow_score / main_force_score
- 自动生成 final_label
- 输出训练数据：output/a_share_labeled_dataset_with_auto_manual_label.csv

运行：
    pip install baostock pandas numpy
    python3 build_large_dataset.py
"""

import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

try:
    import baostock as bs
except ImportError:
    bs = None


OUTPUT_DIR = "output"
OUTPUT_PATH = "output/a_share_labeled_dataset_with_auto_manual_label.csv"

START_DATE = "2020-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")

SLEEP_BETWEEN_STOCKS = 1
FUTURE_DAYS = 5
UP_THRESHOLD = 0.05
DOWN_THRESHOLD = -0.03

SYMBOLS = [
    "sh.600519", "sz.000001", "sz.300750", "sz.002415", "sh.601318",
    "sz.000858", "sz.002594", "sh.600036", "sh.601899", "sh.600030",
    "sz.000725", "sh.600276", "sz.300059", "sh.601012", "sh.603259",
    "sz.000063", "sh.600887", "sh.601888", "sz.002475", "sz.300760",
]


def fetch_stock_data(symbol: str) -> pd.DataFrame:
    fields = (
        "date,code,open,high,low,close,preclose,volume,amount,"
        "adjustflag,turn,tradestatus,pctChg,isST"
    )

    rs = bs.query_history_k_data_plus(
        symbol,
        fields,
        start_date=START_DATE,
        end_date=END_DATE,
        frequency="d",
        adjustflag="2",
    )

    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock错误：{rs.error_msg}")

    rows = []
    while rs.next():
        rows.append(rs.get_row_data())

    df = pd.DataFrame(rows, columns=rs.fields)

    if df.empty:
        raise ValueError(f"没有获取到 {symbol} 数据")

    df = df.rename(
        columns={
            "code": "symbol",
            "turn": "turnover",
            "pctChg": "pct_change",
        }
    )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_cols = [
        "open", "high", "low", "close", "preclose",
        "volume", "amount", "turnover", "pct_change",
        "tradestatus", "isST",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["tradestatus"] == 1].copy()
    df = df[df["isST"] == 0].copy()

    df["change"] = df["close"] - df["preclose"]
    df["amplitude"] = (df["high"] - df["low"]) / df["preclose"] * 100

    df["symbol"] = df["symbol"].str.replace("sh.", "", regex=False)
    df["symbol"] = df["symbol"].str.replace("sz.", "", regex=False)

    df = df.sort_values("date").reset_index(drop=True)
    return df


def add_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()

    g["return_1d"] = g["close"].pct_change()

    for ma in [5, 10, 20, 60, 120]:
        g[f"ma{ma}"] = g["close"].rolling(ma).mean()

    g["close_ma5_ratio"] = g["close"] / g["ma5"] - 1
    g["close_ma20_ratio"] = g["close"] / g["ma20"] - 1
    g["close_ma60_ratio"] = g["close"] / g["ma60"] - 1

    g["vol_ma5"] = g["volume"].rolling(5).mean()
    g["vol_ma20"] = g["volume"].rolling(20).mean()
    g["volume_ratio"] = g["volume"] / g["vol_ma20"]

    g["volatility_10d"] = g["return_1d"].rolling(10).std()
    g["volatility_20d"] = g["return_1d"].rolling(20).std()

    g["body_ratio"] = (g["close"] - g["open"]) / g["open"]
    g["upper_shadow_ratio"] = (
        g["high"] - g[["open", "close"]].max(axis=1)
    ) / g["open"]
    g["lower_shadow_ratio"] = (
        g[["open", "close"]].min(axis=1) - g["low"]
    ) / g["open"]

    g["high_20d"] = g["high"].rolling(20).max()
    g["low_20d"] = g["low"].rolling(20).min()

    delta = g["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss

    g["rsi_14"] = 100 - (100 / (1 + rs))
    g["rsi_6"] = g["rsi_14"]

    ema12 = g["close"].ewm(span=12, adjust=False).mean()
    ema26 = g["close"].ewm(span=26, adjust=False).mean()

    g["macd"] = ema12 - ema26
    g["macd_signal"] = g["macd"].ewm(span=9, adjust=False).mean()
    g["macd_diff"] = g["macd"] - g["macd_signal"]

    mid = g["close"].rolling(20).mean()
    std = g["close"].rolling(20).std()

    g["boll_high"] = mid + 2 * std
    g["boll_low"] = mid - 2 * std
    g["boll_width"] = (g["boll_high"] - g["boll_low"]) / g["close"]
    g["boll_position"] = (
        (g["close"] - g["boll_low"]) / (g["boll_high"] - g["boll_low"])
    )

    return g


def add_rainbow_score(g: pd.DataFrame) -> pd.DataFrame:
    scores = []

    for _, row in g.iterrows():
        s = 0

        needed = [row.get("ma5"), row.get("ma10"), row.get("ma20"), row.get("ma60")]

        if any(pd.isna(x) for x in needed):
            scores.append(np.nan)
            continue

        if row["ma5"] > row["ma10"] > row["ma20"] > row["ma60"]:
            s += 40

        if row["close"] > row["ma20"]:
            s += 20

        if row["close"] > row["ma60"]:
            s += 20

        spread = row["ma5"] / row["ma60"] - 1

        if spread > 0.05:
            s += 20

        scores.append(min(s, 100))

    g["rainbow_score"] = scores
    return g


def add_main_force_score(g: pd.DataFrame) -> pd.DataFrame:
    scores = []
    signals = []

    for _, row in g.iterrows():
        s = 0
        signal_list = []

        if pd.isna(row.get("volume_ratio")):
            scores.append(np.nan)
            signals.append("")
            continue

        if row["volume_ratio"] > 2:
            s += 30
            signal_list.append("放量")

        if row["pct_change"] > 5:
            s += 30
            signal_list.append("大涨")

        if row["turnover"] > 5:
            s += 20
            signal_list.append("换手活跃")

        if row["close"] > row["open"]:
            s += 20
            signal_list.append("阳线")

        scores.append(min(s, 100))
        signals.append("；".join(signal_list))

    g["main_force_score"] = scores
    g["main_force_signal"] = signals

    return g


def add_labels(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()

    g["future_close"] = g["close"].shift(-FUTURE_DAYS)
    g["future_return"] = g["future_close"] / g["close"] - 1

    g["label"] = 0
    g.loc[g["future_return"] >= UP_THRESHOLD, "label"] = 1
    g.loc[g["future_return"] <= DOWN_THRESHOLD, "label"] = -1

    def auto_manual_label(row):
        rainbow_score = row.get("rainbow_score", 0)
        main_force_score = row.get("main_force_score", 0)
        pct_change = row.get("pct_change", 0)
        future_return = row.get("future_return", 0)

        if pd.isna(rainbow_score):
            rainbow_score = 0

        if pd.isna(main_force_score):
            main_force_score = 0

        if pd.isna(pct_change):
            pct_change = 0

        if pd.isna(future_return):
            future_return = 0

        if pct_change >= 5 and future_return < 0:
            return -1

        if future_return <= DOWN_THRESHOLD:
            return -1

        if rainbow_score >= 80 and main_force_score >= 60:
            return 1

        if pct_change >= 5 and main_force_score >= 60 and future_return > 0:
            return 1

        return 0

    g["manual_label"] = g.apply(auto_manual_label, axis=1)
    g["final_label"] = g["manual_label"]

    return g


def main():
    if bs is None:
        raise ImportError("请先安装 baostock：pip install baostock")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("登录 BaoStock...")
    login_result = bs.login()

    if login_result.error_code != "0":
        raise RuntimeError(f"BaoStock 登录失败：{login_result.error_msg}")

    all_data = []
    failed_symbols = []

    try:
        for index, symbol in enumerate(SYMBOLS, start=1):
            print(f"\n[{index}/{len(SYMBOLS)}] 处理 {symbol}")

            try:
                g = fetch_stock_data(symbol)
                g = add_features(g)
                g = add_rainbow_score(g)
                g = add_main_force_score(g)
                g = add_labels(g)

                g = g.dropna(
                    subset=["future_return", "rainbow_score", "main_force_score"]
                )

                all_data.append(g)
                print(f"{symbol} 完成，样本数：{len(g)}")

            except Exception as error:
                failed_symbols.append(symbol)
                print(f"{symbol} 失败：{error}")

            time.sleep(SLEEP_BETWEEN_STOCKS)

    finally:
        bs.logout()
        print("BaoStock 已登出。")

    if not all_data:
        raise ValueError("没有任何股票成功，请检查网络或 BaoStock 连接。")

    dataset = pd.concat(all_data, ignore_index=True)
    dataset = dataset.sort_values(["date", "symbol"]).reset_index(drop=True)

    dataset.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\n==============================")
    print("完成！")
    print(f"数据集已保存：{OUTPUT_PATH}")
    print("总样本数：", len(dataset))
    print("股票数：", dataset["symbol"].nunique())
    print("日期范围：", dataset["date"].min(), "->", dataset["date"].max())

    print("\nfinal_label 分布：")
    print(dataset["final_label"].value_counts())
    print(dataset["final_label"].value_counts(normalize=True))

    if failed_symbols:
        print("\n失败股票：")
        print(failed_symbols)

    print("\n下一步运行：")
    print("python3 train_model.py")


if __name__ == "__main__":
    main()
