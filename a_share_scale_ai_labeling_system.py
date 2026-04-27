"""
中国A股版 Scale AI 数据标注系统（Python版）

目标：
1. 读取A股历史行情数据
2. 自动生成技术指标特征
3. 自动打标签：未来N日收益是否超过阈值
4. 导出可用于机器学习训练的CSV数据集

安装依赖：
    pip install pandas numpy akshare ta scikit-learn

说明：
    - akshare 用于获取A股数据
    - ta 用于生成技术指标
    - 本脚本先做“数据标注系统”，不是直接预测系统
"""

import os
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    import akshare as ak
except ImportError:
    ak = None

try:
    import ta
except ImportError:
    ta = None


# =========================
# 1. 配置区
# =========================

@dataclass
class LabelConfig:
    future_days: int = 5          # 看未来几天
    up_threshold: float = 0.05    # 未来N日涨幅超过5%，标记为1
    down_threshold: float = -0.03 # 未来N日跌幅小于-3%，标记为-1


@dataclass
class DataConfig:
    start_date: str = "20200101"
    end_date: str = "20261231"
    adjust: str = "qfq"          # qfq=前复权，hfq=后复权，空字符串=不复权
    output_dir: str = "output"


# =========================
# 2. 数据获取模块
# =========================

class AShareDataLoader:
    """A股行情数据加载器"""

    def __init__(self, config: DataConfig):
        self.config = config
        os.makedirs(config.output_dir, exist_ok=True)

    def fetch_daily_data(self, symbol: str) -> pd.DataFrame:
        """
        获取单只A股日线数据

        symbol 示例：
            "600519" 贵州茅台
            "000001" 平安银行
            "300750" 宁德时代
        """
        if ak is None:
            raise ImportError("请先安装 akshare：pip install akshare")

        print(f"正在获取 {symbol} 日线数据...")

        df = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            adjust=self.config.adjust,
        )

        if df.empty:
            raise ValueError(f"没有获取到 {symbol} 的数据")

        # 统一字段名
        rename_map = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "振幅": "amplitude",
            "涨跌幅": "pct_change",
            "涨跌额": "change",
            "换手率": "turnover",
        }
        df = df.rename(columns=rename_map)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        df["symbol"] = symbol

        return df


# =========================
# 3. 特征工程模块
# =========================

class FeatureEngineer:
    """生成技术指标特征"""

    def add_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # 日收益率
        df["return_1d"] = df["close"].pct_change()

        # 均线
        df["ma5"] = df["close"].rolling(5).mean()
        df["ma10"] = df["close"].rolling(10).mean()
        df["ma20"] = df["close"].rolling(20).mean()
        df["ma60"] = df["close"].rolling(60).mean()

        # 均线偏离率
        df["close_ma5_ratio"] = df["close"] / df["ma5"] - 1
        df["close_ma20_ratio"] = df["close"] / df["ma20"] - 1
        df["close_ma60_ratio"] = df["close"] / df["ma60"] - 1

        # 成交量均线
        df["vol_ma5"] = df["volume"].rolling(5).mean()
        df["vol_ma20"] = df["volume"].rolling(20).mean()
        df["volume_ratio"] = df["volume"] / df["vol_ma20"]

        # 波动率
        df["volatility_10d"] = df["return_1d"].rolling(10).std()
        df["volatility_20d"] = df["return_1d"].rolling(20).std()

        # K线实体强度
        df["body_ratio"] = (df["close"] - df["open"]) / df["open"]
        df["upper_shadow_ratio"] = (df["high"] - df[["open", "close"]].max(axis=1)) / df["open"]
        df["lower_shadow_ratio"] = (df[["open", "close"]].min(axis=1) - df["low"]) / df["open"]

        return df

    def add_ta_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加 ta 库指标"""
        if ta is None:
            print("未安装 ta 库，跳过高级技术指标。安装：pip install ta")
            return df

        df = df.copy()

        # RSI
        df["rsi_6"] = ta.momentum.RSIIndicator(close=df["close"], window=6).rsi()
        df["rsi_14"] = ta.momentum.RSIIndicator(close=df["close"], window=14).rsi()

        # MACD
        macd = ta.trend.MACD(close=df["close"])
        df["macd"] = macd.macd()
        df["macd_signal"] = macd.macd_signal()
        df["macd_diff"] = macd.macd_diff()

        # 布林带
        boll = ta.volatility.BollingerBands(close=df["close"], window=20, window_dev=2)
        df["boll_high"] = boll.bollinger_hband()
        df["boll_low"] = boll.bollinger_lband()
        df["boll_width"] = (df["boll_high"] - df["boll_low"]) / df["close"]
        df["boll_position"] = (df["close"] - df["boll_low"]) / (df["boll_high"] - df["boll_low"])

        return df

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self.add_basic_features(df)
        df = self.add_ta_features(df)
        return df


# =========================
# 4. 自动打标签模块
# =========================

class StockLabeler:
    """股票数据自动标注器"""

    def __init__(self, config: LabelConfig):
        self.config = config

    def add_future_return_label(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        标签逻辑：
            future_return >= up_threshold   => label = 1，代表强势上涨样本
            future_return <= down_threshold => label = -1，代表下跌风险样本
            其他                             => label = 0，代表普通样本
        """
        df = df.copy()
        n = self.config.future_days

        df["future_close"] = df["close"].shift(-n)
        df["future_return"] = df["future_close"] / df["close"] - 1

        conditions = [
            df["future_return"] >= self.config.up_threshold,
            df["future_return"] <= self.config.down_threshold,
        ]
        choices = [1, -1]

        df["label"] = np.select(conditions, choices, default=0)

        return df

    def add_limit_up_like_label(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        额外标签：疑似涨停/强势日
        注意：这里是简化版，不区分主板、创业板、科创板、ST。
        """
        df = df.copy()
        df["is_strong_day"] = (df["pct_change"] >= 9.5).astype(int)
        return df

    def build_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self.add_future_return_label(df)
        df = self.add_limit_up_like_label(df)
        return df


# =========================
# 5. 数据集构建模块
# =========================

class DatasetBuilder:
    """构建机器学习训练集"""

    def __init__(self, data_config: DataConfig, label_config: LabelConfig):
        self.data_config = data_config
        self.label_config = label_config
        self.loader = AShareDataLoader(data_config)
        self.feature_engineer = FeatureEngineer()
        self.labeler = StockLabeler(label_config)

    def build_single_stock_dataset(self, symbol: str) -> pd.DataFrame:
        df = self.loader.fetch_daily_data(symbol)
        df = self.feature_engineer.build_features(df)
        df = self.labeler.build_labels(df)

        # 删除未来数据不足、指标不足导致的空值
        df = df.dropna().reset_index(drop=True)

        return df

    def build_multi_stock_dataset(self, symbols: List[str], sleep_seconds: float = 0.5) -> pd.DataFrame:
        all_data = []

        for symbol in symbols:
            try:
                df = self.build_single_stock_dataset(symbol)
                all_data.append(df)
                print(f"{symbol} 完成，样本数：{len(df)}")
                time.sleep(sleep_seconds)
            except Exception as e:
                print(f"{symbol} 失败：{e}")

        if not all_data:
            raise ValueError("没有成功构建任何股票数据")

        dataset = pd.concat(all_data, ignore_index=True)
        return dataset

    def save_dataset(self, df: pd.DataFrame, filename: str = "a_share_labeled_dataset.csv") -> str:
        path = os.path.join(self.data_config.output_dir, filename)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"数据集已保存：{path}")
        return path


# =========================
# 6. 简单质量检查模块
# =========================

class DatasetInspector:
    """检查标注数据质量"""

    @staticmethod
    def inspect(df: pd.DataFrame) -> None:
        print("\n========== 数据集概览 ==========")
        print("样本数量：", len(df))
        print("股票数量：", df["symbol"].nunique())
        print("日期范围：", df["date"].min(), "->", df["date"].max())

        print("\n========== 标签分布 ==========")
        print(df["label"].value_counts(dropna=False))
        print(df["label"].value_counts(normalize=True, dropna=False))

        print("\n========== 缺失值最多的字段 ==========")
        print(df.isna().sum().sort_values(ascending=False).head(20))

        print("\n========== 未来收益分布 ==========")
        print(df["future_return"].describe())


# =========================
# 7. 主程序入口
# =========================

if __name__ == "__main__":
    # 你可以先用几只股票测试
    symbols = [
        "600519",  # 贵州茅台
        "000001",  # 平安银行
        "300750",  # 宁德时代
        "002415",  # 海康威视
        "601318",  # 中国平安
    ]

    data_config = DataConfig(
        start_date="20200101",
        end_date="20261231",
        adjust="qfq",
        output_dir="output",
    )

    label_config = LabelConfig(
        future_days=5,
        up_threshold=0.05,
        down_threshold=-0.03,
    )

    builder = DatasetBuilder(data_config, label_config)
    dataset = builder.build_multi_stock_dataset(symbols)

    DatasetInspector.inspect(dataset)

    builder.save_dataset(dataset, "a_share_labeled_dataset.csv")

    print("\n完成：你已经得到一个可用于AI选股模型训练的标注数据集。")
