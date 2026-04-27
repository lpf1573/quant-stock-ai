import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def get_today_market():
    """
    获取 A 股实时行情
    """
    df = ak.stock_zh_a_spot_em()

    # 统一字段
    keep_cols = [
        "代码", "名称", "最新价", "涨跌幅", "成交额",
        "换手率", "量比", "市盈率-动态", "总市值", "流通市值"
    ]

    df = df[[c for c in keep_cols if c in df.columns]].copy()

    # 转数值
    num_cols = ["最新价", "涨跌幅", "成交额", "换手率", "量比", "总市值", "流通市值"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def calc_main_force_score(df):
    """
    主力行为评分模型
    满分 100 分
    """

    df = df.copy()
    df["主力评分"] = 0

    # 1. 涨幅强度：最高 25 分
    df["涨幅分"] = np.select(
        [
            df["涨跌幅"] >= 9,
            df["涨跌幅"] >= 6,
            df["涨跌幅"] >= 3,
            df["涨跌幅"] > 0
        ],
        [25, 18, 10, 5],
        default=0
    )

    # 2. 量比：最高 25 分
    df["量比分"] = np.select(
        [
            df["量比"] >= 5,
            df["量比"] >= 3,
            df["量比"] >= 2,
            df["量比"] >= 1.2
        ],
        [25, 18, 12, 6],
        default=0
    )

    # 3. 换手率：最高 20 分
    df["换手分"] = np.select(
        [
            df["换手率"] >= 15,
            df["换手率"] >= 8,
            df["换手率"] >= 4,
            df["换手率"] >= 2
        ],
        [20, 16, 10, 5],
        default=0
    )

    # 4. 成交额：最高 20 分
    df["成交额分"] = np.select(
        [
            df["成交额"] >= 5e9,
            df["成交额"] >= 2e9,
            df["成交额"] >= 1e9,
            df["成交额"] >= 5e8
        ],
        [20, 16, 10, 5],
        default=0
    )

    # 5. 低价/小中盘弹性：最高 10 分
    df["弹性分"] = np.select(
        [
            (df["最新价"] <= 20) & (df["流通市值"] <= 2e10),
            (df["最新价"] <= 40) & (df["流通市值"] <= 5e10)
        ],
        [10, 5],
        default=0
    )

    df["主力评分"] = (
        df["涨幅分"]
        + df["量比分"]
        + df["换手分"]
        + df["成交额分"]
        + df["弹性分"]
    )

    return df


def classify_stock(row):
    """
    主力行为分类
    """
    score = row["主力评分"]
    pct = row["涨跌幅"]
    vol_ratio = row["量比"]
    turnover = row["换手率"]

    if score >= 80 and pct >= 7:
        return "强攻击型：疑似主力主动进攻"
    elif score >= 65 and pct >= 3:
        return "吸筹拉升型：资金明显介入"
    elif score >= 55 and pct < 3 and turnover >= 8:
        return "高换手分歧：可能洗盘，也可能出货"
    elif pct < 0 and vol_ratio >= 3:
        return "放量下跌：风险偏高"
    else:
        return "普通波动"


def main():
    df = get_today_market()

    # 过滤 ST、北交所、过低成交额
    df = df[~df["名称"].str.contains("ST", na=False)]
    df = df[~df["代码"].str.startswith(("8", "4"))]
    df = df[df["成交额"] >= 2e8]

    scored = calc_main_force_score(df)
    scored["行为判断"] = scored.apply(classify_stock, axis=1)

    result = scored.sort_values("主力评分", ascending=False)

    cols = [
        "代码", "名称", "最新价", "涨跌幅", "量比", "换手率",
        "成交额", "流通市值", "主力评分", "行为判断"
    ]

    print(result[cols].head(30))

    result[cols].to_csv("main_force_radar.csv", index=False, encoding="utf-8-sig")
    print("\n已保存：main_force_radar.csv")


if __name__ == "__main__":
    main()