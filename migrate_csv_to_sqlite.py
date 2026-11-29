"""
Migrate existing stockenv CSV outputs into output/stockenv.db.

This is additive and keeps all CSV files in place.
"""

from __future__ import annotations

from pathlib import Path

from db_store import ROOT, sync_csv


PREDICTION_ARCHIVE_DIR = ROOT / "history" / "daily_signals"


def sync_prediction_archives() -> int:
    count = 0
    if not PREDICTION_ARCHIVE_DIR.exists():
        return count
    for path in sorted(PREDICTION_ARCHIVE_DIR.glob("*_predictions.csv")):
        if sync_csv(path, table="prediction_archives", key_cols=["date", "symbol"], replace=False):
            count += 1
    return count


def main() -> int:
    synced = 0
    known_paths = [
        "output/a_share_labeled_dataset_with_auto_manual_label.csv",
        "output/latest_stock_signals.csv",
        "output/yaogu_model_v3_signals.csv",
        "output/yaogu_daily_top10.csv",
        "output/global_risk_appetite.csv",
        "output/us_overnight_signal.csv",
        "output/sector_rotation_daily.csv",
        "output/sector_rotation_monthly.csv",
        "output/sector_rotation_latest.csv",
    ]
    for item in known_paths:
        path = ROOT / item
        if path.exists() and sync_csv(path):
            print(f"已同步：{Path(item).as_posix()}")
            synced += 1

    archives = sync_prediction_archives()
    print(f"已同步预测存档文件：{archives}")
    print(f"核心CSV同步完成：{synced}")
    print("数据库路径：output/stockenv.db")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
