"""
Refresh dashboard side outputs without blocking the core market/model pipeline.

This script is intentionally best-effort: each module is attempted and logged,
but a transient third-party API failure should not mark the full daily pipeline
as failed after market data and model signals are already refreshed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STEP_TIMEOUT_SECONDS = 120


def run_step(name: str, args: list[str]) -> tuple[str, int, str]:
    try:
        result = subprocess.run(
            [sys.executable, *args],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=STEP_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return name, 124, f"{name} 超时 {STEP_TIMEOUT_SECONDS} 秒，已跳过"
    output = "\n".join(part for part in [result.stdout, result.stderr] if part).strip()
    return name, result.returncode, output[-2000:]


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh dashboard side outputs.")
    parser.add_argument("--date", default="", help="Target A-share date, format YYYY-MM-DD.")
    args = parser.parse_args()
    date_text = args.date or datetime.now().strftime("%Y-%m-%d")

    steps = [
        ("妖股Top10", ["yaogu_daily_picker.py", "--date", date_text]),
        ("每日市场情报", ["daily_market_intel.py", "--date", date_text]),
        ("板块轮动", ["sector_rotation.py"]),
        ("全球风险偏好", ["global_risk_appetite.py"]),
        ("美股隔夜", ["us_overnight_signal.py"]),
    ]

    failures = []
    for name, command in steps:
        print(f"\n=== {name} ===", flush=True)
        step_name, code, output = run_step(name, command)
        if code == 0:
            print(f"{step_name} 完成", flush=True)
        else:
            failures.append(step_name)
            print(f"{step_name} 失败，退出码 {code}", flush=True)
        if output:
            print(output, flush=True)

    if failures:
        print("\n子页面刷新存在失败项：" + "、".join(failures), flush=True)
    else:
        print("\n全部子页面刷新完成。", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
