#!/usr/bin/env zsh
set -euo pipefail

ROOT="/Users/apple/stockenv"
LABEL="com.stockenv.prediction-archive-auto"
SRC="$ROOT/launchd/$LABEL.plist"
DST="$HOME/Library/LaunchAgents/$LABEL.plist"

mkdir -p "$HOME/Library/LaunchAgents"
mkdir -p "$ROOT/logs/prediction_archive_auto"

cp "$SRC" "$DST"

launchctl bootout "gui/$(id -u)" "$DST" >/dev/null 2>&1 || true
launchctl bootstrap "gui/$(id -u)" "$DST"
launchctl enable "gui/$(id -u)/$LABEL"

echo "已安装今日预测自动存档任务：$LABEL"
echo "查看状态：launchctl print gui/$(id -u)/$LABEL"
echo "查看日志：tail -f $ROOT/logs/prediction_archive_auto/prediction_archive_auto.log"
