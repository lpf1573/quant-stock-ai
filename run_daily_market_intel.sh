#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
./bin/python daily_market_intel.py --date "$(date +%F)"
