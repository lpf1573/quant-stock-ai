# Daily Prediction Cycle Design

## Goal

Build a daily archive and review loop that preserves each trading day's prediction artifacts and automatically reviews the previous trading day's picks once a newer trading day's market data is available.

The review target is the previous available trading-day archive, not the previous calendar day. For example, after `2026-08-03` data is archived, the cycle reviews `2026-07-31` picks.

## Current State

The project already has these pieces:

- `prediction_archive.py` writes full signals to `history/daily_signals/YYYY-MM-DD_signals.csv` and picks to `history/daily_picks/YYYY-MM-DD_picks.csv`.
- `run_prediction_archive_auto.py` writes ranked prediction snapshots to `history/daily_signals/YYYY-MM-DD_predictions.csv`.
- `review_predictions.py` reviews a specific pick date against a current signal CSV and appends results to `history/prediction_review.csv`.
- `auto_update_when_baostock_ready.py` runs the daily market/model pipeline after BaoStock publishes daily bars.

The gap is orchestration: the automated pipeline does not guarantee a complete per-day archive and does not automatically review the previous trading-day predictions after today's archive is available.

## Proposed Design

Add a small orchestration script, `daily_prediction_cycle.py`, that runs after model signals are refreshed.

The script will:

1. Load the latest available signal date from `output/yaogu_model_v3_signals.csv` or `output/latest_stock_signals.csv`.
2. Archive the full signal set and daily picks for that signal date via `prediction_archive.archive_today`.
3. Archive top ranked predictions for that signal date via `run_prediction_archive_auto.archive_predictions`.
4. Find the latest `history/daily_picks/*_picks.csv` date that is earlier than the current signal date.
5. Review that previous pick date against the current archived signal file.
6. Write or update review rows in `history/prediction_review.csv`.
7. Record status in `logs/daily_prediction_cycle/state.json`.

The existing scheduled daily pipeline should replace the standalone `run_prediction_archive_auto.py --limit 30` step with `daily_prediction_cycle.py --limit 30`.

## Data Flow

Input:

- `output/yaogu_model_v3_signals.csv`
- `output/latest_stock_signals.csv`
- `history/daily_picks/*_picks.csv`

Daily archive outputs:

- `history/daily_signals/YYYY-MM-DD_signals.csv`
- `history/daily_picks/YYYY-MM-DD_picks.csv`
- `history/daily_signals/YYYY-MM-DD_predictions.csv`

Review output:

- `history/prediction_review.csv`

SQLite sync remains delegated to the existing archive/review functions where already supported.

## Idempotency

The script must be safe to run more than once for the same trading date.

- Existing daily archive files may be overwritten only when the user passes `--overwrite`.
- Existing review rows for the same `pick_date + symbol` are replaced by `review_predictions.review_pick_date`, preserving the current behavior.
- If the current signal date has no earlier pick archive, the script logs a skipped review rather than failing.

## Error Handling

Hard failures:

- No current signal data exists.
- Signal data has no parseable date.
- Archive creation fails.

Soft skips:

- Current signal date is stale and `--allow-stale-date` is not provided.
- No previous pick archive exists.
- Previous pick archive exists but no symbols match current signal data; this still writes review rows with `未匹配` status through the existing review path.

## Testing

Add focused unit tests before implementation:

- The cycle selects the previous available trading archive instead of calendar yesterday.
- The cycle archives current-date signals and picks.
- The cycle reviews the previous archive against the current archived signal file.
- Stale-date protection skips when signal date differs from today unless `--allow-stale-date` is set.

Tests should use temporary directories and small CSV fixtures, avoiding network calls and avoiding real `output/` or `history/` mutation.

## Out of Scope

- Changing model scoring logic.
- Changing BaoStock fetch logic.
- Rebuilding historical missing archives beyond using existing archive files.
- Redesigning the Streamlit app review UI.
