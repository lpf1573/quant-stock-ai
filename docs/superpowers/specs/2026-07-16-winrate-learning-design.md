# Winrate Learning Design

Date: 2026-07-16
Project: stockenv Streamlit stock dashboard

## Goal

Improve future recommendation hit rate by extracting reusable patterns from historical review data. The first version prioritizes hit rate over number of recommendations: it is acceptable to show fewer candidates if low-probability setups are filtered or heavily downgraded.

This design adds a second-stage winrate learning layer after the existing model and rule scores. It does not retrain the main RandomForest model in the first version, because current review data has only hundreds of valid samples and is better suited for transparent filtering than for a new black-box model.

## Current State

The existing pipeline has three relevant layers:

- `train_model.py` trains a RandomForest on market labels and writes `output/latest_stock_signals.csv`.
- `yaogu_model_v3.py` adds short-term structure scoring and writes `output/yaogu_model_v3_signals.csv`.
- `app.py` loads `history/prediction_review.csv` and applies a lightweight review calibration using industry, signal status, and model-score bucket.

The current review calibration changes scores, but it does not clearly identify high-winrate or low-winrate condition combinations. It also does not provide a strong hit-rate-first filter.

Recent review data shows useful separation:

- `执行等级=可交易` has materially better hit rate than ungraded candidates.
- `signal_status=风险`, `yaogu_v3_level=C`, and low model-score buckets are poor groups.
- Some groups have too few samples and should be treated as informational, not strict rules.

## Non-Goals

- Do not retrain the main RandomForest model in this version.
- Do not introduce external data sources.
- Do not make the app hide all candidates when review history is sparse.
- Do not make recommendations look certain; this remains research and review tooling.

## Approach

Create a `review_learning.py` module that turns historical review rows into reusable winrate rules. The app will use those rules to annotate and rank current candidates.

The module will expose three core operations:

1. Build rule statistics from `history/prediction_review.csv`.
2. Score current candidates against those statistics.
3. Produce human-readable reasons for the score and level.

The initial rule dimensions are:

- `执行等级`
- `yaogu_v3_level`
- `yaogu_v3_action`
- `龙头类型`
- `signal_status`
- `model_score_bucket`
- `industry`

Single-dimension rules are used first because the current sample size is limited. A later version can add pairwise rules such as `执行等级 + yaogu_v3_level` after sample counts grow.

## Scoring

Each rule group computes:

- `sample_count`
- `hit_rate`
- `avg_return`
- `big_loss_rate`
- `confidence`, based on sample count
- `winrate_adjustment`, clipped to a bounded range

Default thresholds:

- Minimum strong-rule sample count: 10.
- `hit_rate < 35%` with enough samples: mark as `回避`.
- `35% <= hit_rate < 45%`: mark as `弱`.
- `45% <= hit_rate < 50%`: mark as `中`.
- `hit_rate >= 50%`: mark as `强`.

Candidate outputs:

- `review_winrate_score`: numeric score centered around 0.
- `review_winrate_level`: `强`, `中`, `弱`, or `回避`.
- `review_rule_reason`: compact explanation of the strongest positive and negative rules.
- `review_rule_sample_count`: total supporting sample count from matched rules.

For hit-rate-first behavior:

- `回避` candidates are excluded from the default core recommendation table.
- `弱` candidates remain visible but are downgraded.
- `强` candidates receive a ranking boost.
- Low-sample rules do not cause hard exclusion.

## App Integration

In `app.py`, after `leader_df` is built and after existing review calibration is applied:

1. Load review history.
2. Build winrate rules.
3. Apply winrate scoring to `leader_df`.
4. Recompute `optimized_score` as:

   `leader_score + review_adjustment + review_winrate_score`

5. Add a default hit-rate-first filter for the main candidate display:

   - Exclude `review_winrate_level == "回避"` from core recommendations.
   - Keep these rows available in diagnostics.

The "复盘日报 > 胜率学习" page will show:

- Overall sample count, hit rate, and average return.
- Best positive rules.
- Worst negative rules.
- Current candidates with winrate level, score, sample count, and reason.
- Existing "batch backfill review" action for missing archives.

The current candidate comparison table will include:

- `review_winrate_level`
- `review_winrate_score`
- `review_rule_sample_count`
- `review_rule_reason`

## Data Flow

1. Daily pipeline writes predictions to `history/daily_signals`.
2. Review flow writes verified outcomes to `history/prediction_review.csv`.
3. Winrate learning reads reviewed outcomes and builds rule statistics.
4. Current candidates are matched to applicable rule groups.
5. The dashboard ranks and filters candidates using the winrate layer.

## Error Handling

- If review history is missing or empty, the app falls back to existing ranking.
- If a rule dimension is missing from either history or current candidates, skip that dimension.
- If all matched rules are low sample count, keep the candidate as `中` with score 0 and a sample warning.
- If parsing review data fails, show a sidebar warning and keep the app usable.

## Testing

Add focused tests for `review_learning.py`:

- Eligible archive dates exclude already-reviewed dates and the current trading day.
- Low-winrate rules with enough samples produce `回避`.
- High-winrate rules produce `强`.
- Low-sample rules do not hard-exclude candidates.
- Candidate scoring produces readable reasons and bounded score changes.

Run:

- `./bin/python tests/test_review_learning.py`
- `./bin/python -m py_compile app.py review_learning.py`

## Rollout

Phase 1:

- Implement rule stats and candidate scoring in `review_learning.py`.
- Add tests.
- Wire results into `app.py` tables without changing daily data generation.

Phase 2:

- Enable default exclusion of `回避` candidates from core recommendations.
- Keep a diagnostic table so excluded candidates can be inspected.

Phase 3:

- Reassess after more review samples accumulate.
- Consider pairwise rules or a small second-stage model only if sample size and validation stability improve.
