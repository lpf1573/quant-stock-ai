# Winrate Learning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a hit-rate-first second-stage learning layer that extracts historical winrate rules from `history/prediction_review.csv` and uses them to score, filter, and explain current candidates.

**Architecture:** Keep the winrate learning logic in `review_learning.py` so it can be tested without importing Streamlit. `app.py` will call the module after existing review calibration, add winrate columns to `leader_df`, and filter `回避` candidates from default core recommendations while keeping diagnostics visible.

**Tech Stack:** Python 3.10, pandas, unittest, Streamlit.

## Global Constraints

- Do not retrain the main RandomForest model in this version.
- Do not introduce external data sources.
- Do not hide all candidates when review history is sparse.
- Do not make recommendations look certain; this remains research and review tooling.
- Minimum strong-rule sample count is `10`.
- `hit_rate < 35%` with enough samples maps to `回避`.
- `35% <= hit_rate < 45%` maps to `弱`.
- `45% <= hit_rate < 50%` maps to `中`.
- `hit_rate >= 50%` maps to `强`.

---

### Task 1: Winrate Rule Engine

**Files:**
- Modify: `review_learning.py`
- Modify: `tests/test_review_learning.py`

**Interfaces:**
- Consumes: normalized review rows with columns such as `symbol`, `next_return_pct`, `hit`, `执行等级`, `yaogu_v3_level`, `yaogu_v3_action`, `龙头类型`, `signal_status`, `model_score_bucket`, and `industry`.
- Produces:
  - `RULE_DIMENSIONS: tuple[str, ...]`
  - `build_winrate_rule_stats(history: pandas.DataFrame, min_samples: int = 10) -> pandas.DataFrame`
  - `score_candidates_with_winrate(candidates: pandas.DataFrame, rule_stats: pandas.DataFrame, min_samples: int = 10) -> pandas.DataFrame`
  - Output candidate columns: `review_winrate_score`, `review_winrate_level`, `review_rule_sample_count`, `review_rule_reason`

- [ ] **Step 1: Write failing tests for rule classification and candidate scoring**

Add these imports and test cases to `tests/test_review_learning.py`:

```python
import pandas as pd

from review_learning import (
    build_winrate_rule_stats,
    eligible_review_archive_dates,
    score_candidates_with_winrate,
)
```

Add these tests below the existing `ReviewLearningTests` test:

```python
    def test_low_winrate_rule_marks_candidate_as_avoid(self):
        history = pd.DataFrame(
            [
                {"symbol": f"{i:06d}", "next_return_pct": -1.0, "hit": False, "执行等级": "风险"}
                for i in range(10)
            ]
        )

        stats = build_winrate_rule_stats(history, min_samples=10)
        candidates = pd.DataFrame([{"symbol": "688001", "leader_score": 70, "执行等级": "风险"}])

        scored = score_candidates_with_winrate(candidates, stats, min_samples=10)

        self.assertEqual(scored.loc[0, "review_winrate_level"], "回避")
        self.assertLess(scored.loc[0, "review_winrate_score"], 0)
        self.assertIn("执行等级=风险", scored.loc[0, "review_rule_reason"])

    def test_high_winrate_rule_marks_candidate_as_strong(self):
        history = pd.DataFrame(
            [
                {"symbol": f"{i:06d}", "next_return_pct": 1.0, "hit": True, "执行等级": "可交易"}
                for i in range(10)
            ]
        )

        stats = build_winrate_rule_stats(history, min_samples=10)
        candidates = pd.DataFrame([{"symbol": "688002", "leader_score": 70, "执行等级": "可交易"}])

        scored = score_candidates_with_winrate(candidates, stats, min_samples=10)

        self.assertEqual(scored.loc[0, "review_winrate_level"], "强")
        self.assertGreater(scored.loc[0, "review_winrate_score"], 0)
        self.assertIn("执行等级=可交易", scored.loc[0, "review_rule_reason"])

    def test_low_sample_rule_does_not_hard_exclude_candidate(self):
        history = pd.DataFrame(
            [
                {"symbol": f"{i:06d}", "next_return_pct": -1.0, "hit": False, "执行等级": "观察"}
                for i in range(3)
            ]
        )

        stats = build_winrate_rule_stats(history, min_samples=10)
        candidates = pd.DataFrame([{"symbol": "688003", "leader_score": 70, "执行等级": "观察"}])

        scored = score_candidates_with_winrate(candidates, stats, min_samples=10)

        self.assertEqual(scored.loc[0, "review_winrate_level"], "中")
        self.assertEqual(scored.loc[0, "review_winrate_score"], 0)
        self.assertIn("样本不足", scored.loc[0, "review_rule_reason"])
```

- [ ] **Step 2: Run tests and verify they fail because functions are missing**

Run:

```bash
./bin/python tests/test_review_learning.py
```

Expected: FAIL with import errors for `build_winrate_rule_stats` and `score_candidates_with_winrate`.

- [ ] **Step 3: Implement rule statistics in `review_learning.py`**

Add this code after `eligible_review_archive_dates`:

```python
RULE_DIMENSIONS = (
    "执行等级",
    "yaogu_v3_level",
    "yaogu_v3_action",
    "龙头类型",
    "signal_status",
    "model_score_bucket",
    "industry",
)


def _normalize_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    text = series.astype(str).str.lower()
    return text.isin(["true", "1", "yes", "y"])


def _rule_level(hit_rate: float, sample_count: int, min_samples: int) -> str:
    if sample_count < min_samples:
        return "样本不足"
    if hit_rate < 35:
        return "回避"
    if hit_rate < 45:
        return "弱"
    if hit_rate < 50:
        return "中"
    return "强"


def _rule_adjustment(hit_rate: float, avg_return: float, sample_count: int, min_samples: int) -> float:
    if sample_count < min_samples:
        return 0.0
    raw = (hit_rate - 45.0) * 0.35 + avg_return * 0.8
    return float(max(min(raw, 12.0), -12.0))


def build_winrate_rule_stats(history: pd.DataFrame, min_samples: int = 10) -> pd.DataFrame:
    if history is None or history.empty or "next_return_pct" not in history.columns:
        return pd.DataFrame(
            columns=[
                "dimension",
                "value",
                "sample_count",
                "hit_rate",
                "avg_return",
                "big_loss_rate",
                "confidence",
                "winrate_adjustment",
                "rule_level",
            ]
        )

    work = history.copy()
    work["next_return_pct"] = pd.to_numeric(work["next_return_pct"], errors="coerce")
    work = work.dropna(subset=["next_return_pct"])
    if work.empty:
        return pd.DataFrame()
    if "hit" in work.columns:
        work["hit"] = _normalize_bool_series(work["hit"])
    else:
        work["hit"] = work["next_return_pct"] > 0
    work["big_loss"] = work["next_return_pct"] <= -5

    rows = []
    for dimension in RULE_DIMENSIONS:
        if dimension not in work.columns:
            continue
        values = work[dimension].fillna("未知").astype(str)
        for value, group in work.groupby(values, dropna=False):
            sample_count = int(len(group))
            hit_rate = float(group["hit"].mean() * 100)
            avg_return = float(group["next_return_pct"].mean())
            big_loss_rate = float(group["big_loss"].mean() * 100)
            rows.append(
                {
                    "dimension": dimension,
                    "value": str(value),
                    "sample_count": sample_count,
                    "hit_rate": hit_rate,
                    "avg_return": avg_return,
                    "big_loss_rate": big_loss_rate,
                    "confidence": float(min(sample_count / min_samples, 1.0)),
                    "winrate_adjustment": _rule_adjustment(hit_rate, avg_return, sample_count, min_samples),
                    "rule_level": _rule_level(hit_rate, sample_count, min_samples),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["winrate_adjustment", "sample_count"],
        ascending=[False, False],
    ).reset_index(drop=True)
```

- [ ] **Step 4: Implement candidate scoring in `review_learning.py`**

Add this code after `build_winrate_rule_stats`:

```python
def _empty_scored_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    out = candidates.copy()
    out["review_winrate_score"] = 0.0
    out["review_winrate_level"] = "中"
    out["review_rule_sample_count"] = 0
    out["review_rule_reason"] = "暂无复盘胜率规则"
    return out


def _candidate_level(score: float, has_avoid_rule: bool) -> str:
    if has_avoid_rule:
        return "回避"
    if score >= 4:
        return "强"
    if score <= -4:
        return "弱"
    return "中"


def score_candidates_with_winrate(
    candidates: pd.DataFrame,
    rule_stats: pd.DataFrame,
    min_samples: int = 10,
) -> pd.DataFrame:
    if candidates is None or candidates.empty:
        return _empty_scored_candidates(pd.DataFrame())
    if rule_stats is None or rule_stats.empty:
        return _empty_scored_candidates(candidates)

    lookup = {
        (str(row["dimension"]), str(row["value"])): row
        for _, row in rule_stats.iterrows()
    }

    rows = []
    for _, row in candidates.iterrows():
        score = 0.0
        sample_count = 0
        reasons = []
        has_avoid_rule = False
        low_sample_matches = []

        for dimension in RULE_DIMENSIONS:
            if dimension not in row.index:
                continue
            value = str(row.get(dimension, "未知"))
            rule = lookup.get((dimension, value))
            if rule is None:
                continue

            rule_samples = int(rule.get("sample_count", 0))
            sample_count += rule_samples
            level = str(rule.get("rule_level", "中"))
            hit_rate = float(rule.get("hit_rate", 0.0))
            adjustment = float(rule.get("winrate_adjustment", 0.0))

            if rule_samples < min_samples:
                low_sample_matches.append(f"{dimension}={value}样本{rule_samples}")
                continue

            score += adjustment
            reasons.append(f"{dimension}={value} 命中{hit_rate:.1f}% 样本{rule_samples} {level}")
            if level == "回避":
                has_avoid_rule = True

        bounded_score = float(max(min(score, 15.0), -15.0))
        if reasons:
            reason = "；".join(reasons[:3])
        elif low_sample_matches:
            reason = "样本不足：" + "；".join(low_sample_matches[:3])
        else:
            reason = "未匹配复盘胜率规则"

        out_row = row.copy()
        out_row["review_winrate_score"] = bounded_score
        out_row["review_winrate_level"] = _candidate_level(bounded_score, has_avoid_rule)
        out_row["review_rule_sample_count"] = int(sample_count)
        out_row["review_rule_reason"] = reason
        rows.append(out_row)

    return pd.DataFrame(rows).reset_index(drop=True)
```

- [ ] **Step 5: Run tests and verify they pass**

Run:

```bash
./bin/python tests/test_review_learning.py
```

Expected: all tests pass.

- [ ] **Step 6: Commit Task 1**

Run:

```bash
git add review_learning.py tests/test_review_learning.py
git commit -m "feat: add winrate rule scoring"
```

Expected: commit includes only `review_learning.py` and `tests/test_review_learning.py`.

### Task 2: Integrate Winrate Scoring Into Candidate Ranking

**Files:**
- Modify: `app.py`

**Interfaces:**
- Consumes:
  - `build_winrate_rule_stats(history: pd.DataFrame, min_samples: int = 10) -> pd.DataFrame`
  - `score_candidates_with_winrate(candidates: pd.DataFrame, rule_stats: pd.DataFrame, min_samples: int = 10) -> pd.DataFrame`
- Produces:
  - `leader_df` includes winrate columns.
  - `filtered` excludes `review_winrate_level == "回避"` from default candidate display.

- [ ] **Step 1: Add imports**

Change the existing import in `app.py` from:

```python
from review_learning import eligible_review_archive_dates
```

to:

```python
from review_learning import (
    build_winrate_rule_stats,
    eligible_review_archive_dates,
    score_candidates_with_winrate,
)
```

- [ ] **Step 2: Build rule stats and score candidates after review calibration**

Find this block:

```python
if use_review_calibration:
    leader_df, review_stats = apply_review_calibration(leader_df, review_history)
else:
    leader_df["optimized_score"] = pd.to_numeric(leader_df.get("leader_score", 0), errors="coerce").fillna(0)
leader_df = add_next_day_risk_control(leader_df)
```

Replace it with:

```python
winrate_rule_stats = pd.DataFrame()
if use_review_calibration:
    leader_df, review_stats = apply_review_calibration(leader_df, review_history)
    winrate_rule_stats = build_winrate_rule_stats(review_history, min_samples=10)
    leader_df = score_candidates_with_winrate(leader_df, winrate_rule_stats, min_samples=10)
    leader_df["optimized_score"] = (
        pd.to_numeric(leader_df.get("leader_score", 0), errors="coerce").fillna(0)
        + pd.to_numeric(leader_df.get("review_adjustment", 0), errors="coerce").fillna(0)
        + pd.to_numeric(leader_df.get("review_winrate_score", 0), errors="coerce").fillna(0)
    )
else:
    leader_df["optimized_score"] = pd.to_numeric(leader_df.get("leader_score", 0), errors="coerce").fillna(0)
    leader_df["review_winrate_score"] = 0.0
    leader_df["review_winrate_level"] = "中"
    leader_df["review_rule_sample_count"] = 0
    leader_df["review_rule_reason"] = "未启用复盘胜率校准"
leader_df = add_next_day_risk_control(leader_df)
```

- [ ] **Step 3: Apply hit-rate-first filtering to the default candidate set**

Find this block:

```python
filtered = leader_df.copy()
```

Replace it with:

```python
filtered = leader_df.copy()
if use_review_calibration and "review_winrate_level" in filtered.columns:
    avoided_candidates = filtered[filtered["review_winrate_level"] == "回避"].copy()
    filtered = filtered[filtered["review_winrate_level"] != "回避"].copy()
else:
    avoided_candidates = pd.DataFrame()
```

- [ ] **Step 4: Expose avoided candidates count near the top metrics**

Find the metric row that starts with:

```python
m1, m2, m3, m4, m5 = st.columns(5, gap="small")
```

After that row's metric-card block, add:

```python
if use_review_calibration and not avoided_candidates.empty:
    st.caption(f"胜率优先过滤：已从核心候选中暂避 {len(avoided_candidates)} 只历史低胜率组合，仍可在胜率学习诊断中查看。")
```

- [ ] **Step 5: Run syntax check**

Run:

```bash
./bin/python -m py_compile app.py review_learning.py
```

Expected: exit code 0.

- [ ] **Step 6: Run existing review learning tests**

Run:

```bash
./bin/python tests/test_review_learning.py
```

Expected: all tests pass.

- [ ] **Step 7: Commit Task 2**

Run:

```bash
git add app.py
git commit -m "feat: apply winrate scoring to candidates"
```

Expected: commit includes only `app.py`.

### Task 3: Add Winrate Learning Diagnostics to Review Page

**Files:**
- Modify: `app.py`

**Interfaces:**
- Consumes: `winrate_rule_stats` from Task 2.
- Produces: Review page sections for positive rules, negative rules, and current candidate winrate diagnostics.

- [ ] **Step 1: Add winrate metrics to "胜率学习" page**

In `app.py`, inside:

```python
elif review_view == "🧠 胜率学习":
```

After this metric block:

```python
k1.metric("学习样本", valid_count)
k2.metric("历史命中率", f"{hit_rate:.1f}%")
k3.metric("历史均收", f"{avg_return:.2f}%")
```

Add:

```python
            if not winrate_rule_stats.empty:
                strong_rules = winrate_rule_stats[
                    (winrate_rule_stats["rule_level"] == "强")
                    & (winrate_rule_stats["sample_count"] >= 10)
                ].copy()
                avoid_rules = winrate_rule_stats[
                    (winrate_rule_stats["rule_level"] == "回避")
                    & (winrate_rule_stats["sample_count"] >= 10)
                ].copy()
                r1, r2 = st.columns(2)
                r1.metric("高胜率规则", len(strong_rules))
                r2.metric("回避规则", len(avoid_rules))
```

- [ ] **Step 2: Show positive and negative rule tables**

After the existing "分组校准表" section, add:

```python
            if not winrate_rule_stats.empty:
                st.markdown("#### 高胜率规则")
                strong_view = winrate_rule_stats[
                    (winrate_rule_stats["rule_level"] == "强")
                    & (winrate_rule_stats["sample_count"] >= 10)
                ].head(20)
                if strong_view.empty:
                    st.info("暂无样本足够的高胜率规则。")
                else:
                    render_dataframe(strong_view.round(2), use_container_width=True, hide_index=True)

                st.markdown("#### 低胜率回避规则")
                avoid_view = winrate_rule_stats[
                    (winrate_rule_stats["rule_level"] == "回避")
                    & (winrate_rule_stats["sample_count"] >= 10)
                ].sort_values(["hit_rate", "sample_count"], ascending=[True, False]).head(20)
                if avoid_view.empty:
                    st.info("暂无样本足够的回避规则。")
                else:
                    render_dataframe(avoid_view.round(2), use_container_width=True, hide_index=True)
```

- [ ] **Step 3: Expand current candidate comparison columns**

Find the `compare_cols` list in the "当前候选优化对比" section and replace it with:

```python
            compare_cols = [
                "display_name", "industry", "signal_status", "执行等级", "yaogu_v3_level", "龙头类型",
                "leader_score", "optimized_score", "review_adjustment",
                "review_winrate_level", "review_winrate_score", "review_rule_sample_count", "review_rule_reason",
                "review_sample_count", "review_hit_rate", "review_avg_return",
            ]
```

- [ ] **Step 4: Add avoided candidates diagnostic table**

After the current candidate comparison table, add:

```python
            if use_review_calibration and not avoided_candidates.empty:
                st.markdown("#### 胜率回避候选")
                avoid_cols = [
                    "display_name", "industry", "signal_status", "执行等级", "yaogu_v3_level", "龙头类型",
                    "leader_score", "review_winrate_score", "review_rule_reason",
                ]
                avoid_cols = [c for c in avoid_cols if c in avoided_candidates.columns]
                render_dataframe(display_table(avoided_candidates[avoid_cols].head(50)), use_container_width=True, hide_index=True)
```

- [ ] **Step 5: Run syntax and tests**

Run:

```bash
./bin/python -m py_compile app.py review_learning.py
./bin/python tests/test_review_learning.py
```

Expected: both commands exit 0.

- [ ] **Step 6: Restart Streamlit**

Stop any current Streamlit process if one is running in the active session, then run:

```bash
./bin/streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```

Expected: Streamlit reports `URL: http://127.0.0.1:8501`.

- [ ] **Step 7: Commit Task 3**

Run:

```bash
git add app.py
git commit -m "feat: show winrate learning diagnostics"
```

Expected: commit includes only `app.py`.

### Task 4: End-to-End Verification

**Files:**
- Read: `history/prediction_review.csv`
- Read: `app.py`
- Read: `review_learning.py`

**Interfaces:**
- Consumes: implemented winrate columns and Streamlit runtime.
- Produces: verified local app behavior and summary metrics.

- [ ] **Step 1: Run full local verification commands**

Run:

```bash
./bin/python tests/test_review_learning.py
./bin/python -m py_compile app.py review_learning.py
lsof -nP -iTCP:8501 -sTCP:LISTEN
```

Expected:

- Unit tests pass.
- Compile command exits 0.
- `lsof` shows a Python process listening on `127.0.0.1:8501`.

- [ ] **Step 2: Check winrate columns can be produced from current data**

Run:

```bash
./bin/python - <<'PY'
import pandas as pd
from review_learning import build_winrate_rule_stats, score_candidates_with_winrate

history = pd.read_csv("history/prediction_review.csv")
stats = build_winrate_rule_stats(history)
candidates = pd.read_csv("output/yaogu_model_v3_signals.csv")
scored = score_candidates_with_winrate(candidates, stats)
print("rules", len(stats))
print("candidates", len(scored))
print(scored[["symbol", "review_winrate_level", "review_winrate_score", "review_rule_reason"]].head(10).to_string(index=False))
PY
```

Expected:

- `rules` is greater than 0.
- `candidates` is greater than 0.
- Output includes `review_winrate_level`, `review_winrate_score`, and readable reasons.

- [ ] **Step 3: Inspect final diff**

Run:

```bash
git status --short
git diff --stat HEAD
```

Expected: no unrelated files are staged for the final task; any uncommitted changes are understood and either committed or reported.

- [ ] **Step 4: Final commit if needed**

If Task 4 produced doc or verification-only changes, commit them:

```bash
git add docs/superpowers/plans/2026-07-16-winrate-learning.md
git commit -m "docs: add winrate learning implementation plan"
```

Expected: plan commit includes only this plan file.
