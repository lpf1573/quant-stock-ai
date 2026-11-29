import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd

from review_learning import (
    apply_winrate_default_filter,
    build_winrate_rule_stats,
    eligible_review_archive_dates,
    filter_review_history_for_learning,
    score_candidates_with_winrate,
)


class ReviewLearningTests(unittest.TestCase):
    def test_learning_history_prefers_default_included_rows(self):
        history = pd.DataFrame(
            [
                {"symbol": "000001", "next_return_pct": 1.0, "included_in_default": True, "执行等级": "可交易"},
                {"symbol": "000002", "next_return_pct": -1.0, "included_in_default": False, "执行等级": "可交易"},
                {"symbol": "000003", "next_return_pct": -1.0, "included_in_default": False, "执行等级": "不建议"},
            ]
        )

        filtered = filter_review_history_for_learning(history)

        self.assertEqual(filtered["symbol"].tolist(), ["000001"])

    def test_learning_history_falls_back_to_actionable_rows_without_default_marks(self):
        history = pd.DataFrame(
            [
                {"symbol": "000001", "next_return_pct": 1.0, "included_in_default": "", "执行等级": "可交易"},
                {"symbol": "000002", "next_return_pct": 1.0, "included_in_default": "", "执行等级": "观察"},
                {"symbol": "000003", "next_return_pct": -1.0, "included_in_default": "", "执行等级": "不建议"},
                {"symbol": "000004", "next_return_pct": -1.0, "included_in_default": "", "执行等级": ""},
            ]
        )

        filtered = filter_review_history_for_learning(history)

        self.assertEqual(filtered["symbol"].tolist(), ["000001", "000002"])

    def test_default_filter_falls_back_when_all_candidates_are_avoid(self):
        candidates = pd.DataFrame(
            [
                {"symbol": "688001", "review_winrate_level": "回避", "optimized_score": 70},
                {"symbol": "688002", "review_winrate_level": "回避", "optimized_score": 60},
            ]
        )

        filtered, avoided = apply_winrate_default_filter(candidates)

        self.assertEqual(len(filtered), 2)
        self.assertEqual(len(avoided), 0)

    def test_default_filter_removes_avoid_when_other_candidates_remain(self):
        candidates = pd.DataFrame(
            [
                {"symbol": "688001", "review_winrate_level": "回避", "optimized_score": 70},
                {"symbol": "688002", "review_winrate_level": "中", "optimized_score": 60},
            ]
        )

        filtered, avoided = apply_winrate_default_filter(candidates)

        self.assertEqual(filtered["symbol"].tolist(), ["688002"])
        self.assertEqual(avoided["symbol"].tolist(), ["688001"])

    def test_high_big_loss_rule_marks_candidate_as_avoid_even_when_hit_rate_is_mixed(self):
        history = pd.DataFrame(
            [
                {"symbol": f"L{i:05d}", "next_return_pct": -6.0, "hit": False, "yaogu_v3_level": "C"}
                for i in range(6)
            ]
            + [
                {"symbol": f"W{i:05d}", "next_return_pct": 0.5, "hit": True, "yaogu_v3_level": "C"}
                for i in range(4)
            ]
        )

        stats = build_winrate_rule_stats(history, min_samples=10)
        candidates = pd.DataFrame([{"symbol": "688000", "yaogu_v3_level": "C"}])

        scored = score_candidates_with_winrate(candidates, stats, min_samples=10)

        self.assertEqual(scored.loc[0, "review_winrate_level"], "回避")
        self.assertIn("yaogu_v3_level=C", scored.loc[0, "review_rule_reason"])

    def test_next_day_risk_level_participates_in_winrate_rules(self):
        history = pd.DataFrame(
            [
                {"symbol": f"A{i:05d}", "next_return_pct": 1.0, "hit": True, "next_day_risk_level": "低"}
                for i in range(10)
            ]
            + [
                {"symbol": f"B{i:05d}", "next_return_pct": -2.0, "hit": False, "next_day_risk_level": "中"}
                for i in range(10)
            ]
        )

        stats = build_winrate_rule_stats(history, min_samples=10)
        candidates = pd.DataFrame([{"symbol": "688001", "next_day_risk_level": "中"}])

        scored = score_candidates_with_winrate(candidates, stats, min_samples=10)

        self.assertEqual(scored.loc[0, "review_winrate_level"], "回避")
        self.assertIn("next_day_risk_level=中", scored.loc[0, "review_rule_reason"])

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

    def test_correlated_rules_do_not_double_count_sample_support(self):
        history = pd.DataFrame(
            [
                {
                    "symbol": f"{i:06d}",
                    "next_return_pct": -1.0,
                    "hit": False,
                    "yaogu_v3_level": "C",
                    "yaogu_v3_action": "忽略",
                }
                for i in range(10)
            ]
        )
        stats = build_winrate_rule_stats(history, min_samples=10)
        candidates = pd.DataFrame([{"symbol": "688004", "yaogu_v3_level": "C", "yaogu_v3_action": "忽略"}])

        scored = score_candidates_with_winrate(candidates, stats, min_samples=10)

        self.assertEqual(scored.loc[0, "review_winrate_level"], "回避")
        self.assertEqual(scored.loc[0, "review_rule_sample_count"], 10)

    def test_avoid_reason_is_shown_before_other_matched_rules(self):
        rows = []
        for i in range(10):
            rows.append(
                {
                    "symbol": f"A{i:05d}",
                    "next_return_pct": 1.0,
                    "hit": True,
                    "执行等级": "可交易",
                    "yaogu_v3_level": "S",
                    "yaogu_v3_action": "重点观察",
                }
            )
            rows.append(
                {
                    "symbol": f"B{i:05d}",
                    "next_return_pct": -1.0,
                    "hit": False,
                    "industry": "弱势行业",
                }
            )
        stats = build_winrate_rule_stats(pd.DataFrame(rows), min_samples=10)
        candidates = pd.DataFrame(
            [
                {
                    "symbol": "688005",
                    "执行等级": "可交易",
                    "yaogu_v3_level": "S",
                    "yaogu_v3_action": "重点观察",
                    "industry": "弱势行业",
                }
            ]
        )

        scored = score_candidates_with_winrate(candidates, stats, min_samples=10)

        self.assertEqual(scored.loc[0, "review_winrate_level"], "回避")
        self.assertTrue(scored.loc[0, "review_rule_reason"].startswith("industry=弱势行业"))


if __name__ == "__main__":
    unittest.main()
