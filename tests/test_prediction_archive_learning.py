import pathlib
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from prediction_archive import apply_review_learning_to_picks


class PredictionArchiveLearningTests(unittest.TestCase):
    def test_review_learning_penalizes_known_weak_candidates_before_archiving(self):
        candidates = pd.DataFrame(
            [
                {
                    "symbol": "000001",
                    "final_pick_score": 80.0,
                    "yaogu_v3_level": "S",
                    "yaogu_v3_action": "重点观察",
                },
                {
                    "symbol": "000002",
                    "final_pick_score": 82.0,
                    "yaogu_v3_level": "C",
                    "yaogu_v3_action": "忽略",
                },
            ]
        )
        history = pd.DataFrame(
            [
                {"symbol": f"W{i:05d}", "next_return_pct": 1.0, "hit": True, "yaogu_v3_level": "S", "yaogu_v3_action": "重点观察"}
                for i in range(2)
            ]
            + [
                {"symbol": f"L{i:05d}", "next_return_pct": -6.0, "hit": False, "yaogu_v3_level": "C", "yaogu_v3_action": "忽略"}
                for i in range(2)
            ]
        )

        scored = apply_review_learning_to_picks(candidates, history, min_samples=2)

        self.assertEqual(scored["symbol"].tolist(), ["000001", "000002"])
        self.assertEqual(scored.loc[scored["symbol"] == "000002", "review_winrate_level"].iloc[0], "回避")
        self.assertLess(
            scored.loc[scored["symbol"] == "000002", "final_pick_score"].iloc[0],
            scored.loc[scored["symbol"] == "000001", "final_pick_score"].iloc[0],
        )


if __name__ == "__main__":
    unittest.main()
