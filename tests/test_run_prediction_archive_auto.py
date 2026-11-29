import pathlib
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from run_prediction_archive_auto import rank_predictions


class RunPredictionArchiveAutoTests(unittest.TestCase):
    def test_rank_predictions_marks_actionable_rows_as_default_included(self):
        predictions = pd.DataFrame(
            [
                {"symbol": "688001", "optimized_score": 80, "执行等级": "不建议"},
                {"symbol": "688002", "optimized_score": 70, "执行等级": "可交易"},
                {"symbol": "688003", "optimized_score": 60, "执行等级": "观察"},
            ]
        )

        ranked = rank_predictions(predictions)

        included = ranked.set_index("symbol")["included_in_default"].to_dict()
        self.assertFalse(included["688001"])
        self.assertTrue(included["688002"])
        self.assertTrue(included["688003"])


if __name__ == "__main__":
    unittest.main()
