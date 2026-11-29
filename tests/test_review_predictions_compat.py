import pathlib
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import review_predictions


class ReviewPredictionsCompatTests(unittest.TestCase):
    def test_review_pick_date_handles_existing_history_without_pick_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pick_dir = root / "daily_picks"
            pick_dir.mkdir()
            review_path = root / "prediction_review.csv"
            current_path = root / "current.csv"

            pd.DataFrame(
                [{"symbol": "688001", "date": "2026-07-28", "close": 10.0}]
            ).to_csv(pick_dir / "2026-07-28_picks.csv", index=False)
            pd.DataFrame(
                [{"symbol": "688001", "date": "2026-07-29", "close": 11.0}]
            ).to_csv(current_path, index=False)
            pd.DataFrame(
                [{"symbol": "688002", "prediction_date": "2026-07-27", "review_date": "2026-07-28"}]
            ).to_csv(review_path, index=False)

            old_pick_dir = review_predictions.DAILY_PICK_DIR
            old_review_path = review_predictions.REVIEW_PATH
            try:
                review_predictions.DAILY_PICK_DIR = pick_dir
                review_predictions.REVIEW_PATH = review_path

                reviewed = review_predictions.review_pick_date("2026-07-28", current_path)
            finally:
                review_predictions.DAILY_PICK_DIR = old_pick_dir
                review_predictions.REVIEW_PATH = old_review_path

            self.assertEqual(len(reviewed), 1)
            saved = pd.read_csv(review_path, dtype=str)
            self.assertIn("pick_date", saved.columns)
            self.assertIn("688002", set(saved["symbol"].astype(str).str.zfill(6)))
            self.assertIn("688001", set(saved["symbol"].astype(str).str.zfill(6)))


if __name__ == "__main__":
    unittest.main()
