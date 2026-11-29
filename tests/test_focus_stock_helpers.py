import pathlib
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from focus_stock_helpers import symbols_requiring_remote_history


class FocusStockHelperTests(unittest.TestCase):
    def test_stale_local_focus_symbol_requires_remote_history(self):
        local_history = pd.DataFrame(
            [
                {"symbol": "688012", "date": "2026-07-14"},
                {"symbol": "688206", "date": "2026-07-22"},
            ]
        )

        missing = symbols_requiring_remote_history(
            local_history,
            ["688012", "002594", "688206"],
            "2026-07-22",
        )

        self.assertEqual(missing, ["688012", "002594"])

    def test_no_target_date_only_fetches_absent_symbols(self):
        local_history = pd.DataFrame([{"symbol": "688012", "date": "2026-07-14"}])

        missing = symbols_requiring_remote_history(local_history, ["688012", "002594"], None)

        self.assertEqual(missing, ["002594"])


if __name__ == "__main__":
    unittest.main()
