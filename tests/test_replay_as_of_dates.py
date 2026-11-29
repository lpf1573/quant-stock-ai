import pathlib
import sys
import unittest
from unittest import mock

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


class ReplayAsOfDateTests(unittest.TestCase):
    def test_update_market_dataset_uses_short_request_timeout(self):
        import update_market_dataset

        self.assertEqual(update_market_dataset.REQUEST_TIMEOUT_SECONDS, 30)

    def test_update_market_dataset_sets_baostock_socket_timeout(self):
        import update_market_dataset

        socket = mock.Mock()

        with mock.patch(
            "baostock.common.context.default_socket", socket, create=True
        ):
            update_market_dataset.configure_baostock_socket_timeout()

        socket.settimeout.assert_called_once_with(
            update_market_dataset.REQUEST_TIMEOUT_SECONDS
        )

    def test_update_market_dataset_parses_end_date_override(self):
        import update_market_dataset

        args = update_market_dataset.parse_args(["--end-date", "2026-07-29"])

        self.assertEqual(args.end_date, "2026-07-29")

    def test_update_market_dataset_refreshes_active_stock_pool_from_baostock(self):
        import update_market_dataset

        class FakeResult:
            error_code = "0"
            error_msg = ""
            fields = ["code", "code_name", "ipoDate", "outDate", "type", "status"]

            def __init__(self):
                self.rows = iter(
                    [
                        ["sh.688001", "active old", "2024-01-01", "", "1", "1"],
                        ["sh.688999", "active new", "2026-07-01", "", "1", "1"],
                        ["sh.688998", "not listed yet", "2026-08-01", "", "1", "1"],
                        ["sh.688997", "delisted", "2024-01-01", "2026-07-15", "1", "1"],
                        ["sh.688996", "inactive", "2024-01-01", "", "1", "0"],
                        ["sh.688995", "not stock", "2024-01-01", "", "2", "1"],
                        ["sz.300001", "wrong board", "2024-01-01", "", "1", "1"],
                    ]
                )
                self.current = None

            def next(self):
                try:
                    self.current = next(self.rows)
                    return True
                except StopIteration:
                    return False

            def get_row_data(self):
                return self.current

        fake_bs = mock.Mock()
        fake_bs.query_stock_basic.return_value = FakeResult()

        with mock.patch.object(update_market_dataset, "bs", fake_bs), \
             mock.patch.object(update_market_dataset, "STOCK_POOL_PATH", "unused.csv"), \
             mock.patch.object(update_market_dataset, "OUTPUT_DIR", "unused-output"), \
             mock.patch.object(update_market_dataset, "END_DATE", "2026-07-29"), \
             mock.patch.object(update_market_dataset.os.path, "exists", return_value=True), \
             mock.patch.object(update_market_dataset.pd.DataFrame, "to_csv"):
            symbols = update_market_dataset.get_stock_pool()

        self.assertEqual(symbols, ["sh.688001", "sh.688999"])
        fake_bs.query_stock_basic.assert_called_once()

    def test_train_model_filters_rows_at_or_before_as_of_date(self):
        import train_model

        df = pd.DataFrame(
            [
                {"symbol": "688001", "date": "2026-07-28", "final_label": 1},
                {"symbol": "688001", "date": "2026-07-29", "final_label": 0},
                {"symbol": "688001", "date": "2026-07-30", "final_label": -1},
            ]
        )
        df["date"] = pd.to_datetime(df["date"])

        filtered = train_model.filter_as_of_date(df, "2026-07-29")

        self.assertEqual(filtered["date"].max().strftime("%Y-%m-%d"), "2026-07-29")
        self.assertEqual(len(filtered), 2)

    def test_yaogu_model_filters_rows_at_or_before_as_of_date(self):
        import yaogu_model_v3

        df = pd.DataFrame(
            [
                {"symbol": "688001", "date": "2026-07-28"},
                {"symbol": "688001", "date": "2026-07-29"},
                {"symbol": "688001", "date": "2026-07-30"},
            ]
        )
        df["date"] = pd.to_datetime(df["date"])

        filtered = yaogu_model_v3.filter_as_of_date(df, "2026-07-29")

        self.assertEqual(filtered["date"].max().strftime("%Y-%m-%d"), "2026-07-29")
        self.assertEqual(len(filtered), 2)


if __name__ == "__main__":
    unittest.main()
