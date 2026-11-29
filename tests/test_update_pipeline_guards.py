import pathlib
import subprocess
import sys
import unittest
from unittest.mock import patch


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import auto_update_when_baostock_ready as auto_update
import refresh_dashboard_outputs as dashboard_refresh
import update_market_dataset as market_update


class UpdatePipelineGuardTests(unittest.TestCase):
    def test_market_update_receives_requested_target_date(self):
        rendered = auto_update.render_task(auto_update.DEFAULT_TASKS[0], "2026-11-27")

        self.assertEqual(
            rendered,
            ["update_market_dataset.py", "--end-date", "2026-11-27"],
        )

    def test_prediction_archive_accepts_explicit_historical_target(self):
        archive_task = next(
            task
            for task in auto_update.DEFAULT_TASKS
            if task[0] == "run_prediction_archive_auto.py"
        )

        self.assertIn("--allow-stale-date", archive_task)

    def test_dashboard_step_timeout_is_reported_and_skipped(self):
        timeout = subprocess.TimeoutExpired(["daily_market_intel.py"], 120)
        with patch.object(dashboard_refresh.subprocess, "run", side_effect=timeout):
            name, code, output = dashboard_refresh.run_step(
                "每日市场情报",
                ["daily_market_intel.py"],
            )

        self.assertEqual(name, "每日市场情报")
        self.assertEqual(code, 124)
        self.assertIn("超时", output)

    def test_logout_has_a_hard_timeout(self):
        with (
            patch.object(market_update.bs, "logout"),
            patch.object(market_update.signal, "signal"),
            patch.object(market_update.signal, "alarm") as alarm,
        ):
            market_update.logout_baostock()

        alarm.assert_any_call(10)
        alarm.assert_called_with(0)

    def test_retry_and_login_limits_keep_one_symbol_bounded(self):
        self.assertLessEqual(market_update.MAX_FETCH_ATTEMPTS, 2)
        self.assertLessEqual(market_update.LOGIN_TIMEOUT_SECONDS, 30)


if __name__ == "__main__":
    unittest.main()
