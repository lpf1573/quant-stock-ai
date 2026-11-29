import os
import pathlib
import sys
import tempfile
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest


class AppWinrateDiagnosticsTests(unittest.TestCase):
    def _write_signal_fixture(self, output_dir):
        signal = pd.DataFrame(
            [
                {
                    "symbol": "688001",
                    "stock_name": "测试股份",
                    "industry": "测试行业",
                    "board": "科创板",
                    "themes": "测试题材",
                    "date": "2026-07-16",
                    "close": 10.0,
                    "pct_change": 1.2,
                    "rainbow_score": 80,
                    "main_force_score": 70,
                    "pred_label": 1,
                    "prob_up": 0.65,
                    "prob_down": 0.2,
                    "model_score": 72,
                    "turnover": 5,
                    "volume_ratio_v3": 1.1,
                    "pct_5d": 3,
                    "pct_10d": 5,
                    "pct_20d": 8,
                    "yaogu_v3_score": 75,
                    "yaogu_v3_level": "观察",
                    "yaogu_v3_action": "观察",
                }
            ]
        )
        signal.to_csv(output_dir / "latest_stock_signals.csv", index=False)
        signal.to_csv(output_dir / "yaogu_model_v3_signals.csv", index=False)

    def test_candidate_diagnostics_render_with_empty_review_history(self):
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        app_path = repo_root / "app.py"
        sys.path.insert(0, str(repo_root))

        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir)
            output_dir = data_dir / "output"
            history_dir = data_dir / "history"
            output_dir.mkdir(parents=True)
            history_dir.mkdir(parents=True)

            self._write_signal_fixture(output_dir)

            old_data_dir = os.environ.get("STOCKENV_DATA_DIR")
            os.environ["STOCKENV_DATA_DIR"] = str(data_dir)
            try:
                app = AppTest.from_file(str(app_path), default_timeout=30)
                app.session_state["current_page_key"] = "review"
                app.run()
                app.radio[1].set_value("🧠 胜率学习").run(timeout=30)
            finally:
                if old_data_dir is None:
                    os.environ.pop("STOCKENV_DATA_DIR", None)
                else:
                    os.environ["STOCKENV_DATA_DIR"] = old_data_dir

            headings = [item.value for item in app.markdown]
            infos = [item.value for item in app.info]
            self.assertIn("#### 当前候选优化对比", headings)
            self.assertIn("暂无可学习的复盘样本。先在“存档复盘”里完成至少一次有效复盘。", infos)
            self.assertEqual(len(app.exception), 0)
            self.assertGreaterEqual(len(app.dataframe), 1)

            diagnostics = app.dataframe[0].value
            self.assertIn("688001 测试股份", diagnostics["股票"].tolist())
            self.assertIn("胜率等级", diagnostics.columns)
            self.assertIn("胜率规则原因", diagnostics.columns)

    def test_learning_rules_render_when_calibration_toggle_is_disabled(self):
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        app_path = repo_root / "app.py"
        sys.path.insert(0, str(repo_root))

        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir)
            output_dir = data_dir / "output"
            history_dir = data_dir / "history"
            output_dir.mkdir(parents=True)
            history_dir.mkdir(parents=True)
            self._write_signal_fixture(output_dir)

            review = pd.DataFrame(
                [
                    {
                        "symbol": f"{i:06d}",
                        "prediction_date": "2026-07-14",
                        "next_return_pct": 1.0,
                        "hit": True,
                        "执行等级": "可交易",
                    }
                    for i in range(10)
                ]
            )
            review.to_csv(history_dir / "prediction_review.csv", index=False)

            old_data_dir = os.environ.get("STOCKENV_DATA_DIR")
            os.environ["STOCKENV_DATA_DIR"] = str(data_dir)
            try:
                app = AppTest.from_file(str(app_path), default_timeout=30)
                app.session_state["current_page_key"] = "review"
                app.run()
                app.checkbox[9].set_value(False).run(timeout=30)
                app.radio[1].set_value("🧠 胜率学习").run(timeout=30)
            finally:
                if old_data_dir is None:
                    os.environ.pop("STOCKENV_DATA_DIR", None)
                else:
                    os.environ["STOCKENV_DATA_DIR"] = old_data_dir

            headings = [item.value for item in app.markdown]
            self.assertEqual(len(app.exception), 0)
            self.assertIn("#### 高胜率规则", headings)


if __name__ == "__main__":
    unittest.main()
