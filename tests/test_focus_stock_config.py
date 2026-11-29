import ast
import pathlib
import unittest


class FocusStockConfigTests(unittest.TestCase):
    def test_tuopu_group_is_in_focus_stocks(self):
        app_path = pathlib.Path(__file__).resolve().parents[1] / "app.py"
        tree = ast.parse(app_path.read_text(encoding="utf-8"))

        focus_stocks = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "FOCUS_STOCKS":
                        focus_stocks = ast.literal_eval(node.value)
                        break

        self.assertIsNotNone(focus_stocks)
        self.assertIn(
            {"symbol": "601689", "name": "拓普集团", "baostock_code": "sh.601689", "theme": "汽车零部件"},
            focus_stocks,
        )


if __name__ == "__main__":
    unittest.main()
