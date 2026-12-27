"""Verify the portable demo and notebook are consistent with local source."""
import ast
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core
from demo import run_demo


class PortfolioTests(unittest.TestCase):
    def test_synthetic_demo_counts_and_csv(self):
        original = core.DATA
        totals, rows = run_demo()
        self.assertEqual(core.DATA, original)
        self.assertEqual(totals, {"Pieza A": 1, "Pieza B": 1})
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["ID seguimiento"] for row in rows}, {"1", "2"})
        self.assertTrue(all(row["Fecha y hora"] for row in rows))

    def test_notebook_modules_match_and_no_outputs(self):
        notebook = json.loads((ROOT / "Vision_Training_Colab.ipynb").read_text(encoding="utf-8"))
        modules = {}
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            self.assertEqual(cell.get("outputs"), [])
            self.assertIsNone(cell.get("execution_count"))
            tree = ast.parse("".join(cell["source"]))
            for stmt in tree.body:
                if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                    continue
                call = stmt.value
                if not isinstance(call.func, ast.Attribute) or call.func.attr != "write_text":
                    continue
                target = call.func.value
                if isinstance(target, ast.BinOp) and isinstance(target.right, ast.Constant):
                    filename = target.right.value
                    if isinstance(filename, str) and filename.endswith(".py"):
                        modules[filename] = ast.literal_eval(call.args[0])
        self.assertEqual(set(modules), {"training_engine.py", "cloud_format.py", "cloud_runner.py"})
        for filename, embedded_contents in modules.items():
            self.assertEqual(embedded_contents, (ROOT / filename).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
