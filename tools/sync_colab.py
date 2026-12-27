"""Regenerate the notebook's bundled modules from the canonical source."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
notebook_path = root / "Vision_Training_Colab.ipynb"
notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
modules = ("training_engine.py", "cloud_format.py", "cloud_runner.py")
for module in modules:
    prefix = f"(code_dir / '{module}').write_text("
    replacement = prefix + repr((root / module).read_text(encoding="utf-8")) + ", encoding='utf-8')\n"
    hits = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for i, line in enumerate(cell["source"]):
            if line.startswith(prefix):
                cell["source"][i] = replacement
                hits += 1
        cell["outputs"] = []
        cell["execution_count"] = None
    if hits != 1:
        raise ValueError(f"Expected one embedded module {module}, found {hits}")
notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
