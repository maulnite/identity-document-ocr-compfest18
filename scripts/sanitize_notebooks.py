#!/usr/bin/env python3
"""Remove outputs, attachments and metadata from public notebooks before committing."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text())
        notebook["metadata"] = {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        }
        for cell in notebook["cells"]:
            cell["metadata"] = {}
            cell.pop("attachments", None)
            if cell["cell_type"] == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
        print(f"Cleaned: {path.name}")


if __name__ == "__main__":
    main()
