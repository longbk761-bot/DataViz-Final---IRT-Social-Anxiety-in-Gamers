"""Run every notebook in order (01 -> 07) and save the outputs inside the notebooks.

Usage (Windows PowerShell / macOS / Linux), from the project folder:
    python run_all.py
Takes about 1-2 minutes. Stops with an error if any notebook fails or if
notebook 07 finds a number that does not match the report/slides.
"""
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB_DIR = Path(__file__).resolve().parent / "notebooks"
for path in sorted(NB_DIR.glob("0*.ipynb")):
    t0 = time.time()
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=1200, kernel_name="python3",
                   resources={"metadata": {"path": str(NB_DIR)}}).execute()
    nbformat.write(nb, path)
    print(f"{path.name:<38} done in {time.time() - t0:4.0f} s")
print("All notebooks ran. See notebooks/07_check_against_report.ipynb for the match table.")
