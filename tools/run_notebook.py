"""Execute notebooks in place and drop stderr output (Spark/JVM log noise, local paths).

    .venv/bin/python tools/run_notebook.py notebooks/objective1_best_sellers_and_peaks.ipynb [more.ipynb ...]

Fails (non-zero exit) if any cell raises.
"""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def run(path: Path, timeout: int = 1800) -> None:
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = [o for o in cell.outputs
                            if not (o.output_type == "stream" and o.name == "stderr")]
    nbformat.write(nb, path)
    print(f"ok  {path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for arg in sys.argv[1:]:
        run(Path(arg).resolve())
