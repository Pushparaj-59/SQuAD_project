"""Gets the model ready on this computer by running notebooks/Export_local.ipynb.

Needed once. Skipped if the model folder is already filled, for example from Colab's qa_export.zip.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
NOTEBOOK = ROOT / "notebooks" / "Export_local.ipynb"


def ensure_model():
    if (ROOT / "model" / "app_config.json").exists():
        return
    import asyncio

    import nbformat
    from nbclient import NotebookClient

    if sys.platform == "win32":  # the Jupyter client needs this event loop on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    print("First run: downloading the model (about 500 MB) and exporting it.")
    print("This can take 5 to 15 minutes. Leave this window open.", flush=True)
    nb = nbformat.read(NOTEBOOK, as_version=4)
    try:
        NotebookClient(nb, timeout=None, kernel_name="python3",
                       resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    finally:
        nbformat.write(nb, NOTEBOOK)  # keeps the printed outputs, or the error
    print("Model ready.\n", flush=True)


if __name__ == "__main__":
    ensure_model()
