"""Execute every notebook cell and preserve the real outputs."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("JUPYTER_PATH", str(ROOT / ".venv/share/jupyter"))
os.environ.setdefault("JUPYTER_RUNTIME_DIR", "/tmp/paii-jupyter-runtime")
os.environ.setdefault("IPYTHONDIR", "/tmp/paii-ipython")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/paii-matplotlib")
os.environ.setdefault("NLTK_DATA", str(ROOT / "data/nltk_data"))
import nbformat
from nbclient import NotebookClient

path = ROOT / "Assignment_2_Solution.ipynb"
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(notebook, timeout=600, kernel_name="paii", resources={"metadata": {"path": str(ROOT)}})
client.execute()
nbformat.write(notebook, path)
print("Executed every notebook cell:", path)
