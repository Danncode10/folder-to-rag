"""Run the real notebook cells outside Colab: Colab parts stubbed, tiny real models.

Slow and needs internet, so pytest doesn't collect it: python tests/run_notebook.py
"""
import os
import re
import sys
import tempfile
import types
from pathlib import Path

import nbformat

root = Path(tempfile.mkdtemp())
os.chdir(root)
sys.path.insert(0, str(root))
nb = nbformat.read(Path(__file__).parents[1] / "notebook/folder_to_rag.ipynb", 4)
cells = {c.id: c.source.replace("/content/drive", str(root / "drive")) for c in nb.cells}

prompts = []
google, colab = types.ModuleType("google"), types.ModuleType("google.colab")
google.__path__ = []
google.colab = colab
colab.drive = types.SimpleNamespace(mount=lambda p: None)
colab.runtime = types.SimpleNamespace(unassign=lambda: print("(runtime released)"))
colab.ai = types.SimpleNamespace(
    list_models=lambda: ["google/gemini-x-flash", "google/gemini-x-flash-lite"],
    generate_text=lambda p, model_name: prompts.append((model_name, p)) or "stub answer [1]")
sys.modules.update({"google": google, "google.colab": colab})
display = types.ModuleType("IPython.display")
display.Markdown, display.display = str, print
sys.modules.update({"IPython": types.ModuleType("IPython"), "IPython.display": display})

setup = re.sub(r"^(subprocess\.run|%pip).*$", "pass", cells["setup"], flags=re.M)
scope = {}
exec(setup, scope)
import folder_rag  # noqa: E402  (written by the setup cell)

folder_rag.EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
folder_rag.RERANK_MODEL = "cross-encoder/ms-marco-TinyBERT-L2-v2"
import importlib  # noqa: E402

importlib.reload = lambda m: m  # keep the small models
real_init = folder_rag.Embedder.__init__


def init(self, models_dir=None):
    real_init(self, models_dir)
    self.model.max_seq_length = 256
    self.model.prompts["query"] = ""  # Qwen ships this prompt; MiniLM doesn't


folder_rag.Embedder.__init__ = init

inputs = root / "drive/MyDrive/Colab/folder-to-rag/inputs"
(inputs / "misc").mkdir()
(inputs / "misc/lease.txt").write_text("The tenant pays 12,000 pesos on the 5th of each month.")
(inputs / "recipe.md").write_text("# Adobo\n\nSimmer the chicken in vinegar and soy sauce.")
(inputs / "bad.pdf").write_bytes(b"nope")
exec(cells["build"], scope)
exec(cells["ask"].replace("What are these files about?", "How much is the rent?"), scope)
assert scope["hits"][0].path == "misc/lease.txt"
assert prompts[0][0] == "google/gemini-x-flash" and "12,000 pesos" in prompts[0][1]
exec(cells["build"], scope)  # second run: only the failed file is retried
exec(cells["stop"], scope)
assert len(list((inputs.parent / "outputs").glob("*_main-index.db"))) == 1
print((inputs.parent / "logs/README.md").read_text())
print("NOTEBOOK OK")
