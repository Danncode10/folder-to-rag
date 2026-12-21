"""Build notebook/folder_to_rag.ipynb with src/folder_rag.py embedded.

The notebook is self-contained, so Colab needs only this one file.
Run after every change to the module: python build_notebook.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).parent
MODULE = (ROOT / "src/folder_rag.py").read_text()
assert "'''" not in MODULE, "the module is embedded in a ''' string"
REQS = " ".join(f'"{r}"' for r in (ROOT / "requirements.txt").read_text().split())

INTRO = """# Folder to RAG

Put messy files in one Google Drive folder, run the cells, ask questions.

1. **Runtime → Change runtime type → T4 GPU**
2. Drop your files into `My Drive/Colab/folder-to-rag/inputs/` (subfolders and zips are fine)
3. Run cells 1 and 2, then ask in cell 3

If Colab disconnects, run cells 1 and 2 again: finished files are skipped. Do the same after adding files.
"""

SETUP = f'''#@title 1. Set up (about 3-5 minutes the first time)
INDEX_NAME = "main"  #@param {{type:"string"}}
OCR_LANGUAGES = "eng+fil"  #@param {{type:"string"}}
import subprocess, time
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
STARTED = time.time()

ROOT = Path("/content/drive/MyDrive/Colab/folder-to-rag")
for d in ("models", "inputs", "outputs", "notebooks", "logs"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)

packs = [f"tesseract-ocr-{{l.replace('_', '-')}}" for l in OCR_LANGUAGES.split("+")]
subprocess.run(["apt-get", "update", "-qq"], check=True, capture_output=True)
subprocess.run(["apt-get", "install", "-y", "-qq", "tesseract-ocr", "ffmpeg", *packs], check=True, capture_output=True)
%pip install -q {REQS}

import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print("GPU:", GPU or "NONE. Choose Runtime > Change runtime type > T4 GPU, or this will be very slow.")
print("Put your files in:", ROOT / "inputs")

# The program itself (src/folder_rag.py in the repo)
''' + f"Path('folder_rag.py').write_text(r\'\'\'{MODULE}\'\'\')\n"

BUILD = '''#@title 2. Build or update the index
FOLDER = "/content/drive/MyDrive/Colab/folder-to-rag/inputs"  #@param {type:"string"}
import datetime, importlib
import folder_rag
importlib.reload(folder_rag)

existing = sorted((ROOT / "outputs").glob(f"????-??-??_{INDEX_NAME}-index.db"))
DB = existing[-1] if existing else ROOT / "outputs" / f"{datetime.date.today()}_{INDEX_NAME}-index.db"
rag = folder_rag.FolderRAG(DB, models_dir=ROOT / "models", ocr_langs=OCR_LANGUAGES,
                           embedder=getattr(globals().get("rag"), "_embedder", None),
                           reranker=getattr(globals().get("rag"), "_reranker", None))
result = rag.build(FOLDER)

print("\\nResult:", result)
problems = rag.problems()
if problems:
    print(f"\\n{len(problems)} files are not fully searchable:")
    for status, path, note in problems:
        print(f"  {status:12} {path}  ({note})")
minutes = (time.time() - STARTED) / 60
units = f"about {minutes / 60 * 1.8:.1f}" if GPU and "T4" in GPU else "see Runtime > View resources"
with open(ROOT / "logs" / "README.md", "a") as f:
    f.write(f"## {datetime.datetime.now():%Y-%m-%d %H:%M}\\n- Indexed: {FOLDER}\\n- Result: {result}\\n"
            f"- Runtime: {GPU or 'CPU'}, {minutes:.0f} min, compute units (estimate): {units}\\n"
            f"- Index: {DB}\\n\\n")
print("\\nIndex saved to:", DB)
print("Compute units so far (estimate):", units)'''

ASK = '''#@title 3. Ask your files
QUESTION = "What are these files about?"  #@param {type:"string"}
MODEL = ""  #@param {type:"string"}
from IPython.display import Markdown, display

def gemini(prompt):
    """Colab's built-in Gemini: no API key needed."""
    from google.colab import ai
    name = MODEL
    if not name:
        flash = [m for m in ai.list_models() if "gemini" in m and "flash" in m and "lite" not in m]
        name = sorted(flash)[-1] if flash else ""
    return ai.generate_text(prompt, **({"model_name": name} if name else {}))

hits = rag.search(QUESTION)
try:
    display(Markdown(gemini(folder_rag.make_prompt(QUESTION, hits))))
except Exception as e:
    print(f"Gemini did not answer ({type(e).__name__}: {e}). The best passages are below.")
print("\\nSources")
for i, h in enumerate(hits, 1):
    print(f"[{i}] {h.path}  {h.where}\\n    {' '.join(h.text.split())[:220]}")'''

STOP = '''#@title 4. Finished? Run this to stop using compute units
rag.save()
print("Index is safe at:", DB)
from google.colab import runtime
runtime.unassign()'''

nb = nbf.v4.new_notebook()
nb.metadata = {
    "accelerator": "GPU",
    "colab": {"name": "folder_to_rag.ipynb", "gpuType": "T4", "provenance": []},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
}
nb.cells = [
    nbf.v4.new_markdown_cell(INTRO),
    nbf.v4.new_code_cell(SETUP),
    nbf.v4.new_code_cell(BUILD),
    nbf.v4.new_code_cell(ASK),
    nbf.v4.new_code_cell(STOP),
]
for i, (cell, name) in enumerate(zip(nb.cells, ("intro", "setup", "build", "ask", "stop"))):
    cell["id"] = name
    if cell.cell_type == "code":
        cell.metadata["cellView"] = "form"
out = ROOT / "notebook/folder_to_rag.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.validate(nb)
nbf.write(nb, out)
print(out)
