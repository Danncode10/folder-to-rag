# Folder to RAG

Drop a big folder of messy files into Google Drive, run a Colab notebook, and ask questions about them. Answers cite the file and page they came from.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Danncode10/folder-to-rag/blob/main/notebook/folder_to_rag.ipynb)

## Use it

1. Click **Open in Colab** above.
2. **Runtime → Change runtime type → T4 GPU**.
3. Put your files in `My Drive/Colab/folder-to-rag/inputs/`.
4. Run cells 1 and 2, then ask in cell 3. Run cell 4 when finished, so Colab stops using compute units.

Added, changed or deleted files? Run cells 1 and 2 again. Only the differences are processed.

## What it reads

| Files | How |
|---|---|
| PDF | Text layer; scanned pages are OCRed |
| Word, PowerPoint, Excel, CSV, HTML, EPUB, Outlook `.msg`, notebooks | MarkItDown |
| Old Office and OpenDocument (`.doc`, `.ppt`, `.rtf`, `.odt`...) | Converted with LibreOffice |
| Photos and scans, including HEIC | OCR (English + Filipino by default) |
| Audio and video | Transcribed with Whisper, with timestamps |
| Text, Markdown, code, JSON, and similar | Read directly |
| Zip, tar, `.eml` | Opened, and every file inside is read |

Not read: Google Docs shortcuts (download them as `.docx` first), RAR/7z, password-protected files, and the visual content of photos (only text in them). Cell 2 lists every file it couldn't read and why. Hidden files such as `.env`, and `node_modules`, are skipped without being listed.

## Privacy

Files, index and models stay in your Google Drive and Colab. When you ask a question, the question and the 8 best passages go to Gemini through Colab.

## Develop

```sh
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements-dev.txt
.venv/bin/pytest -q               # fast tests, fake models
python build_notebook.py          # after changing src/folder_rag.py
.venv/bin/python tests/run_notebook.py   # runs the notebook cells with small models
```

The design and the research behind it: [docs/research.md](docs/research.md).
