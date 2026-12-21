# Folder to RAG

- Commit automatically: after each finished change, once `pytest -q` passes, commit it (Conventional Commits) and push `main`. No need to ask.
- This repo is public. Never commit indexed files, `.db` indexes, notebook outputs or private details.
- `notebook/folder_to_rag.ipynb` is generated. Edit `src/folder_rag.py` or `build_notebook.py`, run `python build_notebook.py`, and commit both.
- After changing the notebook, also run `python tests/run_notebook.py`.
