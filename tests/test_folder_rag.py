import io
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import folder_rag as fr  # noqa: E402


class FakeEmbedder:
    """Bag-of-words hashing: enough to exercise the pipeline without a model."""
    calls = 0

    def _v(self, text):
        import re
        import zlib
        v = np.zeros(256, dtype=np.float32)
        for w in re.findall(r"\w+", text.lower()):
            v[zlib.crc32(w.encode()) % 256] += 1
        return v / (np.linalg.norm(v) or 1)

    def docs(self, texts):
        self.calls += len(texts)
        return np.stack([self._v(t) for t in texts])

    query = _v


class FakeReranker:
    def scores(self, query, texts):
        q = set(query.lower().split())
        return [len(q & set(t.lower().split())) for t in texts]


@pytest.fixture
def folder(tmp_path):
    f = tmp_path / "in"
    (f / "sub").mkdir(parents=True)
    (f / "notes.txt").write_text("The warehouse door code is changed every Friday.")
    (f / "sub" / "latin.txt").write_bytes("El niño comió en el café mañana por la mañana.".encode("cp1252"))
    return f


def rag(tmp_path, name="i.db"):
    return fr.FolderRAG(tmp_path / name, embedder=FakeEmbedder(), reranker=FakeReranker())


def status(r):
    return dict(r.con.execute("SELECT path, status FROM files"))


def test_search_finds_the_right_file(tmp_path, folder):
    r = rag(tmp_path)
    r.build(folder)
    assert r.search("warehouse door code")[0].path == "notes.txt"
    r.search('odd "quotes" AND (syntax*')  # must not break the keyword query


def test_second_run_only_does_new_work_and_survives_restart(tmp_path, folder):
    rag(tmp_path).build(folder)
    (folder / "new.md").write_text("# Refunds\n\nRefunds take five days.")
    r = rag(tmp_path)
    r.build(folder)
    assert r.embedder.calls == 1
    assert r.search("refunds take five days")[0].where == "Refunds"


def test_changed_and_deleted_files_leave_the_index(tmp_path, folder):
    r = rag(tmp_path)
    r.build(folder)
    (folder / "notes.txt").write_text("Completely different words now, and longer than before, honestly.")
    (folder / "sub" / "latin.txt").unlink()
    r.build(folder)
    assert set(status(r)) == {"notes.txt"}
    assert r.con.execute("SELECT count(*) FROM fts").fetchone()[0] == 1


def test_duplicate_is_promoted_when_the_original_goes(tmp_path, folder):
    shutil.copy(folder / "notes.txt", folder / "sub" / "copy.txt")
    r = rag(tmp_path)
    r.build(folder)
    assert status(r)["sub/copy.txt"] == "duplicate"
    (folder / "notes.txt").unlink()
    r.build(folder)
    assert status(r)["sub/copy.txt"] == "ok"
    assert r.search("warehouse door code")[0].path == "sub/copy.txt"


def test_zip_nested_and_hostile_names(tmp_path, folder):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("deep.txt", "The generator serial number is ZX-4471.")
    with zipfile.ZipFile(folder / "a.zip", "w") as z:
        z.writestr("../../escape.txt", "zebra outside")
        z.writestr("inner.zip", inner.getvalue())
    r = rag(tmp_path)
    r.build(folder)
    assert r.search("generator serial number ZX-4471")[0].path == "a.zip/inner.zip/deep.txt"
    assert not (tmp_path / "escape.txt").exists()


def test_email_with_attachment(tmp_path, folder):
    from email.message import EmailMessage
    m = EmailMessage()
    m["Subject"], m["From"] = "Quote", "a@example.com"
    m.set_content("Please see the attached roofing quote.")
    m.add_attachment(b"Roof total: 48,000 pesos", maintype="text", subtype="plain", filename="q.txt")
    (folder / "mail.eml").write_bytes(m.as_bytes())
    r = rag(tmp_path)
    r.build(folder)
    assert r.search("roof total pesos")[0].path == "mail.eml/q.txt"


def test_bad_files_are_reported_and_do_not_stop_the_run(tmp_path, folder):
    (folder / "broken.pdf").write_bytes(b"not a pdf")
    (folder / "app.bin").write_bytes(b"\0\1\2" * 50)
    (folder / "plan.gdoc").write_text("{}")
    (folder / "blank.txt").write_text("")
    (folder / ".env").write_text("SECRET=1")
    (folder / "~$lock.docx").write_text("x")
    r = rag(tmp_path)
    r.build(folder)
    s = status(r)
    assert s["broken.pdf"] == "error" and s["app.bin"] == "unsupported"
    assert s["plan.gdoc"] == "unsupported" and s["blank.txt"] == "empty"
    assert ".env" not in s and "~$lock.docx" not in s
    assert s["notes.txt"] == "ok"
    assert len(r.problems()) == 4


def test_office_files(tmp_path, folder):
    import docx
    import openpyxl
    import pptx
    d = docx.Document()
    d.add_heading("Leave policy", 1)
    d.add_paragraph("Staff get fifteen vacation days.")
    d.save(folder / "hr.docx")
    p = pptx.Presentation()
    for t in ("Intro", "Quarterly revenue doubled"):
        p.slides.add_slide(p.slide_layouts[5]).shapes.title.text = t
    p.save(folder / "deck.pptx")
    wb = openpyxl.Workbook()
    wb.active.append(["item", "price"])
    for i in range(400):
        wb.active.append([f"part{i}", i * 3])
    wb.save(folder / "parts.xlsx")
    r = rag(tmp_path)
    r.build(folder)
    assert r.search("vacation days")[0].path == "hr.docx"
    assert r.search("quarterly revenue doubled")[0].where.startswith("slide 2")
    rows = [t for (t,) in r.con.execute(
        "SELECT text FROM chunks c JOIN files f ON f.id=c.file_id WHERE f.path='parts.xlsx'")]
    assert len(rows) > 2 and all("price" in t for t in rows)


@pytest.mark.skipif(not shutil.which("tesseract"), reason="needs tesseract")
def test_scanned_pdf_and_image_are_ocred(tmp_path, folder):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (1240, 700), "white")
    ImageDraw.Draw(im).text((80, 100), "Invoice total 9250 for Santos Hardware", fill="black",
                            font=ImageFont.load_default(48))
    im.save(folder / "scan.pdf", resolution=150)
    im.save(folder / "photo.png")
    r = rag(tmp_path)
    r.build(folder)
    hits = {h.path: h.where for h in r.search("invoice total santos hardware")[:2]}
    assert hits == {"scan.pdf": "page 1", "photo.png": "image"}


def test_chunks_respect_the_limit_and_lose_nothing():
    words = [f"w{i}" for i in range(5000)]
    chunks = [t for _, t in fr.chunk([fr.Section("", " ".join(words))])]
    assert max(map(len, chunks)) <= fr.CHUNK_CHARS
    joined = " ".join(chunks)
    assert all(w in joined for w in ("w0", "w2500", "w4999"))


def test_index_refuses_a_different_folder(tmp_path, folder):
    r = rag(tmp_path)
    r.build(folder)
    with pytest.raises(RuntimeError, match="belongs to"):
        r.build(tmp_path)
