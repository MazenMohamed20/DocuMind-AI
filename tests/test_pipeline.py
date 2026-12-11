import pytest
from fastapi.testclient import TestClient

from documind.core.config import Settings
from documind.main import app
from documind.rag.pipeline import RagPipeline, build_pipeline

POLICY = """
Acme Cloud Services - Support Policy

1. Support hours
Standard support runs from 09:00 to 18:00 Cairo time, Sunday to Thursday.
Critical incidents are handled around the clock, every day of the year.

2. Response targets
A critical incident is acknowledged within 15 minutes and updated every hour.
A high priority ticket is acknowledged within 4 working hours.
A normal ticket is acknowledged within 2 working days.

3. Credits
If monthly uptime drops below 99.9 percent, the customer receives a service
credit of 10 percent of that month's fee. Below 99.0 percent the credit is 25 percent.

4. Cancellation
Either party may end the agreement with 30 days written notice. Prepaid fees for
the remaining period are refunded within 14 days of the end date.

5. Data retention
Uploaded documents are deleted 90 days after the account is closed.
"""


def make_pipeline(tmp_path):
    config = Settings(DATA_DIR=tmp_path, CHUNK_SIZE=400, CHUNK_OVERLAP=80)
    return build_pipeline(config)


def test_ingest_creates_chunks(tmp_path):
    pipeline = make_pipeline(tmp_path)
    result = pipeline.ingest("policy.txt", POLICY.encode(), "text/plain")
    assert result["document"]["chunk_count"] > 1
    assert result["document"]["filename"] == "policy.txt"
    assert pipeline.store.chunk_count() == result["document"]["chunk_count"]


def test_answer_comes_from_the_document_with_a_source(tmp_path):
    pipeline = make_pipeline(tmp_path)
    pipeline.ingest("policy.txt", POLICY.encode(), "text/plain")

    answer = pipeline.ask("How much credit do I get if uptime drops below 99.0 percent?")

    assert answer.found
    assert "25" in answer.answer
    assert "[1]" in answer.answer
    assert answer.sources[0].document == "policy.txt"
    assert answer.sources[0].score > 0


def test_answer_mentions_the_notice_period(tmp_path):
    pipeline = make_pipeline(tmp_path)
    pipeline.ingest("policy.txt", POLICY.encode(), "text/plain")

    answer = pipeline.ask("How much notice do I need to cancel?")

    assert answer.found
    assert "30 days" in answer.answer


def test_unrelated_question_is_refused(tmp_path):
    pipeline = make_pipeline(tmp_path)
    pipeline.ingest("policy.txt", POLICY.encode(), "text/plain")

    answer = pipeline.ask("What is the recipe for chocolate cake?")

    assert not answer.found
    assert answer.sources == []


def test_unsupported_file_is_rejected(tmp_path):
    pipeline = make_pipeline(tmp_path)
    with pytest.raises(ValueError):
        pipeline.ingest("archive.zip", b"PK\x03\x04", "application/zip")


def test_delete_removes_the_document(tmp_path):
    pipeline = make_pipeline(tmp_path)
    document_id = pipeline.ingest("policy.txt", POLICY.encode(), "text/plain")["document"]["id"]
    assert pipeline.store.delete_document(document_id)
    assert pipeline.store.chunk_count() == 0
    assert not pipeline.ask("How much notice do I need to cancel?").found


def test_index_survives_a_restart(tmp_path):
    first = make_pipeline(tmp_path)
    first.ingest("policy.txt", POLICY.encode(), "text/plain")
    second = make_pipeline(tmp_path)
    assert second.store.chunk_count() > 0
    assert second.ask("What is the cancellation notice period?").found


def test_api_upload_then_query(tmp_path):
    pipeline = make_pipeline(tmp_path)
    app.state.pipeline = pipeline
    client = TestClient(app)

    upload = client.post(
        "/api/v1/documents",
        files={"file": ("policy.txt", POLICY.encode(), "text/plain")},
    )
    assert upload.status_code == 201, upload.text

    listing = client.get("/api/v1/documents").json()
    assert listing["count"] == 1

    response = client.post("/api/v1/query", json={"question": "When are documents deleted?"})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["found"] is True
    assert "90 days" in payload["answer"]
    assert payload["sources"][0]["document"] == "policy.txt"

    deleted = client.delete("/api/v1/documents/" + listing["documents"][0]["id"])
    assert deleted.status_code == 200


def test_docx_is_parsed(tmp_path):
    import docx

    path = tmp_path / "memo.docx"
    document = docx.Document()
    document.add_heading("Meridian memo", 0)
    document.add_paragraph("Severity 1 incidents are answered within 30 minutes.")
    document.save(path)

    pipeline = make_pipeline(tmp_path)
    result = pipeline.ingest("memo.docx", path.read_bytes(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    assert result["document"]["chunk_count"] >= 1
    answer = pipeline.ask("How fast are severity 1 incidents answered?")
    assert answer.found
    assert "30 minutes" in answer.answer


# --------------------------------------------------------------------- OCR


def scanned_pdf_bytes(lines: list[str], dpi: int = 200) -> bytes:
    """A PDF that is only a picture of text: exactly what a scanner produces."""
    import pymupdf

    source = pymupdf.open()
    page = source.new_page(width=595, height=842)
    y = 90
    for line in lines:
        page.insert_text((70, y), line, fontsize=14)
        y += 24
    pixmap = page.get_pixmap(dpi=dpi)
    scanned = pymupdf.open()
    target = scanned.new_page(width=595, height=842)
    target.insert_image(target.rect, stream=pixmap.tobytes("jpg"))
    data = scanned.tobytes()
    source.close()
    scanned.close()
    return data


SCAN_LINES = [
    "Northwind Employee Handbook",
    "4. Cancellation",
    "Either party may end the agreement with 30 days written notice.",
    "Prepaid fees for the remaining period are refunded within 14 days.",
    "5. Data retention",
    "Uploaded documents are deleted 90 days after the account is closed.",
]


def test_scanned_pdf_is_read_with_ocr(tmp_path):
    pytest.importorskip("pymupdf")
    pytest.importorskip("rapidocr_onnxruntime")

    pipeline = make_pipeline(tmp_path)
    result = pipeline.ingest("scan.pdf", scanned_pdf_bytes(SCAN_LINES), "application/pdf")

    assert result["document"]["ocr_pages"] == 1
    assert result["document"]["chunk_count"] >= 1

    answer = pipeline.ask("When are uploaded documents deleted?")
    assert answer.found
    assert "90 days" in answer.answer
    assert answer.sources[0].document == "scan.pdf"
    assert answer.sources[0].page == 1


def test_image_is_read_with_ocr(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    pytest.importorskip("rapidocr_onnxruntime")

    page = pymupdf.open().new_page(width=595, height=842)
    page.insert_text((70, 100), "Meridian memo", fontsize=16)
    page.insert_text((70, 140), "Severity 1 incidents are answered within 30 minutes.", fontsize=14)
    image = page.get_pixmap(dpi=200).tobytes("png")

    pipeline = make_pipeline(tmp_path)
    result = pipeline.ingest("memo.png", image, "image/png")

    assert result["document"]["ocr_pages"] == 1
    answer = pipeline.ask("How fast are severity 1 incidents answered?")
    assert answer.found
    assert "30 minutes" in answer.answer


def test_scan_without_ocr_says_how_to_fix_it(tmp_path, monkeypatch):
    from documind.documents import ocr as ocr_backend

    monkeypatch.setattr(
        ocr_backend, "status", lambda: (False, "OCR is not installed on this server.")
    )
    pipeline = make_pipeline(tmp_path)
    with pytest.raises(ValueError) as error:
        pipeline.ingest("scan.pdf", scanned_pdf_bytes(SCAN_LINES), "application/pdf")
    assert "scan" in str(error.value).lower()
    assert "OCR" in str(error.value)


def test_partly_scanned_pdf_keeps_the_pages_it_can_read(tmp_path, monkeypatch):
    """A digital page must not be lost because the next page is a scan."""
    pymupdf = pytest.importorskip("pymupdf")
    from documind.documents import ocr as ocr_backend

    monkeypatch.setattr(
        ocr_backend, "status", lambda: (False, "OCR is not installed on this server.")
    )

    document = pymupdf.open()
    digital = document.new_page(width=595, height=842)
    digital.insert_text((70, 100), "The support hotline is +20 100 000 0000.", fontsize=14)
    scan = pymupdf.open(stream=scanned_pdf_bytes(SCAN_LINES), filetype="pdf")
    document.insert_pdf(scan)
    data = document.tobytes()

    pipeline = make_pipeline(tmp_path)
    result = pipeline.ingest("mixed.pdf", data, "application/pdf")

    assert result["document"]["page_count"] == 1  # only the page with text survives
    assert pipeline.ask("What is the support hotline?").found


# --------------------------------------------------------- incremental index


def stored_vectors(pipeline, document_id):
    rows = pipeline.store._connection.execute(
        "SELECT id, vector FROM chunks WHERE document_id = ? ORDER BY ordinal",
        (document_id,),
    ).fetchall()
    return [(row["id"], bytes(row["vector"])) for row in rows]


def test_adding_a_document_leaves_existing_vectors_untouched(tmp_path):
    pipeline = make_pipeline(tmp_path)
    first = pipeline.ingest("policy.txt", POLICY.encode(), "text/plain")["document"]["id"]
    before = stored_vectors(pipeline, first)
    assert before

    second = pipeline.ingest(
        "memo.txt",
        b"Meridian Ltd invoice 4471. The delivery window is 09:00 to 12:00 on weekdays.",
        "text/plain",
    )["document"]["id"]

    assert stored_vectors(pipeline, first) == before  # nothing re-encoded
    assert pipeline.store.chunk_count() == len(before) + len(stored_vectors(pipeline, second))
    # and the older document is still searchable after the corpus changed
    assert pipeline.ask("How much notice do I need to cancel?").found


def test_deleting_a_document_leaves_the_rest_searchable(tmp_path):
    pipeline = make_pipeline(tmp_path)
    first = pipeline.ingest("policy.txt", POLICY.encode(), "text/plain")["document"]["id"]
    pipeline.ingest("memo.txt", b"The delivery window is 09:00 to 12:00 on weekdays.", "text/plain")

    assert pipeline.store.delete_document(first)
    assert pipeline.store.chunk_count() > 0
    assert not pipeline.ask("How much notice do I need to cancel?").found
    assert pipeline.ask("What is the delivery window?").found


def test_index_stats_and_rebuild(tmp_path):
    pipeline = make_pipeline(tmp_path)
    pipeline.ingest("policy.txt", POLICY.encode(), "text/plain")

    stats = pipeline.stats()
    assert stats["documents"] == 1
    assert stats["chunks"] > 0
    assert stats["indexing"] == "incremental"
    assert stats["embedding_backend"] == "hashed-tfidf"

    rebuilt = pipeline.rebuild_index()
    assert rebuilt["rebuilt"] is True
    assert rebuilt["chunks"] == stats["chunks"]
    assert pipeline.ask("How much notice do I need to cancel?").found


def test_index_api_endpoints(tmp_path):
    pipeline = make_pipeline(tmp_path)
    app.state.pipeline = pipeline
    client = TestClient(app)
    client.post(
        "/api/v1/documents",
        files={"file": ("policy.txt", POLICY.encode(), "text/plain")},
    )

    stats = client.get("/api/v1/index")
    assert stats.status_code == 200, stats.text
    assert stats.json()["documents"] == 1

    rebuilt = client.post("/api/v1/index/rebuild")
    assert rebuilt.status_code == 200, rebuilt.text
    assert rebuilt.json()["rebuilt"] is True

    info = client.get("/api/v1/info").json()
    assert "available" in info["ocr"]
