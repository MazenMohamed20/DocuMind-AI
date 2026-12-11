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
        pipeline.ingest("photo.png", b"\x89PNG\r\n", "image/png")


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
