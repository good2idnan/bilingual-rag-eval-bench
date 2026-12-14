"""FastAPI endpoint contract & healthcheck tests."""

from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert body["indexed_chunks"] >= 40


def test_workbench_ui_renders() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "Bilingual RAG Eval Bench" in res.text


def test_query_and_compare_endpoints() -> None:
    payload = {"query": "What is the UK GDPR Tier 2 fine cap in GBP?", "strategy": "hybrid_rerank_gated"}
    res = client.post("/v1/query", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["refused"] is False
    assert data["citations"]
    assert data["spans"]

    cmp_res = client.post("/v1/compare", json=payload)
    assert cmp_res.status_code == 200
    cmp_data = cmp_res.json()
    assert set(cmp_data.keys()) == {"naive_vector", "hybrid_rrf", "hybrid_rerank_gated"}


def test_dynamic_ingest_endpoint() -> None:
    doc = {
        "doc_id": "UAE-PDPL-TEST",
        "framework": "UAE PDPL",
        "title": "UAE Federal Decree-Law No. 45 of 2021 Overview",
        "section": "Article 9 - Breach Notification",
        "page": 1,
        "text": (
            "Under UAE Federal Decree-Law No. 45 of 2021, controllers must notify the UAE Data Office "
            "immediately upon discovering a personal data breach that compromises privacy."
        ),
    }
    res = client.post("/v1/ingest", json=doc)
    assert res.status_code == 200
    assert res.json()["chunks_added"] >= 1
