from fastapi.testclient import TestClient
import pytest

from demo_data import prepare_demo
from retrieval import build_index, evaluate, get_encoder, load_index, load_manifest, read_image, save_index
from service import app


def test_search_and_persisted_faiss_snapshot(tmp_path):
    manifest, queries = prepare_demo(tmp_path / "demo")
    cards, queries = load_manifest(manifest), load_manifest(queries)
    index = build_index(cards, get_encoder("demo"), batch=5)
    output = tmp_path / "snapshot"
    save_index(output, index, manifest)
    index = load_index(output, manifest)
    matches, timings = index.search(read_image(queries[0].image), 3)
    assert all(card.group == queries[0].group for card, _ in matches)
    assert all(-1 <= score <= 1 for _, score in matches)
    assert timings["query_ms"] >= timings["index_ms"]
    results = evaluate(index, queries, k=3)
    assert results["recall_at_k"] >= .9
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="does not match"):
        load_index(output, manifest)


def test_query_and_file_workflows(monkeypatch, tmp_path):
    monkeypatch.setenv("FIELD_DEMO_DIR", str(tmp_path / "demo"))
    with TestClient(app) as client:
        info = client.get("/api/catalogue").json()
        assert info["count"] == 18
        sample = info["samples"][0]["id"]
        result = client.post("/api/search", data={"sample_id": sample, "k": 3})
        assert result.status_code == 200
        assert len(result.json()["matches"]) == 3
        jpg = client.get(f"/api/image/{sample}")
        uploaded = client.post("/api/search", data={"k": 3}, files={"image": ("scan.jpg", jpg.content, "image/jpeg")})
        assert uploaded.json()["matches"] == result.json()["matches"]
        assert client.post("/api/search", data={"sample_id": "missing"}).status_code == 404
        assert client.post("/api/search", files={"image": ("bad.jpg", b"invalid", "image/jpeg")}).status_code == 422
