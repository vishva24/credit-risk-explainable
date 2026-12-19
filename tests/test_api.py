from fastapi.testclient import TestClient

from credit_risk.config import label


def test_score_endpoint(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    from credit_risk import api

    api.get_model.cache_clear()
    client = TestClient(api.app)
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["version"] == "v1"
    feature = client.get("/features").json()["features"][0]
    r = client.post("/score", json={"features": {feature: 1.0, "unknown_field": 3}})
    assert r.status_code == 200
    body = r.json()
    assert 0 < body["risk"] < 1
    assert body["decision"] in {"auto-approve", "review", "auto-reject"}
    assert body["ignored_fields"] == ["unknown_field"]
    assert len(body["reasons"]) == 5
    assert all(r["label"] == label(r["feature"]) for r in body["reasons"])
