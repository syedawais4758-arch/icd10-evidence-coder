from fastapi.testclient import TestClient

from icdcoder.api.main import app

c = TestClient(app)


def test_health_and_code_info():
    assert c.get("/health").json()["status"] == "ok"
    r = c.get("/v1/codes/N18.3").json()
    assert r["billable"] is False and r["billable_descendants"] == ["N18.30", "N18.31", "N18.32"]
    assert c.get("/v1/codes/XYZ").status_code == 404


def test_guideline_endpoint():
    r = c.post("/v1/guidelines/apply", json={"codes": ["I10", "I50.22", "N18.31"]}).json()
    assert r["codes"] == ["I13.0", "I50.22", "N18.31"]
    assert r["actions"][0]["rule"].startswith("R3")
    assert c.post("/v1/guidelines/apply", json={"codes": ["NOPE"]}).status_code == 422


def test_code_without_model_returns_503(monkeypatch):
    import icdcoder.api.main as m

    monkeypatch.setattr(m, "ARTIFACT_DIR", "/nonexistent")
    m._state.pop("coder", None)
    assert c.post("/v1/code", json={"text": "Patient with known HTN."}).status_code == 503
