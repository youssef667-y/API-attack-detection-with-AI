from fastapi.testclient import TestClient

from app.main import AttackDetector, app, get_detector


class StubDetector(AttackDetector):
    def predict(self, text: str) -> str:
        lowered = text.lower()
        if "<script>" in lowered:
            return "xss"
        if "union select" in lowered:
            return "sql_injection"
        return "benign"


def override_detector() -> AttackDetector:
    return StubDetector()


def test_gateway_routes_request_to_model_api():
    app.dependency_overrides[get_detector] = override_detector

    try:
        client = TestClient(app)
        response = client.post(
            "/gateway/check",
            json={"url": "/search?q=<script>alert('XSS')</script>"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "url": "/search?q=<script>alert('XSS')</script>",
        "label": "xss",
        "source": "model_api",
    }


def test_gateway_rejects_empty_url():
    client = TestClient(app)
    response = client.post("/gateway/check", json={"url": ""})

    assert response.status_code == 422
