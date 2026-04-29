from fastapi.testclient import TestClient

from app.main import (
    FraudDetector,
    FraudGatewayRequest,
    FraudModelPredictResponse,
    app,
    get_fraud_detector,
)


class StubFraudDetector(FraudDetector):
    def predict(self, payload: FraudGatewayRequest) -> FraudModelPredictResponse:
        if payload.transaction_amt >= 1500:
            return FraudModelPredictResponse(
                fraud_probability=0.91,
                prediction="fraud",
            )
        return FraudModelPredictResponse(
            fraud_probability=0.08,
            prediction="legit",
        )


def override_fraud_detector() -> FraudDetector:
    return StubFraudDetector()


def test_fraud_gateway_routes_request_to_model_api():
    app.dependency_overrides[get_fraud_detector] = override_fraud_detector

    try:
        client = TestClient(app)
        response = client.post(
            "/gateway/fraud-check",
            json={
                "transaction_amt": 2499.99,
                "product_cd": "W",
                "card4": "visa",
                "card6": "credit",
                "p_emaildomain": "protonmail.com",
                "r_emaildomain": "outlook.com",
                "device_type": "mobile",
                "device_info": "unknown_android_device",
                "id_30": "Android 11",
                "id_31": "chrome 123.0",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "fraud_probability": 0.91,
        "prediction": "fraud",
        "source": "fraud_model_api",
    }


def test_fraud_gateway_validates_required_fields():
    client = TestClient(app)
    response = client.post("/gateway/fraud-check", json={"product_cd": "W"})

    assert response.status_code == 422
