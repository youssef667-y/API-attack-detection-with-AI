from fastapi.testclient import TestClient

from app.card_verifier import (
    CardVerificationInput,
    CardVerificationResult,
    CardVerificationService,
)
from app.main import app, get_card_verifier


class StubCardVerifier(CardVerificationService):
    async def verify(self, payload: CardVerificationInput) -> CardVerificationResult:
        if payload.card_number.endswith("4242"):
            return CardVerificationResult(
                is_real_card=True,
                verification_status="verified",
                provider="stub_card_api",
                card_brand="visa",
                masked_card="************4242",
                message="Stub upstream verification passed.",
                checks={
                    "luhn_valid": True,
                    "not_expired": True,
                    "cvc_present": True,
                },
            )

        return CardVerificationResult(
            is_real_card=False,
            verification_status="declined",
            provider="stub_card_api",
            card_brand="unknown",
            masked_card="************0000",
            message="Stub upstream verification failed.",
            checks={
                "luhn_valid": False,
                "not_expired": True,
                "cvc_present": True,
            },
        )


def override_card_verifier() -> CardVerificationService:
    return StubCardVerifier()


def test_card_gateway_routes_request_to_verifier_api():
    app.dependency_overrides[get_card_verifier] = override_card_verifier

    try:
        client = TestClient(app)
        response = client.post(
            "/gateway/card-check",
            json={
                "card_number": "4242424242424242",
                "exp_month": 12,
                "exp_year": 2030,
                "cvc": "123",
                "cardholder_name": "Jane Doe",
                "billing_postal_code": "10001",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "is_real_card": True,
        "verification_status": "verified",
        "provider": "stub_card_api",
        "card_brand": "visa",
        "masked_card": "************4242",
        "message": "Stub upstream verification passed.",
        "checks": {
            "luhn_valid": True,
            "not_expired": True,
            "cvc_present": True,
        },
        "source": "card_verifier_api",
    }


def test_card_gateway_local_fallback_reports_valid_format():
    client = TestClient(app)
    response = client.post(
        "/gateway/card-check",
        json={
            "card_number": "4242 4242 4242 4242",
            "exp_month": 12,
            "exp_year": 2030,
            "cvc": "123",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["is_real_card"] is None
    assert body["verification_status"] == "valid_format"
    assert body["provider"] == "local_demo"
    assert body["card_brand"] == "visa"
    assert body["masked_card"].endswith("4242")
    assert body["source"] == "card_verifier_api"
