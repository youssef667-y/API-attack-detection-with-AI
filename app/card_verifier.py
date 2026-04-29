from dataclasses import dataclass
from datetime import datetime, timezone
import os
import re

import httpx


@dataclass
class CardVerificationInput:
    card_number: str
    exp_month: int
    exp_year: int
    cvc: str | None = None
    cardholder_name: str | None = None
    billing_postal_code: str | None = None


@dataclass
class CardVerificationResult:
    is_real_card: bool | None
    verification_status: str
    provider: str
    card_brand: str
    masked_card: str
    message: str
    checks: dict[str, bool]


class CardVerificationService:
    def __init__(self) -> None:
        self.base_url = os.getenv("CARD_VERIFIER_BASE_URL")
        self.path = os.getenv("CARD_VERIFIER_PATH", "/verify")
        self.api_key = os.getenv("CARD_VERIFIER_API_KEY")
        self.auth_header = os.getenv("CARD_VERIFIER_AUTH_HEADER", "X-API-Key")
        self.timeout = float(os.getenv("CARD_VERIFIER_TIMEOUT_SECONDS", "10"))

    async def verify(self, payload: CardVerificationInput) -> CardVerificationResult:
        if self.base_url:
            return await self._verify_with_provider(payload)
        return self._verify_locally(payload)

    async def _verify_with_provider(
        self,
        payload: CardVerificationInput,
    ) -> CardVerificationResult:
        normalized_number = self._normalize_card_number(payload.card_number)
        masked_card = self._mask_card_number(normalized_number)
        card_brand = self._detect_card_brand(normalized_number)

        headers = {}
        if self.api_key:
            headers[self.auth_header] = self.api_key

        body = {
            "card_number": normalized_number,
            "exp_month": payload.exp_month,
            "exp_year": payload.exp_year,
            "cvc": payload.cvc,
            "cardholder_name": payload.cardholder_name,
            "billing_postal_code": payload.billing_postal_code,
        }

        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
        ) as client:
            response = await client.post(self.path, json=body, headers=headers)
            response.raise_for_status()

        data = response.json()
        is_real_card = data.get("is_real_card")
        verification_status = data.get("verification_status")

        if verification_status is None:
            if is_real_card is True:
                verification_status = "verified"
            elif is_real_card is False:
                verification_status = "declined"
            else:
                verification_status = "unknown"

        return CardVerificationResult(
            is_real_card=is_real_card,
            verification_status=verification_status,
            provider=data.get("provider", "external_card_api"),
            card_brand=data.get("card_brand", card_brand),
            masked_card=data.get("masked_card", masked_card),
            message=data.get("message", "External card verification completed."),
            checks={
                "luhn_valid": bool(data.get("checks", {}).get("luhn_valid", False)),
                "not_expired": bool(data.get("checks", {}).get("not_expired", False)),
                "cvc_present": bool(data.get("checks", {}).get("cvc_present", False)),
            },
        )

    def _verify_locally(self, payload: CardVerificationInput) -> CardVerificationResult:
        normalized_number = self._normalize_card_number(payload.card_number)
        luhn_valid = self._passes_luhn(normalized_number)
        not_expired = self._not_expired(payload.exp_month, payload.exp_year)
        cvc_present = bool(payload.cvc and payload.cvc.isdigit() and len(payload.cvc) in {3, 4})
        card_brand = self._detect_card_brand(normalized_number)

        checks = {
            "luhn_valid": luhn_valid,
            "not_expired": not_expired,
            "cvc_present": cvc_present,
        }

        if luhn_valid and not_expired and cvc_present:
            return CardVerificationResult(
                is_real_card=None,
                verification_status="valid_format",
                provider="local_demo",
                card_brand=card_brand,
                masked_card=self._mask_card_number(normalized_number),
                message=(
                    "Local format checks passed. Configure CARD_VERIFIER_BASE_URL "
                    "to perform real upstream card verification."
                ),
                checks=checks,
            )

        return CardVerificationResult(
            is_real_card=None,
            verification_status="invalid",
            provider="local_demo",
            card_brand=card_brand,
            masked_card=self._mask_card_number(normalized_number),
            message="Local checks failed before any upstream verification could happen.",
            checks=checks,
        )

    def _normalize_card_number(self, card_number: str) -> str:
        return re.sub(r"\D", "", card_number)

    def _mask_card_number(self, card_number: str) -> str:
        if len(card_number) <= 4:
            return card_number
        return "*" * (len(card_number) - 4) + card_number[-4:]

    def _detect_card_brand(self, card_number: str) -> str:
        if card_number.startswith("4"):
            return "visa"
        if re.match(r"^5[1-5]", card_number) or re.match(r"^2(2[2-9]|[3-6]\d|7[01])", card_number):
            return "mastercard"
        if re.match(r"^3[47]", card_number):
            return "amex"
        if re.match(r"^6(?:011|5)", card_number):
            return "discover"
        return "unknown"

    def _passes_luhn(self, card_number: str) -> bool:
        if not card_number.isdigit() or len(card_number) < 12:
            return False

        total = 0
        reverse_digits = card_number[::-1]
        for index, digit in enumerate(reverse_digits):
            value = int(digit)
            if index % 2 == 1:
                value *= 2
                if value > 9:
                    value -= 9
            total += value
        return total % 10 == 0

    def _not_expired(self, exp_month: int, exp_year: int) -> bool:
        now = datetime.now(timezone.utc)
        if exp_month < 1 or exp_month > 12:
            return False

        current_year = now.year
        current_month = now.month
        return (exp_year > current_year) or (
            exp_year == current_year and exp_month >= current_month
        )
