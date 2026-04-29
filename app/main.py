from functools import lru_cache
from pathlib import Path

import httpx
import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.card_verifier import (
    CardVerificationInput,
    CardVerificationResult,
    CardVerificationService,
)


MODEL_PATH = Path("models/api_attack_detector.joblib")
FRAUD_MODEL_PATH = Path("models/ieee_fraud_detector.joblib")
FRAUD_THRESHOLD = 0.5


class GatewayRequest(BaseModel):
    url: str = Field(..., min_length=1, description="URL or API path to inspect")


class GatewayResponse(BaseModel):
    url: str
    label: str
    source: str


class ModelPredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw text sent to the ML model")


class ModelPredictResponse(BaseModel):
    label: str


class FraudGatewayRequest(BaseModel):
    transaction_amt: float = Field(..., ge=0)
    product_cd: str = Field(..., min_length=1)
    card4: str | None = None
    card6: str | None = None
    addr1: float | None = None
    addr2: float | None = None
    p_emaildomain: str | None = None
    r_emaildomain: str | None = None
    dist1: float | None = None
    device_type: str | None = None
    device_info: str | None = None
    id_30: str | None = None
    id_31: str | None = None
    id_33: str | None = None


class FraudModelPredictRequest(FraudGatewayRequest):
    pass


class FraudModelPredictResponse(BaseModel):
    fraud_probability: float
    prediction: str


class FraudGatewayResponse(FraudModelPredictResponse):
    source: str


class CardGatewayRequest(BaseModel):
    card_number: str = Field(..., min_length=12, max_length=23)
    exp_month: int = Field(..., ge=1, le=12)
    exp_year: int = Field(..., ge=2000, le=2100)
    cvc: str | None = Field(default=None, min_length=3, max_length=4)
    cardholder_name: str | None = None
    billing_postal_code: str | None = None


class CardModelPredictResponse(BaseModel):
    is_real_card: bool | None
    verification_status: str
    provider: str
    card_brand: str
    masked_card: str
    message: str
    checks: dict[str, bool]


class CardGatewayResponse(CardModelPredictResponse):
    source: str


class AttackDetector:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self._model = None

    def _load_model(self):
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {self.model_path}. "
                    "Run scripts/clean_and_split.py then scripts/train_model.py first."
                )
            self._model = joblib.load(self.model_path)
        return self._model

    def predict(self, text: str) -> str:
        model = self._load_model()
        return str(model.predict([text])[0])


class FraudDetector:
    feature_order = [
        "TransactionAmt",
        "ProductCD",
        "card4",
        "card6",
        "addr1",
        "addr2",
        "P_emaildomain",
        "R_emaildomain",
        "dist1",
        "DeviceType",
        "DeviceInfo",
        "id_30",
        "id_31",
        "id_33",
    ]

    def __init__(self, model_path: Path = FRAUD_MODEL_PATH) -> None:
        self.model_path = model_path
        self._model = None

    def _load_model(self):
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Fraud model file not found: {self.model_path}. "
                    "Run scripts/train_fraud_model.py first."
                )
            self._model = joblib.load(self.model_path)
        return self._model

    def predict(self, payload: FraudGatewayRequest) -> FraudModelPredictResponse:
        model = self._load_model()
        row = pd.DataFrame(
            [
                {
                    "TransactionAmt": payload.transaction_amt,
                    "ProductCD": payload.product_cd,
                    "card4": payload.card4,
                    "card6": payload.card6,
                    "addr1": payload.addr1,
                    "addr2": payload.addr2,
                    "P_emaildomain": payload.p_emaildomain,
                    "R_emaildomain": payload.r_emaildomain,
                    "dist1": payload.dist1,
                    "DeviceType": payload.device_type,
                    "DeviceInfo": payload.device_info,
                    "id_30": payload.id_30,
                    "id_31": payload.id_31,
                    "id_33": payload.id_33,
                }
            ],
            columns=self.feature_order,
        )

        probability = float(model.predict_proba(row)[0][1])
        prediction = "fraud" if probability >= FRAUD_THRESHOLD else "legit"
        return FraudModelPredictResponse(
            fraud_probability=round(probability, 6),
            prediction=prediction,
        )


@lru_cache
def get_detector() -> AttackDetector:
    return AttackDetector()


@lru_cache
def get_fraud_detector() -> FraudDetector:
    return FraudDetector()


@lru_cache
def get_card_verifier() -> CardVerificationService:
    return CardVerificationService()


app = FastAPI(
    title="API Attack Detection Gateway",
    description="Gateway API that routes suspicious API payloads to the ML detector.",
    version="1.0.0",
)


@app.post("/model/predict", response_model=ModelPredictResponse, include_in_schema=False)
async def model_predict(
    payload: ModelPredictRequest,
    detector: AttackDetector = Depends(get_detector),
) -> ModelPredictResponse:
    try:
        label = detector.predict(payload.text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ModelPredictResponse(label=label)


@app.post("/gateway/check", response_model=GatewayResponse)
async def gateway_check(payload: GatewayRequest, request: Request) -> GatewayResponse:
    transport = httpx.ASGITransport(app=request.app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://attack-gateway.local",
    ) as client:
        response = await client.post("/model/predict", json={"text": payload.url})

    if response.status_code >= 400:
        detail = response.json().get("detail", "Prediction service failed")
        raise HTTPException(status_code=response.status_code, detail=detail)

    prediction = ModelPredictResponse(**response.json())
    return GatewayResponse(
        url=payload.url,
        label=prediction.label,
        source="model_api",
    )


@app.post(
    "/fraud/model/predict",
    response_model=FraudModelPredictResponse,
    include_in_schema=False,
)
async def fraud_model_predict(
    payload: FraudModelPredictRequest,
    detector: FraudDetector = Depends(get_fraud_detector),
) -> FraudModelPredictResponse:
    try:
        return detector.predict(payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/gateway/fraud-check", response_model=FraudGatewayResponse)
async def fraud_gateway_check(
    payload: FraudGatewayRequest,
    request: Request,
) -> FraudGatewayResponse:
    transport = httpx.ASGITransport(app=request.app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://attack-gateway.local",
    ) as client:
        response = await client.post("/fraud/model/predict", json=payload.model_dump())

    if response.status_code >= 400:
        detail = response.json().get("detail", "Fraud prediction service failed")
        raise HTTPException(status_code=response.status_code, detail=detail)

    prediction = FraudModelPredictResponse(**response.json())
    return FraudGatewayResponse(
        fraud_probability=prediction.fraud_probability,
        prediction=prediction.prediction,
        source="fraud_model_api",
    )


@app.post(
    "/card/verify",
    response_model=CardModelPredictResponse,
    include_in_schema=False,
)
async def card_model_verify(
    payload: CardGatewayRequest,
    verifier: CardVerificationService = Depends(get_card_verifier),
) -> CardModelPredictResponse:
    try:
        result = await verifier.verify(
            CardVerificationInput(
                card_number=payload.card_number,
                exp_month=payload.exp_month,
                exp_year=payload.exp_year,
                cvc=payload.cvc,
                cardholder_name=payload.cardholder_name,
                billing_postal_code=payload.billing_postal_code,
            )
        )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Card verifier upstream request failed: {exc}",
        ) from exc

    return CardModelPredictResponse(
        is_real_card=result.is_real_card,
        verification_status=result.verification_status,
        provider=result.provider,
        card_brand=result.card_brand,
        masked_card=result.masked_card,
        message=result.message,
        checks=result.checks,
    )


@app.post("/gateway/card-check", response_model=CardGatewayResponse)
async def card_gateway_check(
    payload: CardGatewayRequest,
    request: Request,
) -> CardGatewayResponse:
    transport = httpx.ASGITransport(app=request.app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://attack-gateway.local",
    ) as client:
        response = await client.post("/card/verify", json=payload.model_dump())

    if response.status_code >= 400:
        detail = response.json().get("detail", "Card verification service failed")
        raise HTTPException(status_code=response.status_code, detail=detail)

    prediction = CardModelPredictResponse(**response.json())
    return CardGatewayResponse(
        is_real_card=prediction.is_real_card,
        verification_status=prediction.verification_status,
        provider=prediction.provider,
        card_brand=prediction.card_brand,
        masked_card=prediction.masked_card,
        message=prediction.message,
        checks=prediction.checks,
        source="card_verifier_api",
    )
