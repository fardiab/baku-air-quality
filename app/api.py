"""Local Baku PM2.5 archive API."""

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from src import agent
from src.predict import current_predictor, freshness


@asynccontextmanager
async def lifespan(app: FastAPI):
    current_predictor()
    yield


app = FastAPI(
    title="Baku Air Quality",
    description="Bakı stansiyasının arxiv ölçmələri və 24 saat sonrakı PM2.5 prediction.",
    lifespan=lifespan,
)


class ArchiveRecord(BaseModel):
    source: Literal["archive"] = "archive"
    warning: str = ""
    station_id: int = 353013
    unit: str = "µg/m³"


class Observation(ArchiveRecord):
    observed_at: datetime
    observed_pm25: float


class Forecast(ArchiveRecord):
    model: str
    forecast_time: datetime
    target_time: datetime
    observed_pm25: float
    predicted_pm25: float


class Explanation(Forecast):
    raw_prediction: float
    base_value: float
    contributions: dict[str, float]


ForecastTime = Annotated[datetime | None, Query(
    description="Forecast time. Saat qurşağı göstərilmədikdə Bakı vaxtı istifadə olunur. "
                "Boş saxladıqda bütün feature-lərin mövcud olduğu son saat seçilir.",
    examples=["2026-11-05T22:00:00"],
)]


def resolve_time(predictor, at, *, station=False):
    available = predictor.observations if station else predictor.inputs
    if at is None:
        return available.index[-1]
    time = pd.Timestamp(at)
    time = time.tz_localize("Asia/Baku") if time.tz is None else time.tz_convert("Asia/Baku")
    if time not in available.index:
        if station:
            raise HTTPException(404, "Bu saat üçün stansiya ölçməsi yoxdur.")
        raise HTTPException(404, "Bu saat üçün arxivdə tam feature dəsti yoxdur.")
    return time


@app.get("/health")
def health(request: Request):
    p = current_predictor()
    return {"status": "ok", "source": "archive", "model": p.predict(p.inputs.index[-1])["model"],
            "warning": freshness(p.inputs.index[-1]),
            "last_observation": p.observations.index[-1].isoformat(),
            "last_forecast_time": p.inputs.index[-1].isoformat()}


@app.get("/latest")
def latest(request: Request) -> Observation:
    series = current_predictor().observations
    return Observation(warning=freshness(series.index[-1]), observed_at=series.index[-1], observed_pm25=series.iloc[-1])


@app.get("/predict")
def predict(request: Request, at: ForecastTime = None) -> Forecast:
    p = current_predictor()
    time = resolve_time(p, at)
    return Forecast(warning=freshness(time), **p.predict(time))


@app.get("/explain")
def explain(request: Request, at: ForecastTime = None) -> Explanation:
    p = current_predictor()
    time = resolve_time(p, at)
    return Explanation(warning=freshness(time), **p.predict(time, explain=True))


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000, examples=["Proqnozu izah et"])
    at: datetime | None = Field(default=None, description="Arxiv vaxtı, Bakı saatı ilə.")


class ChatResponse(ArchiveRecord):
    mode: str
    tool: str | None
    answer: str
    data: dict


@app.post("/chat")
def chat(request: Request, question: ChatRequest) -> ChatResponse:
    p = current_predictor()
    mode, tool = agent.route(question.message)
    if not tool:
        return ChatResponse(mode=mode, tool=None, data={}, answer=(
            "Bakı üzrə son PM2.5 ölçməsini, 7 günlük statistikanı, "
            "24 saatlıq arxiv proqnozunu və ya SHAP izahını soruşa bilərsən."))
    time = resolve_time(p, question.at, station=tool in {"latest", "history"})
    data = agent.run_tool(p, tool, time)
    return ChatResponse(mode=mode, tool=tool, warning=freshness(time), answer=agent.answer(tool, data), data=data)
