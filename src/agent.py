"""Read-only tools for the Baku station archive."""

import os
import re
from pathlib import Path

import pandas as pd
import requests
from dotenv import dotenv_values
from src.predict import freshness


TOOLS = {
    "latest": "Return the most recent archived PM2.5 observation.",
    "predict": "Forecast PM2.5 exactly 24 hours after the archive forecast time.",
    "explain": "Explain a 24-hour forecast using feature contributions (SHAP).",
    "history": "Summarize PM2.5 over the 7 days ending at the archive time.",
}

CONFIG = dotenv_values(Path(__file__).resolve().parents[1] / ".env")


def route(message):
    model = (os.getenv("OLLAMA_MODEL") or CONFIG.get("OLLAMA_MODEL") or "").strip()
    if not model:
        return "rules", local_route(message)

    tools = [{"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {}, "required": []},
    }} for name, description in TOOLS.items()]
    payload = {
        "model": model, "stream": False, "tools": tools,
        "messages": [
            {"role": "system", "content": (
                "Select exactly one tool for a Baku air quality question in Azerbaijani "
                "or English. The app supplies the archive timestamp. For unrelated "
                "questions do not call a tool. Do not invent readings.")},
            {"role": "user", "content": message},
        ],
    }
    try:
        response = requests.post("http://127.0.0.1:11434/api/chat", json=payload, timeout=(3, 90))
        response.raise_for_status()
        calls = response.json()["message"].get("tool_calls") or []
        name = calls[0]["function"]["name"] if calls else None
        return "ollama", name if name in TOOLS else None
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
        return "rules_fallback", local_route(message)


def local_route(message):
    text = message.lower().replace("i̇", "i")
    rules = {
        "explain": r"izah|shap|explain",
        "history": r"həftə|hefte|tarixçə|tarixce|history|week|7 gün|7 gun|statistika",
        "predict": r"proqnoz|sabah|predict|forecast|24 saat|tomorrow",
        "latest": r"ölçmə|olcme|hava keyf|pm2[.,]5|latest|çirkl|cirkl|son data",
    }
    return next((tool for tool, pattern in rules.items() if re.search(pattern, text)), None)


def observation(series, at):
    return {"observed_at": at, "observed_pm25": float(series.loc[at])}


def history(series, at):
    start = at - pd.Timedelta(hours=167)
    window = series.loc[start:at]
    return {"start": start, "end": at, "hours": len(window),
            "mean_pm25": float(window.mean()), "max_pm25": float(window.max()),
            "max_time": window.idxmax()}


def run_tool(predictor, tool, time):
    if tool == "latest":
        return observation(predictor.observations, time)
    if tool == "history":
        return history(predictor.observations, time)
    if tool in {"predict", "explain"}:
        return predictor.predict(time, explain=tool == "explain")
    raise ValueError("Unknown tool")


def answer(tool, data):
    time = data.get("forecast_time", data.get("observed_at", data.get("end")))
    warning = freshness(time)
    return " ".join(filter(None, (warning, _answer(tool, data))))


def _answer(tool, data):
    if tool == "latest":
        return (f"Arxivdə {data['observed_at']:%d.%m.%Y %H:%M} üçün "
                f"PM2.5 ölçməsi {data['observed_pm25']:.2f} µg/m³ olub.")
    if tool == "history":
        return (f"Arxivdə {data['end']:%d.%m.%Y %H:%M} ilə bitən 7 günün "
                f"{data['hours']}/168 saatı üzrə PM2.5 ortalaması "
                f"{data['mean_pm25']:.2f} µg/m³ olub. Maksimum ölçmə "
                f"{data['max_time']:%d.%m.%Y %H:%M} vaxtı "
                f"{data['max_pm25']:.2f} µg/m³ olub.")
    text = (f"Arxivdə {data['forecast_time']:%d.%m.%Y %H:%M} məlumatları ilə "
            f"{data['target_time']:%d.%m.%Y %H:%M} üçün {data['model']} prediction "
            f"{data['predicted_pm25']:.2f} µg/m³ təşkil edir.")
    if tool == "explain":
        top = sorted(data["contributions"].items(), key=lambda pair: abs(pair[1]), reverse=True)
        effects = ", ".join(f"{name} ({value:+.2f})" for name, value in top[:3])
        text += (f" Base value {data['base_value']:.2f} µg/m³. "
                 f"Ən böyük üç SHAP contribution (µg/m³) — {effects}.")
    return text
