"""Starlette web application for Symptom-Based Disease Identification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ml.symptom_nlp import SymptomExtractor

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"


def _load_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    models_path = ARTIFACTS_DIR / "models.joblib"
    meta_path = ARTIFACTS_DIR / "metadata.json"
    if not models_path.exists() or not meta_path.exists():
        raise RuntimeError(
            "Model artifacts not found. Run `python disease-prediction-web/ml/train.py` first."
        )
    models = joblib.load(models_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return models, metadata


MODELS, METADATA = _load_artifacts()
FEATURE_COLS: list[str] = METADATA["feature_cols"]
FEATURE_INDEX: dict[str, int] = {col: i for i, col in enumerate(FEATURE_COLS)}
SYMPTOM_MAP: dict[str, dict[str, Any]] = {s["id"]: s for s in METADATA["symptoms"]}
DISEASE_MAP: dict[str, dict[str, Any]] = {d["name"]: d for d in METADATA["diseases"]}
EXTRACTOR = SymptomExtractor(METADATA["symptoms"])


async def index(request: Request) -> HTMLResponse:
    dist_index = FRONTEND_DIST_DIR / "index.html"
    if dist_index.exists():
        return HTMLResponse(dist_index.read_text(encoding="utf-8"))
    html = (TEMPLATES_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


async def health(request: Request) -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "models_loaded": list(MODELS.keys()),
        "num_symptoms": len(FEATURE_COLS),
        "num_diseases": len(METADATA["labels"]),
    })


async def get_symptoms(request: Request) -> JSONResponse:
    categories = sorted({s["category"] for s in METADATA["symptoms"]})
    return JSONResponse({
        "symptoms": METADATA["symptoms"],
        "categories": categories,
    })


async def suggest_symptoms(request: Request) -> JSONResponse:
    q = request.query_params.get("q", "").strip()
    if len(q) < 2:
        return JSONResponse({"suggestions": []})
    return JSONResponse({"suggestions": EXTRACTOR.suggest(q, limit=6)})


async def extract_symptoms(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)

    text = str(payload.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "Please enter your symptoms in the text box."}, status_code=400)

    return JSONResponse(EXTRACTOR.extract(text))


async def get_diseases(request: Request) -> JSONResponse:
    return JSONResponse({
        "diseases": METADATA["diseases"],
    })


async def get_metrics(request: Request) -> JSONResponse:
    return JSONResponse({
        "labels": METADATA["labels"],
        "evaluation": METADATA["evaluation"],
        "dataset_audit": METADATA["dataset_audit"],
    })


async def get_dataset_info(request: Request) -> JSONResponse:
    return JSONResponse({
        "dataset_audit": METADATA["dataset_audit"],
        "medical_limitation": (
            "Educational & Research Use Only: A model trained on a public dataset is not "
            "medically validated. Do not use this application to diagnose, rule out, or treat "
            "any disease. Always seek qualified clinical oversight for real-world health decisions."
        ),
    })


async def predict(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)

    raw_symptoms = payload.get("symptoms", [])
    free_text = str(payload.get("text", "")).strip()

    if not isinstance(raw_symptoms, list):
        return JSONResponse({"error": "`symptoms` must be a list of symptom IDs."}, status_code=400)

    extraction = None
    extracted_ids: list[str] = []
    if free_text:
        extraction = EXTRACTOR.extract(free_text)
        extracted_ids = [s["id"] for s in extraction["extracted_symptoms"]]

    selected_ids = []
    seen = set()
    for sym in [*raw_symptoms, *extracted_ids]:
        if isinstance(sym, str) and sym in FEATURE_INDEX and sym not in seen:
            selected_ids.append(sym)
            seen.add(sym)

    if not selected_ids:
        return JSONResponse(
            {
                "error": "No matching clinical symptoms were recognized from your input. Try describing symptoms like 'fever, headache, cough, stomach pain' or use the autocomplete suggestions.",
                "extraction": extraction,
            },
            status_code=400,
        )

    model_key = payload.get("model", "random_forest")
    if model_key not in MODELS:
        return JSONResponse(
            {"error": f"Unknown model '{model_key}'. Choose from {list(MODELS.keys())}."},
            status_code=400,
        )

    try:
        top_k = max(1, min(10, int(payload.get("top_k", 5))))
    except (TypeError, ValueError):
        top_k = 5

    # Build binary feature vector in exact training column order
    vector = np.zeros((1, len(FEATURE_COLS)), dtype=np.float32)
    for sym_id in selected_ids:
        vector[0, FEATURE_INDEX[sym_id]] = 1.0

    clf = MODELS[model_key]
    probs = clf.predict_proba(vector)[0]
    classes = clf.classes_

    ranked_indices = np.argsort(probs)[::-1][:top_k]

    # Compute severity summary from real Symptom_severity.csv weights
    selected_details = [SYMPTOM_MAP[s] for s in selected_ids]
    severities = [s["severity"] for s in selected_details]
    total_severity = int(sum(severities))
    avg_severity = round(float(total_severity / len(severities)), 2)
    max_severity = int(max(severities))

    if max_severity >= 6 or total_severity >= 20:
        triage_level = "High"
        triage_note = "Selected symptoms include high-severity indicators. Prompt medical evaluation is recommended."
    elif max_severity >= 4 or total_severity >= 10:
        triage_level = "Moderate"
        triage_note = "Moderate symptom severity profile. Monitor closely and consult a healthcare professional."
    else:
        triage_level = "Low"
        triage_note = "Lower-severity symptom weights. Continue monitoring and seek care if symptoms worsen."

    predictions = []
    for idx in ranked_indices:
        disease_name = str(classes[idx])
        prob = float(probs[idx])
        d_info = DISEASE_MAP.get(disease_name, {})
        disease_sym_map = {s["id"]: s for s in d_info.get("symptoms", [])}

        matched = [
            {
                "id": sid,
                "label": SYMPTOM_MAP[sid]["label"],
                "severity": SYMPTOM_MAP[sid]["severity"],
                "disease_frequency": disease_sym_map[sid]["frequency"],
            }
            for sid in selected_ids
            if sid in disease_sym_map
        ]
        unmatched = [
            {
                "id": sid,
                "label": SYMPTOM_MAP[sid]["label"],
                "severity": SYMPTOM_MAP[sid]["severity"],
            }
            for sid in selected_ids
            if sid not in disease_sym_map
        ]
        typical_missing = [
            s for s in d_info.get("symptoms", [])
            if s["id"] not in seen
        ][:5]

        predictions.append({
            "disease": disease_name,
            "probability": round(prob, 4),
            "confidence_pct": round(prob * 100, 2),
            "description": d_info.get("description", ""),
            "precautions": d_info.get("precautions", []),
            "matched_symptoms": matched,
            "unmatched_symptoms": unmatched,
            "typical_missing_symptoms": typical_missing,
            "match_ratio": f"{len(matched)}/{len(selected_ids)}",
        })

    return JSONResponse({
        "model_used": model_key,
        "model_name": METADATA["evaluation"][model_key]["name"],
        "selected_symptoms": selected_details,
        "extraction": extraction,
        "severity_summary": {
            "total_score": total_severity,
            "average_score": avg_severity,
            "max_score": max_severity,
            "triage_level": triage_level,
            "triage_note": triage_note,
        },
        "predictions": predictions,
    })


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/symptoms", get_symptoms, methods=["GET"]),
    Route("/api/suggest-symptoms", suggest_symptoms, methods=["GET"]),
    Route("/api/extract-symptoms", extract_symptoms, methods=["POST"]),
    Route("/api/diseases", get_diseases, methods=["GET"]),
    Route("/api/metrics", get_metrics, methods=["GET"]),
    Route("/api/dataset-info", get_dataset_info, methods=["GET"]),
    Route("/api/predict", predict, methods=["POST"]),
]

if (FRONTEND_DIST_DIR / "assets").exists():
    routes.append(Mount("/assets", StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")), name="assets"))
if STATIC_DIR.exists():
    routes.append(Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"))

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
]

app = Starlette(debug=False, routes=routes, middleware=middleware)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
