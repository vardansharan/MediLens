# MedLens — Symptom-Based Disease Identification

A full-stack machine learning web application built with **React.js + Vite + Tailwind CSS** on the frontend and **Python (Starlette + Uvicorn + scikit-learn)** on the backend.

## Project Location

`disease-prediction-web/`
- `frontend/` — React.js + Tailwind CSS UI (`src/App.jsx`, `src/components/*`, compiled to `frontend/dist/`)
- `app.py` — Starlette + Uvicorn API server & production React static host
- `ml/train.py` — Model training & evaluation on the real Disease Symptom Description Dataset
- `ml/symptom_nlp.py` — Natural-language symptom extractor (phrases, layperson aliases, typos, negations)
- `data/` — Real CSVs (`Training.csv`, `Testing.csv`, `Symptom_severity.csv`, `symptom_Description.csv`, `symptom_precaution.csv`)
- `artifacts/` — Trained `models.joblib` and `metadata.json`

## Quick Start

```powershell
# Production mode (serves React build + API on http://127.0.0.1:8000)
.\.venv\Scripts\python.exe disease-prediction-web\app.py
```

For React hot-reload development:
```powershell
# Terminal 1: Python API backend (port 8000)
.\.venv\Scripts\python.exe disease-prediction-web\app.py

# Terminal 2: Vite React dev server (port 5173, proxies /api to port 8000)
cmd /c "cd /d disease-prediction-web\frontend && npm run dev"
```
