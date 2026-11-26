"""Train and evaluate symptom-based disease prediction models on the real dataset.

Dataset: Disease Symptom Description Dataset (itachi9604)
- Training.csv: 4,920 rows x 132 binary symptom features + prognosis (41 diseases)
- Testing.csv: 41 held-out rows (1 per disease)
- MasterData/Symptom_severity.csv: symptom severity weights (1-7)
- MasterData/symptom_Description.csv: clinical descriptions per disease
- MasterData/symptom_precaution.csv: recommended precautions per disease
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def _norm_key(text: str) -> str:
    """Normalize symptom or disease names for cross-file matching."""
    cleaned = re.sub(r"[^a-z0-9]+", "", str(text).lower())
    return cleaned


def _display_symptom(col_name: str) -> str:
    """Convert raw column name like 'continuous_sneezing' to 'Continuous Sneezing'."""
    name = col_name.replace(".1", " (secondary)").replace("_", " ").strip()
    name = re.sub(r"\s+", " ", name)
    return name.title()


def _categorize_symptom(col_name: str) -> str:
    """Assign a body-system category based on symptom name keywords."""
    s = col_name.lower()
    if any(k in s for k in ["cough", "breath", "phlegm", "sputum", "sneez", "throat", "sinus", "nose", "chest_pain", "congestion", "mucoid", "rusty"]):
        return "Respiratory & ENT"
    if any(k in s for k in ["skin", "rash", "itch", "blister", "eruption", "nail", "pus", "pimple", "blackhead", "scur", "peeling", "spots", "ulcer", "red_sore", "yellow_crust"]):
        return "Dermatological"
    if any(k in s for k in ["stomach", "abdom", "vomit", "nausea", "diarrh", "constipat", "stool", "bowel", "appetite", "indigestion", "acidity", "belly", "anal", "passage_of_gases"]):
        return "Gastrointestinal"
    if any(k in s for k in ["headache", "dizz", "balance", "spinning", "slurred", "coma", "sensorium", "unsteadiness", "concentration", "irritability", "depression", "anxiety", "mood", "visual", "blurred"]):
        return "Neurological & Mental"
    if any(k in s for k in ["joint", "muscle", "back_pain", "neck_pain", "knee", "hip", "stiff", "cramp", "weakness_of_one", "weakness_in_limbs", "movement", "swelling_joints", "walking"]):
        return "Musculoskeletal"
    if any(k in s for k in ["urin", "bladder", "micturition", "polyuria", "foul_smell"]):
        return "Urinary & Renal"
    if any(k in s for k in ["heart", "palpitation", "swollen_blood", "varicose", "bruising", "cold_hands", "enlarged_thyroid", "puffy_face"]):
        return "Cardiovascular & Endocrine"
    if any(k in s for k in ["eye", "yellowing_of_eyes", "watering_from_eyes", "sunken_eyes"]):
        return "Ophthalmologic"
    return "Systemic & General"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int], dict[str, str], dict[str, list[str]]]:
    """Load all real CSV files and build normalized lookup dictionaries."""
    train_df = pd.read_csv(DATA_DIR / "Training.csv")
    test_df = pd.read_csv(DATA_DIR / "Testing.csv")

    # MasterData CSVs do not include header rows
    sev_df = pd.read_csv(DATA_DIR / "Symptom_severity.csv", header=None, names=["symptom", "weight"])
    desc_df = pd.read_csv(DATA_DIR / "symptom_Description.csv", header=None, names=["disease", "description"])
    prec_df = pd.read_csv(DATA_DIR / "symptom_precaution.csv", header=None, names=["disease", "p1", "p2", "p3", "p4"])

    # Clean whitespace in targets
    train_df["prognosis"] = train_df["prognosis"].astype(str).str.strip()
    test_df["prognosis"] = test_df["prognosis"].astype(str).str.strip()

    # Build normalized severity map
    sev_by_norm: dict[str, int] = {}
    for _, row in sev_df.iterrows():
        sev_by_norm[_norm_key(row["symptom"])] = int(row["weight"])

    # Build normalized description map (handling known spelling difference e.g. hemmorhoids vs hemorrhoids)
    desc_by_norm: dict[str, str] = {}
    for _, row in desc_df.iterrows():
        desc_by_norm[_norm_key(row["disease"])] = str(row["description"]).strip()

    prec_by_norm: dict[str, list[str]] = {}
    for _, row in prec_df.iterrows():
        items = [str(row[c]).strip() for c in ["p1", "p2", "p3", "p4"] if pd.notna(row[c]) and str(row[c]).strip()]
        prec_by_norm[_norm_key(row["disease"])] = items

    return train_df, test_df, sev_by_norm, desc_by_norm, prec_by_norm


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    """Compute comprehensive classification metrics and confusion matrix."""
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = []
    for lbl in labels:
        stats = report.get(lbl, {})
        per_class.append({
            "disease": lbl,
            "precision": round(float(stats.get("precision", 0.0)), 4),
            "recall": round(float(stats.get("recall", 0.0)), 4),
            "f1_score": round(float(stats.get("f1-score", 0.0)), 4),
            "support": int(stats.get("support", 0)),
        })

    # Find any misclassifications
    misclassified = []
    for idx, (yt, yp) in enumerate(zip(y_true, y_pred)):
        if yt != yp:
            misclassified.append({"index": int(idx), "actual": str(yt), "predicted": str(yp)})

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "n_samples": int(len(y_true)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "misclassified": misclassified,
    }


def train_and_save() -> None:
    """Train models on Training.csv, evaluate honestly, and save artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df, sev_by_norm, desc_by_norm, prec_by_norm = load_data()

    feature_cols = [c for c in train_df.columns if c != "prognosis"]
    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = train_df["prognosis"].to_numpy(dtype=str)

    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df["prognosis"].to_numpy(dtype=str)

    # Deduplicated training set for leak-free cross-validation
    dedup_df = train_df.drop_duplicates().reset_index(drop=True)
    X_dedup = dedup_df[feature_cols].to_numpy(dtype=np.float32)
    y_dedup = dedup_df["prognosis"].to_numpy(dtype=str)

    labels = sorted(train_df["prognosis"].unique().tolist())

    model_specs = {
        "random_forest": {
            "name": "Random Forest Classifier",
            "short_name": "Random Forest",
            "description": "Ensemble of 300 decision trees capturing non-linear symptom combinations.",
            "estimator": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        },
        "logistic_regression": {
            "name": "Logistic Regression (Multinomial)",
            "short_name": "Logistic Regression",
            "description": "Calibrated linear probabilistic model over binary symptom indicators.",
            "estimator": LogisticRegression(max_iter=2000, C=2.0, random_state=42),
        },
        "multinomial_nb": {
            "name": "Multinomial Naive Bayes",
            "short_name": "Naive Bayes",
            "description": "Fast Bayesian classifier estimating conditional symptom likelihoods.",
            "estimator": MultinomialNB(alpha=0.1),
        },
    }

    trained_models: dict[str, Any] = {}
    evaluation_results: dict[str, Any] = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for key, spec in model_specs.items():
        clf = spec["estimator"]
        clf.fit(X_train, y_train)
        trained_models[key] = clf

        # 1. Held-out Testing.csv evaluation
        y_test_pred = clf.predict(X_test)
        test_metrics = evaluate_predictions(y_test, y_test_pred, labels)

        # 2. Leak-free 5-fold CV on deduplicated training profiles
        cv_clf = type(clf)(**clf.get_params())
        y_cv_pred = cross_val_predict(cv_clf, X_dedup, y_dedup, cv=cv)
        cv_metrics = evaluate_predictions(y_dedup, y_cv_pred, labels)

        evaluation_results[key] = {
            "key": key,
            "name": spec["name"],
            "short_name": spec["short_name"],
            "description": spec["description"],
            "test_set": test_metrics,
            "dedup_cv": cv_metrics,
        }
        print(
            f"[{spec['short_name']}] Testing.csv Acc={test_metrics['accuracy']:.4f} F1={test_metrics['macro_f1']:.4f} | "
            f"Dedup 5-Fold CV Acc={cv_metrics['accuracy']:.4f} F1={cv_metrics['macro_f1']:.4f}"
        )

    # Build symptom catalog
    symptoms_catalog = []
    for col in feature_cols:
        norm = _norm_key(col.replace(".1", ""))
        weight = sev_by_norm.get(norm, 3)  # fluid_overload.1 maps to fluid_overload (weight 6)
        prevalence_count = int(train_df[col].sum())
        symptoms_catalog.append({
            "id": col,
            "label": _display_symptom(col),
            "severity": weight,
            "category": _categorize_symptom(col),
            "training_occurrences": prevalence_count,
        })

    # Build disease catalog
    diseases_catalog = []
    class_counts = train_df["prognosis"].value_counts().to_dict()
    dedup_counts = dedup_df["prognosis"].value_counts().to_dict()

    for disease in labels:
        norm_d = _norm_key(disease)
        # Handle slight spelling variance between Training.csv and symptom_Description.csv
        description = desc_by_norm.get(norm_d)
        if not description and "hemmorhoids" in norm_d:
            description = desc_by_norm.get(norm_d.replace("hemmorhoids", "hemorrhoids"), "")
        precautions = prec_by_norm.get(norm_d, [])

        sub = train_df[train_df["prognosis"] == disease][feature_cols]
        freq = (sub.sum(axis=0) / len(sub)).to_dict()
        associated_symptoms = [
            {
                "id": sym,
                "label": _display_symptom(sym),
                "frequency": round(float(pct), 3),
                "severity": sev_by_norm.get(_norm_key(sym.replace(".1", "")), 3),
            }
            for sym, pct in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
            if pct > 0
        ]

        diseases_catalog.append({
            "name": disease,
            "description": description or "Clinical description unavailable in source file.",
            "precautions": precautions,
            "training_rows": int(class_counts.get(disease, 0)),
            "unique_profiles": int(dedup_counts.get(disease, 0)),
            "symptoms": associated_symptoms,
        })

    dataset_audit = {
        "source_name": "Disease Symptom Description Dataset (itachi9604)",
        "kaggle_url": "https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset",
        "github_mirror_url": "https://github.com/itachi9604/healthcare-chatbot",
        "training_rows": int(len(train_df)),
        "training_unique_rows": int(len(dedup_df)),
        "training_duplicate_rows": int(train_df.duplicated().sum()),
        "testing_rows": int(len(test_df)),
        "num_features": int(len(feature_cols)),
        "num_diseases": int(len(labels)),
        "missing_values_training": int(train_df.isna().sum().sum()),
        "missing_values_testing": int(test_df.isna().sum().sum()),
        "class_balance_min": int(min(class_counts.values())),
        "class_balance_max": int(max(class_counts.values())),
        "dedup_min_per_disease": int(min(dedup_counts.values())),
        "dedup_max_per_disease": int(max(dedup_counts.values())),
    }

    metadata = {
        "feature_cols": feature_cols,
        "labels": labels,
        "symptoms": symptoms_catalog,
        "diseases": diseases_catalog,
        "evaluation": evaluation_results,
        "dataset_audit": dataset_audit,
    }

    joblib.dump(trained_models, ARTIFACTS_DIR / "models.joblib")
    (ARTIFACTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved models and metadata to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    train_and_save()
