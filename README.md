# MediLens

A comprehensive medical imaging & disease prediction suite.

### Vision Lab — CIFAR-10 Image Classifier

A beginner-friendly image classifier built with **Python**, **TensorFlow/Keras**, and **Streamlit**.  
Train a compact CNN on CIFAR-10, review its accuracy, then upload any image and see the model's top predictions.

---

## Quick start (Windows)

```powershell
# 1 — create a virtual environment (Python 3.13 recommended, 3.14 also works)
py -3.13 -m venv .venv          # preferred — uses stable TensorFlow 2.21
# OR, if Python 3.13 is not installed:
py -m venv .venv                 # uses whatever 'py' resolves to

# 2 — install dependencies
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt

# 3 — launch the dashboard
.\.venv\Scripts\streamlit.exe run app.py
```

> **Windows shortcut:** double-click `run_app.bat` — it does steps 2 and 3 automatically.

The browser opens at **http://localhost:8501**.  
Use the slider in the sidebar to set epochs, then click **Train / refresh model**.

---

## Python & TensorFlow compatibility

| Python | TensorFlow | Notes |
|--------|-----------|-------|
| 3.13 | 2.21 (stable) | ✅ Recommended |
| 3.14 | 2.22.0rc0 (preview) | ✅ Works; RC wheel from PyPI |
| ≥ 3.15 | — | ❌ Not yet supported |

The `requirements.txt` selects the right wheel automatically via environment markers.

---

## What you'll learn

- Loading and normalising a labelled image dataset
- How convolutional layers and pooling learn spatial features
- Validation split, early stopping, and learning-rate scheduling
- Training / validation accuracy and loss curves
- Per-category evaluation and a confusion matrix
- Top-3 softmax predictions on your own photos

---

## Project structure

```
image-classifier/
├── app.py              ← Streamlit dashboard
├── src/
│   ├── __init__.py
│   └── model.py        ← CNN architecture, training, evaluation, preprocessing
├── requirements.txt    ← pinned dependencies
├── run_app.bat         ← one-click Windows launcher
├── artifacts/          ← created after first training
│   ├── cifar10_cnn.keras
│   └── metrics.json
└── README.md
```

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'streamlit'` | Run step 2 above to install deps. |
| `ModuleNotFoundError: No module named 'absl'` | `pip install absl-py` inside the venv. |
| Download stalls / fails | Make sure the machine is online; CIFAR-10 is ~170 MB. |
| Very low accuracy after 3 epochs | Increase epochs in the sidebar (8–15 is reasonable on CPU). |
| `RuntimeError: … Rescaling` | Do **not** divide pixel values before passing to `model.predict()`. `prepare_image()` returns raw 0–255 floats; the model normalises internally. |
| App opens but shows blank page | Wait 10–15 s for Streamlit to compile on first launch. |

---

## The ten CIFAR-10 labels

Airplane · Automobile · Bird · Cat · Deer · Dog · Frog · Horse · Ship · Truck

CIFAR-10 images are only 32 × 32 pixels, so the classifier is an educational demo.  
Predictions on high-resolution, real-world photos can be uncertain.
