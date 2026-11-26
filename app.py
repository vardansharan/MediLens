"""
app.py — Vision Lab · CIFAR-10 Image Classifier
Streamlit dashboard: train, evaluate, and run predictions.
"""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from src.model import (
    CLASS_NAMES,
    MODEL_PATH,
    METRICS_PATH,
    load_model,
    prepare_image,
    read_metrics,
    train_model,
)

# ---------------------------------------------------------------------------
# Page config  (must be the very first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Vision Lab · CIFAR-10 Classifier",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
    :root {
        --ink:#e9eee9; --muted:#8a9990; --lime:#c5f36b;
        --panel:#121a17; --line:#26312b; --bg:#0a100e;
    }
    .stApp { background:var(--bg); color:var(--ink); font-family:'DM Sans',sans-serif; }
    [data-testid="stSidebar"] { background:#0e1512; border-right:1px solid var(--line); }
    [data-testid="stSidebar"] * { color:var(--ink) !important; }
    h1,h2,h3 { font-family:'Space Grotesk',sans-serif; letter-spacing:-.04em; }
    .hero { padding:32px 0 23px; border-bottom:1px solid var(--line); margin-bottom:25px; }
    .eyebrow { font:500 11px 'DM Mono',monospace; letter-spacing:.15em; text-transform:uppercase; color:var(--lime); }
    .metric-label { font:500 11px 'DM Mono',monospace; letter-spacing:.15em; text-transform:uppercase; color:var(--muted); }
    .hero h1 { font-size:46px; line-height:1.03; margin:10px 0 9px; color:#f1f5ef; }
    .hero p, .muted { color:#98a69d; font-size:14px; line-height:1.65; }
    .card { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:19px 21px; margin-bottom:14px; }
    .metric-value { font:600 30px 'Space Grotesk',sans-serif; color:var(--ink); margin-top:7px; }
    .metric-note { font-size:12px; color:var(--muted); margin-top:3px; }
    .section-title { font:600 19px 'Space Grotesk',sans-serif; margin:10px 0 14px; color:var(--ink); }
    .step { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:20px; min-height:145px; }
    .step h3 { font-size:17px; margin:12px 0 5px; }
    .step p { font-size:13px; color:var(--muted); line-height:1.6; margin:0; }
    .stButton > button {
        background:var(--lime); color:#10160e; border:0;
        border-radius:8px; font-weight:700; min-height:44px;
    }
    .stButton > button:hover { background:#d5ff88; color:#10160e; border:0; }
    [data-testid="stFileUploader"] {
        background:#121a17; border:1px dashed #405046;
        border-radius:12px; padding:8px;
    }
    hr { border-color:var(--line); }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Cached model loader (cleared after training)
# ---------------------------------------------------------------------------


@st.cache_resource
def cached_model():
    """Load the saved model once and cache it across reruns."""
    return load_model()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="eyebrow">◉ &nbsp; VISION LAB</div>', unsafe_allow_html=True)
    st.markdown("## Image Classifier")
    st.markdown(
        '<p class="muted">Train a small CNN and teach it to recognise '
        "familiar objects.</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown('<div class="metric-label">DATASET</div>', unsafe_allow_html=True)
    st.markdown("**CIFAR‑10** · 60,000 images")
    st.markdown('<div class="metric-label" style="margin-top:17px">MODEL</div>', unsafe_allow_html=True)
    st.markdown("**Convolutional neural network**")
    st.markdown('<div class="metric-label" style="margin-top:17px">LABELS</div>', unsafe_allow_html=True)
    st.caption("Airplane · Automobile · Bird · Cat · Deer · Dog · Frog · Horse · Ship · Truck")
    st.divider()

    epochs = st.slider("Training epochs", min_value=3, max_value=20, value=8)
    train_clicked = st.button("Train / refresh model", use_container_width=True)
    st.caption("First training downloads CIFAR‑10 (~170 MB) and may take several minutes on CPU.")

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="hero"><div class="eyebrow">LEARN · TRAIN · PREDICT</div>'
    "<h1>Give your images<br>a little intelligence.</h1>"
    "<p>Train a neural network on ten familiar object categories, "
    "then upload an image and explore its predictions.</p></div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

if train_clicked:
    progress_bar = st.progress(0, text="Preparing CIFAR‑10…")
    epoch_note = st.empty()

    def _on_epoch(epoch: int, total: int, acc: float) -> None:
        pct = epoch / total
        progress_bar.progress(pct, text=f"Training · epoch {epoch} of {total}")
        epoch_note.caption(f"Training accuracy so far: {acc:.1%}")

    try:
        with st.spinner("Training your classifier — this may take a few minutes on CPU…"):
            _model, _metrics = train_model(epochs=epochs, on_epoch=_on_epoch)
        st.cache_resource.clear()  # flush cached model so new one loads
        progress_bar.progress(1.0, text="Done!")
        st.success(
            f"✅ Training complete · test accuracy **{_metrics['test_accuracy']:.1%}** "
            f"over {_metrics['epochs_completed']} epoch(s)"
        )
    except OSError as exc:
        st.error(f"**Download error:** {exc}")
        st.info(
            "Make sure the computer is online on the first run so CIFAR‑10 "
            "(~170 MB) can be downloaded automatically by Keras."
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"**Training failed:** {exc}")
        st.info("Check the terminal window for the full traceback.")

# ---------------------------------------------------------------------------
# Load current state (model + metrics)
# ---------------------------------------------------------------------------

metrics = read_metrics()
model = cached_model() if MODEL_PATH.exists() else None

# ---------------------------------------------------------------------------
# First-run / no-model state
# ---------------------------------------------------------------------------

if model is None or metrics is None:
    st.info(
        "👋 **Welcome!** Choose the number of epochs in the sidebar, "
        "then click **Train / refresh model** to get started."
    )
    cols = st.columns(3)
    steps = [
        ("01", "Load the data", "60,000 small colour images, split into training and test sets."),
        ("02", "Learn visual patterns", "A CNN learns shapes and textures from example images."),
        ("03", "Make a prediction", "Upload a photo and inspect the most likely categories."),
    ]
    for col, (num, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f'<div class="step"><div class="eyebrow">STEP {num}</div>'
                f"<h3>{title}</h3><p>{desc}</p></div>",
                unsafe_allow_html=True,
            )
    st.stop()

# ---------------------------------------------------------------------------
# Metric summary cards
# ---------------------------------------------------------------------------


def _metric_card(col, label: str, value: str, note: str) -> None:
    with col:
        st.markdown(
            f'<div class="card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div>'
            f'<div class="metric-note">{note}</div></div>',
            unsafe_allow_html=True,
        )


cards = st.columns(4)
_metric_card(cards[0], "TEST ACCURACY", f"{metrics['test_accuracy']:.1%}", f"{metrics['test_images']:,} unseen images")
_metric_card(cards[1], "EPOCHS RUN", str(metrics["epochs_completed"]), "early stopping may reduce this")
_metric_card(cards[2], "CATEGORIES", "10", "CIFAR‑10 labels")
_metric_card(cards[3], "INPUT SIZE", "32 × 32", "pixels — resize happens automatically")

st.divider()

# ---------------------------------------------------------------------------
# Left column: image upload + prediction
# Left column: image upload + prediction
# ---------------------------------------------------------------------------

left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.markdown('<div class="section-title">Try an image</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="muted">Upload a JPG, PNG, or WEBP. '
        "It is converted to RGB and resized to 32 × 32 before prediction.</p>",
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    if uploaded is not None:
        try:
            raw_bytes = uploaded.read()
            pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            st.error(f"**Could not open image:** {exc}")
            pil_image = None

        if pil_image is not None:
            st.image(pil_image, caption="Uploaded image", use_container_width=True)

            try:
                batch = prepare_image(pil_image)             # (1, 32, 32, 3) float32
                probs = model.predict(batch, verbose=0)[0]   # shape (10,)
                top3 = np.argsort(probs)[::-1][:3]
                best = int(top3[0])

                st.markdown(
                    f'<div class="card"><div class="metric-label">TOP PREDICTION</div>'
                    f'<div class="metric-value">{CLASS_NAMES[best]}</div>'
                    f'<div class="metric-note">{probs[best]:.1%} model confidence</div></div>',
                    unsafe_allow_html=True,
                )

                st.markdown("**Top 3 predictions**")
                for idx in top3:
                    st.progress(float(probs[idx]), text=f"{CLASS_NAMES[idx]} · {probs[idx]:.1%}")

            except Exception as exc:
                st.error(f"**Prediction failed:** {exc}")
                st.info("Try retraining the model or reloading the page.")
    else:
        st.markdown(
            '<div class="card"><p class="muted">'
            "Your image preview and prediction will appear here.</p></div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Right column: training curves, per-class accuracy, confusion matrix
# ---------------------------------------------------------------------------

CHART_BG = "#121a17"
LIME = "#c5f36b"
TEAL = "#72b6a0"
MUTED = "#8a9990"
SPINE = "#26312b"


def _styled_axes(ax, title: str = "") -> None:
    """Apply consistent dark-theme styling to a matplotlib Axes."""
    ax.set_facecolor(CHART_BG)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel(ax.get_xlabel(), color=MUTED, fontsize=9)
    ax.set_ylabel(ax.get_ylabel(), color=MUTED, fontsize=9)
    for spine in ax.spines.values():
        spine.set_color(SPINE)
    ax.grid(alpha=0.12, color="white")
    if title:
        ax.set_title(title, color=MUTED, fontsize=10, pad=8)


with right:
    # --- Training curves ---
    st.markdown('<div class="section-title">Training curves</div>', unsafe_allow_html=True)

    train_acc = metrics["train_accuracy"]
    val_acc = metrics["val_accuracy"]
    train_loss = metrics.get("train_loss", [])
    val_loss = metrics.get("val_loss", [])
    epoch_nums = range(1, len(train_acc) + 1)

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(7, 3), facecolor=CHART_BG)

    # Accuracy subplot
    ax_acc.plot(epoch_nums, train_acc, color=LIME, linewidth=2.5, label="Train")
    ax_acc.plot(epoch_nums, val_acc, color=TEAL, linewidth=2.5, label="Validation")
    ax_acc.set_ylim(0, 1)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.legend(frameon=False, labelcolor="#e9eee9", loc="lower right", fontsize=9)
    _styled_axes(ax_acc, "Accuracy")

    # Loss subplot
    if train_loss and val_loss:
        ax_loss.plot(epoch_nums, train_loss, color=LIME, linewidth=2.5, label="Train")
        ax_loss.plot(epoch_nums, val_loss, color=TEAL, linewidth=2.5, label="Validation")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.legend(frameon=False, labelcolor="#e9eee9", loc="upper right", fontsize=9)
    else:
        ax_loss.text(0.5, 0.5, "No loss data", ha="center", va="center", color=MUTED)
    _styled_axes(ax_loss, "Loss")

    fig.tight_layout(pad=1.5)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # --- Per-class accuracy ---
    st.markdown('<div class="section-title">Accuracy by category</div>', unsafe_allow_html=True)
    class_accuracy = metrics.get("class_accuracy", [])
    if class_accuracy:
        for name, score in zip(CLASS_NAMES, class_accuracy):
            st.progress(float(score), text=f"{name} · {score:.1%}")
    else:
        st.caption("Per-class accuracy not available — retrain the model.")

    # --- Confusion matrix ---
    confusion_data = metrics.get("confusion_matrix")
    if confusion_data:
        st.markdown('<div class="section-title">Confusion matrix</div>', unsafe_allow_html=True)
        cm = np.array(confusion_data, dtype=float)
        # Normalise each row to [0, 1] so colour intensity shows per-class error rates
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.where(row_sums > 0, cm / row_sums, 0.0)

        short_names = [
            "Plane", "Auto", "Bird", "Cat", "Deer",
            "Dog", "Frog", "Horse", "Ship", "Truck",
        ]
        fig_cm, ax_cm = plt.subplots(figsize=(6, 5), facecolor=CHART_BG)
        im = ax_cm.imshow(cm_norm, cmap="YlGn", vmin=0, vmax=1)
        ax_cm.set_xticks(range(10))
        ax_cm.set_yticks(range(10))
        ax_cm.set_xticklabels(short_names, rotation=45, ha="right", color=MUTED, fontsize=8)
        ax_cm.set_yticklabels(short_names, color=MUTED, fontsize=8)
        ax_cm.set_xlabel("Predicted", color=MUTED, fontsize=9)
        ax_cm.set_ylabel("True label", color=MUTED, fontsize=9)
        for spine in ax_cm.spines.values():
            spine.set_color(SPINE)
        plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04).ax.tick_params(
            colors=MUTED, labelsize=8
        )
        fig_cm.tight_layout()
        st.pyplot(fig_cm, use_container_width=True)
        plt.close(fig_cm)

    # --- Test loss card ---
    st.markdown(
        f'<div class="card"><div class="metric-label">TEST LOSS</div>'
        f'<div class="metric-value">{metrics["test_loss"]:.3f}</div>'
        "<div class=\"metric-note\">Lower is better · categorical cross-entropy</div></div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.divider()
st.caption(
    "Educational demo · CIFAR-10 images are tiny (32 × 32 px). "
    "Predictions on high-resolution real-world photos may be uncertain."
)
