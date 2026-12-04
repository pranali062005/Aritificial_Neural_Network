import os
import re
import pickle
import hashlib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="ANN Review Sentiment Analyzer",
    page_icon="📊",
    layout="centered",
)

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at 50% 0%, #10254c 0%, #050a14 62%);
        color: #f8fafc;
      }
      .result-card {
        background: #080e1b;
        border: 1px solid #192b4a;
        border-radius: 14px;
        padding: 20px;
        margin-top: 16px;
      }
      .badge-pos {
        display: inline-block;
        color: #38bdf8;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 5px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 14px;
      }
      .badge-neg {
        display: inline-block;
        color: #f87171;
        background: rgba(248, 113, 113, 0.12);
        border: 1px solid rgba(248, 113, 113, 0.35);
        padding: 5px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 14px;
      }
      .metric-box {
        background: #0b1324;
        border: 1px solid #192b4a;
        border-radius: 10px;
        padding: 12px 14px;
      }
      .metric-label {
        font-size: 12px;
        color: #94a3b8;
        margin-bottom: 4px;
      }
      .metric-value {
        font-size: 21px;
        font-weight: 700;
        color: #f8fafc;
      }
      .quote-text {
        margin-top: 12px;
        font-size: 13px;
        color: #94a3b8;
        word-break: break-word;
      }
      div.stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #1d4ed8, #2563eb);
        color: #ffffff;
        border: none;
        border-radius: 12px;
        padding: 12px 20px;
        font-weight: 600;
      }
      div.stButton > button:hover {
        background: linear-gradient(135deg, #2563eb, #3b82f6);
        color: #ffffff;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_artifact_path(filename: str) -> str | None:
    candidates = [
        os.path.join(BASE_DIR, filename),
        os.path.join(os.getcwd(), filename),
        os.path.join(BASE_DIR, "models", filename),
        os.path.join(BASE_DIR, "artifacts", filename),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path

    target_lower = filename.lower()
    for root, _, files in os.walk(BASE_DIR):
        for f in files:
            if f.lower() == target_lower:
                return os.path.join(root, f)
    return None


@st.cache_resource
def load_artifacts():
    model_path = resolve_artifact_path("ANN.pkl")
    if not model_path:
        raise FileNotFoundError(
            f"Could not find ANN.pkl in {BASE_DIR}. Files: {os.listdir(BASE_DIR)}"
        )

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    vec_path = resolve_artifact_path("vectorizer.pkl")
    vec = None
    if vec_path:
        with open(vec_path, "rb") as f:
            vec = pickle.load(f)

    return model, vec


ann_model, vectorizer = load_artifacts()


def get_expected_feature_count() -> int:
    try:
        if hasattr(ann_model, "input_shape") and ann_model.input_shape:
            dim = ann_model.input_shape[-1]
            if isinstance(dim, (int, np.integer)) and dim > 0:
                return int(dim)
    except Exception:
        pass
    return 10


def fallback_text_to_features(review: str, n_features: int = 10) -> np.ndarray:
    words = re.findall(r"[a-zA-Z0-9']+", review.lower())
    vec = np.zeros(n_features, dtype=np.float32)

    if not words:
        return vec.reshape(1, -1)

    for w in words:
        digest = hashlib.md5(w.encode("utf-8")).digest()
        idx = digest[0] % n_features
        val = (digest[1] / 255.0) + 0.1
        vec[idx] += val

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm

    return vec.reshape(1, -1)


def prepare_features(review: str) -> np.ndarray:
    expected_dim = get_expected_feature_count()

    if vectorizer is not None:
        transformed = vectorizer.transform([review])
        arr = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
        arr = arr.astype(np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        if arr.shape[1] > expected_dim:
            arr = arr[:, :expected_dim]
        elif arr.shape[1] < expected_dim:
            arr = np.pad(arr, ((0, 0), (0, expected_dim - arr.shape[1])), mode="constant")
        return arr

    return fallback_text_to_features(review, n_features=expected_dim)


def predict_review(review: str):
    X = prepare_features(review)
    preds = ann_model.predict(X, verbose=0)
    score = float(np.squeeze(preds))
    score = max(0.0, min(1.0, score))

    if score >= 0.5:
        sentiment = "Positive"
        confidence = score * 100.0
    else:
        sentiment = "Negative"
        confidence = (1.0 - score) * 100.0

    return sentiment, round(score, 4), round(confidence, 2)


st.markdown(
    "<span style='color:#60a5fa;font-size:12px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;'>ANN Sentiment Model</span>",
    unsafe_allow_html=True,
)
st.title("Review Sentiment Analyzer")
st.caption("Enter a review below to inspect its predicted sentiment and model score.")

review_input = st.text_area(
    "Customer Review",
    height=135,
    placeholder="Type or paste a review here...",
)

if st.button("Predict Sentiment & Score"):
    cleaned = (review_input or "").strip()
    if not cleaned:
        st.error("Please enter a review before clicking Predict.")
    else:
        with st.spinner("Analyzing review..."):
            sentiment, score, confidence = predict_review(cleaned)

        badge_class = "badge-pos" if sentiment == "Positive" else "badge-neg"
        st.markdown(
            f"""
            <div class="result-card">
              <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:14px;">
                <span style="font-size:12px;font-weight:700;letter-spacing:0.06em;color:#94a3b8;">ANALYSIS RESULT</span>
                <span class="{badge_class}">{sentiment}</span>
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
                <div class="metric-box">
                  <div class="metric-label">Sentiment Score (0.0 – 1.0)</div>
                  <div class="metric-value">{score}</div>
                </div>
                <div class="metric-box">
                  <div class="metric-label">Prediction Confidence</div>
                  <div class="metric-value">{confidence}%</div>
                </div>
              </div>
              <p class="quote-text"><strong>Review:</strong> "{cleaned}"</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(score)

        if vectorizer is None:
            st.caption("Note: Using fallback 10-feature text encoder since vectorizer.pkl was not found.")
