import os
import re
import pickle
import hashlib
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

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


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


model_path = resolve_artifact_path("ANN.pkl")
if not model_path:
    raise FileNotFoundError(f"Could not find ANN.pkl in {BASE_DIR}. Files: {os.listdir(BASE_DIR)}")

ann_model = load_pickle(model_path)

vectorizer_path = resolve_artifact_path("vectorizer.pkl")
vectorizer = load_pickle(vectorizer_path) if vectorizer_path else None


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
    """Deterministic fallback feature extractor when vectorizer.pkl is not available."""
    words = re.findall(r"[a-zA-Z0-9']+", review.lower())
    vec = np.zeros(n_features, dtype=np.float32)

    if not words:
        return vec.reshape(1, -1)

    for w in words:
        digest = hashlib.md5(w.encode("utf-8")).digest()
        idx = digest[0] % n_features
        val = (digest[1] / 255.0) + 0.1
        vec[idx] += val

    # Normalize so feature magnitudes stay bounded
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


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ANN Review Sentiment Analyzer</title>
  <style>
    :root {
      --bg-base: #050a14;
      --bg-surface: #0b1324;
      --bg-elevated: #080e1b;
      --border-subtle: #192b4a;
      --border-focus: #3b82f6;
      --primary: #2563eb;
      --primary-hover: #3b82f6;
      --primary-glow: rgba(37, 99, 235, 0.28);
      --text-primary: #f8fafc;
      --text-secondary: #94a3b8;
      --pos-color: #38bdf8;
      --neg-color: #f87171;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at 50% 0%, #10254c 0%, var(--bg-base) 62%);
      color: var(--text-primary);
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }

    .card {
      width: 100%;
      max-width: 650px;
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: 18px;
      padding: 32px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.7);
    }

    .tag {
      display: inline-block;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #60a5fa;
      background: rgba(37, 99, 235, 0.14);
      border: 1px solid rgba(96, 165, 250, 0.3);
      padding: 5px 12px;
      border-radius: 999px;
      margin-bottom: 14px;
    }

    h1 {
      font-size: 28px;
      font-weight: 700;
      letter-spacing: -0.02em;
      margin-bottom: 8px;
    }

    .description {
      font-size: 14px;
      line-height: 1.55;
      color: var(--text-secondary);
      margin-bottom: 24px;
    }

    label {
      display: block;
      font-size: 13px;
      font-weight: 600;
      color: #cbd5e1;
      margin-bottom: 8px;
    }

    textarea {
      width: 100%;
      min-height: 135px;
      background: var(--bg-elevated);
      color: var(--text-primary);
      border: 1px solid var(--border-subtle);
      border-radius: 12px;
      padding: 14px;
      font-size: 15px;
      line-height: 1.5;
      resize: vertical;
      outline: none;
      transition: border-color 0.2s, box-shadow 0.2s;
    }

    textarea:focus {
      border-color: var(--border-focus);
      box-shadow: 0 0 0 3px var(--primary-glow);
    }

    .submit-btn {
      margin-top: 16px;
      width: 100%;
      padding: 14px 20px;
      border: none;
      border-radius: 12px;
      background: linear-gradient(135deg, #1d4ed8, var(--primary));
      color: #ffffff;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      transition: transform 0.15s, box-shadow 0.2s, background 0.2s;
    }

    .submit-btn:hover {
      background: linear-gradient(135deg, var(--primary), var(--primary-hover));
      box-shadow: 0 10px 26px var(--primary-glow);
      transform: translateY(-1px);
    }

    .submit-btn:active {
      transform: translateY(0);
    }

    .result-panel {
      margin-top: 24px;
      background: var(--bg-elevated);
      border: 1px solid var(--border-subtle);
      border-radius: 14px;
      padding: 20px;
    }

    .result-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 14px;
    }

    .result-title {
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--text-secondary);
    }

    .badge {
      font-size: 14px;
      font-weight: 700;
      padding: 6px 14px;
      border-radius: 999px;
    }

    .badge-positive {
      color: var(--pos-color);
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.35);
    }

    .badge-negative {
      color: var(--neg-color);
      background: rgba(248, 113, 113, 0.12);
      border: 1px solid rgba(248, 113, 113, 0.35);
    }

    .stats-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 12px;
    }

    .stat-box {
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: 10px;
      padding: 12px 14px;
    }

    .stat-label {
      font-size: 12px;
      color: var(--text-secondary);
      margin-bottom: 4px;
    }

    .stat-value {
      font-size: 21px;
      font-weight: 700;
      color: var(--text-primary);
    }

    .meter-track {
      width: 100%;
      height: 10px;
      background: #101e36;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 16px;
    }

    .meter-fill {
      height: 100%;
      background: linear-gradient(90deg, #1d4ed8, #38bdf8);
      border-radius: 999px;
      transition: width 0.35s ease;
    }

    .quote {
      margin-top: 14px;
      font-size: 13px;
      color: var(--text-secondary);
      word-break: break-word;
    }

    .note {
      margin-top: 10px;
      font-size: 12px;
      color: #64748b;
    }

    .error-msg {
      margin-top: 18px;
      padding: 14px;
      border-radius: 10px;
      background: rgba(248, 113, 113, 0.12);
      border: 1px solid rgba(248, 113, 113, 0.35);
      color: var(--neg-color);
      font-size: 14px;
    }
  </style>
</head>
<body>
  <div class="card">
    <span class="tag">ANN Sentiment Model</span>
    <h1>Review Sentiment Analyzer</h1>
    <p class="description">
      Enter a review below to get its sentiment classification and predicted score from your ANN model.
    </p>

    <form method="POST" action="/">
      <label for="review">Your Review</label>
      <textarea
        id="review"
        name="review"
        placeholder="Write or paste a review here..."
        required
      >{{ review_text or "" }}</textarea>
      <button type="submit" class="submit-btn">Predict Sentiment & Score</button>
    </form>

    {% if error %}
      <div class="error-msg">{{ error }}</div>
    {% endif %}

    {% if result %}
      <div class="result-panel">
        <div class="result-top">
          <span class="result-title">Analysis Result</span>
          <span class="badge {{ 'badge-positive' if result.sentiment == 'Positive' else 'badge-negative' }}">
            {{ result.sentiment }}
          </span>
        </div>

        <div class="stats-grid">
          <div class="stat-box">
            <div class="stat-label">Sentiment Score (0.0 – 1.0)</div>
            <div class="stat-value">{{ result.score }}</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Prediction Confidence</div>
            <div class="stat-value">{{ result.confidence }}%</div>
          </div>
        </div>

        <div class="meter-track" title="Sigmoid output score">
          <div class="meter-fill" style="width: {{ (result.score * 100) | round(1) }}%;"></div>
        </div>

        <p class="quote"><strong>Review:</strong> "{{ review_text }}"</p>
        {% if result.used_fallback %}
          <p class="note">Using fallback 10-feature text encoder (vectorizer.pkl not found).</p>
        {% endif %}
      </div>
    {% endif %}
  </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    review_text = ""
    result = None
    error = None

    if request.method == "POST":
        review_text = (request.form.get("review") or "").strip()
        if not review_text:
            error = "Please enter a review before clicking Predict."
        else:
            try:
                sentiment, score, confidence = predict_review(review_text)
                result = {
                    "sentiment": sentiment,
                    "score": score,
                    "confidence": confidence,
                    "used_fallback": vectorizer is None,
                }
            except Exception as exc:
                error = f"Error running prediction: {exc}"

    return render_template_string(
        HTML_TEMPLATE,
        review_text=review_text,
        result=result,
        error=error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
