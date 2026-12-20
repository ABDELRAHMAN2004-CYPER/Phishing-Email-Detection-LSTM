"""
Inference helper: loads model+tokenizer and predicts a single email.
"""
import os
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import MODEL_PATH, TOKENIZER_PATH, MAX_LEN, clean_text

SUSPICIOUS_TERMS = [
    "urgent", "verify", "suspended", "click here", "act now", "password",
    "confirm", "account", "limited time", "winner", "prize", "bank",
    "security alert", "update your", "login", "credentials", "wire transfer",
    "gift card", "social security", "unusual activity", "immediately",
    "expire", "locked", "reset", "verify your", "unauthorized",
]


def load_artifacts(model_path=MODEL_PATH, tokenizer_path=TOKENIZER_PATH):
    if not os.path.exists(model_path) or not os.path.exists(tokenizer_path):
        raise FileNotFoundError(
            f"Model/tokenizer not found. Train first.\nExpected: {model_path} and {tokenizer_path}"
        )
    model = load_model(model_path)
    with open(tokenizer_path, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


def predict_email(text, model, tokenizer):
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    prob = float(model.predict(padded, verbose=0)[0][0])  # P(phishing)
    label = "PHISHING" if prob >= 0.5 else "LEGITIMATE"
    confidence = prob if label == "PHISHING" else 1 - prob
    lower = str(text).lower()
    flags = [t for t in SUSPICIOUS_TERMS if t in lower]
    return {
        "label": label,
        "confidence": round(confidence * 100, 2),
        "phishing_probability": round(prob * 100, 2),
        "suspicious_terms": flags,
        "cleaned_preview": cleaned[:300],
    }

