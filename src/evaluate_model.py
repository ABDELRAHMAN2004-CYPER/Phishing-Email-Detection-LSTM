"""
Evaluate trained LSTM on held-out test set. Saves metrics.json and plots.
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import DATA_DIR, RESULTS_DIR, MODEL_PATH, TOKENIZER_PATH, MAX_LEN


def load_artifacts():
    model = load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


def plot_confusion_matrix(cm, out_path):
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix (Test Set)")
    plt.colorbar()
    ticks = [0, 1]
    labels = ["Safe (0)", "Phishing (1)"]
    plt.xticks(ticks, labels, rotation=20)
    plt.yticks(ticks, labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_roc(y_true, y_prob, out_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Test Set)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return auc


def plot_class_distribution(train_df, val_df, test_df, out_path):
    labels = ["Safe (0)", "Phishing (1)"]
    counts = {
        "Train": [int((train_df["label"] == 0).sum()), int((train_df["label"] == 1).sum())],
        "Val": [int((val_df["label"] == 0).sum()), int((val_df["label"] == 1).sum())],
        "Test": [int((test_df["label"] == 0).sum()), int((test_df["label"] == 1).sum())],
    }
    x = np.arange(len(labels))
    width = 0.25
    plt.figure(figsize=(7, 4))
    for i, (split, vals) in enumerate(counts.items()):
        plt.bar(x + i * width, vals, width, label=split)
    plt.xticks(x + width, labels)
    plt.ylabel("Count")
    plt.title("Class Distribution by Split")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model, tokenizer = load_artifacts()

    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))

    X_test = test_df["clean_text"].astype(str)
    y_test = test_df["label"].astype(int).values

    X_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=MAX_LEN, padding="post", truncating="post")
    y_prob = model.predict(X_seq, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Safe", "Phishing"], output_dict=True)
    auc = roc_auc_score(y_test, y_prob)

    metrics = {
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(auc),
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        "classification_report": report,
    }

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(cm, os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    plot_roc(y_test, y_prob, os.path.join(RESULTS_DIR, "roc_curve.png"))
    plot_class_distribution(train_df, val_df, test_df, os.path.join(RESULTS_DIR, "class_distribution.png"))

    print("=== Test Set Metrics (held-out) ===")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))
    print(f"Saved metrics/plots to {RESULTS_DIR}")


if __name__ == "__main__":
    main()

