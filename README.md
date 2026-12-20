# Phishing Email Detection (LSTM)

A binary phishing-email classifier built with a real LSTM neural network (TensorFlow/Keras, CPU).  
It includes a full pipeline (data prep → training → evaluation) and a Streamlit dashboard for live inference.
## Project Overview

<p align="center">
  <img src="assets/project-overview.jpg" alt="Phishing Email Detection Project Overview" width="850">
</p>

## Application Dashboard

<p align="center">
  <img src="assets/dashboard-showcase.png" alt="Phishing Email Detection Dashboard" width="950">
</p>

## What this project does

- Downloads and cleans the `zefang-liu/phishing-email-dataset` (Hugging Face), then deduplicates it.
- Splits data with stratification: **70% train / 15% validation / 15% test** (no leakage; tokenizer fit on train only).
- Trains an LSTM model: `Embedding → SpatialDropout1D → LSTM → Dense(ReLU) → Dropout → Dense(Sigmoid)`.
- Evaluates on a held-out test set and saves real metrics/plots.
- Serves a Streamlit app that loads the saved model/tokenizer for inference (no training on startup).

## Dashboard

The app lets you paste an email subject/body and returns:
- **Prediction** (PHISHING / LEGITIMATE)
- **Model confidence** and **phishing probability**
- A **supplementary keyword indicator** (simple rule-based list for context, not LSTM explainability)

| Phishing example (detected) | Legitimate example |
|---|---|
| ![Phishing test](assets/test_phishing.png) | ![Safe test](assets/test_safe.png) |

## Test example

**Input (phishing sample):**

> **Subject:** URGENT: Verify your account now  
> **Body:** Dear Customer,  
> Your account has been suspended due to unusual activity. Click the link below immediately to verify your identity and restore access.  
> `http://secure-bank-login.verify-account.com/reset`  
> Failure to confirm within 24 hours will result in permanent account closure.  
> Sincerely, Security Team

**Model output (from saved inference smoke test / app):**

| Sample | Prediction | Confidence | Phishing probability | Flagged keywords (heuristic) |
|---|---|---:|---:|---|
| Urgent account verification | PHISHING | 99.14% | 99.14% | urgent, verify, suspended, click here, password, confirm, account, login, credentials, unusual activity, immediately, locked, verify your |
| Team meeting tomorrow | LEGITIMATE | 99.33% | 0.67% | _(none)_ |
| Password reset requested (ambiguous) | LEGITIMATE | 66.21% | 33.79% | password, reset |

> Confidence is the model's probability for the predicted class (sigmoid) — not a safety guarantee.

## Model architecture

- **Embedding** (vocab 10,000, dim 128, input length 200)
- **SpatialDropout1D** (0.2)
- **LSTM** (64 units, dropout 0.2)
- **Dense** (32, ReLU) + **Dropout** (0.3)
- **Dense** (1, Sigmoid)

Training: Adam + binary cross-entropy, batch 64, max 10 epochs, `EarlyStopping(patience=2, restore_best_weights)`.  
Environment used: `tensorflow-cpu 2.20.0` / Keras 3.16.0 / Python 3.13.14 (CPU).

## Results (held-out test set, n = 2,563)

| Metric | Score |
|---|---:|
| Accuracy | 97.62% |
| Precision (Phishing) | 97.08% |
| Recall (Phishing) | 96.57% |
| F1 (Phishing) | 96.82% |
| ROC-AUC | 99.39% |

**Confusion matrix:** TN = 1572, FP = 28, FN = 33, TP = 930

<details>
<summary>Evaluation plots</summary>

| Confusion matrix | ROC curve |
|---|---|
| ![Confusion matrix](results/confusion_matrix.png) | ![ROC curve](results/roc_curve.png) |

| Accuracy | Loss |
|---|---|
| ![Accuracy curve](results/accuracy_curve.png) | ![Loss curve](results/loss_curve.png) |

![Class distribution](results/class_distribution.png)

</details>

## Dataset

- Source: [`zefang-liu/phishing-email-dataset`](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset) (Hugging Face mirror of mixed phishing/legit corpora: Enron, Ling, CEAS, Nazario, Nigerian, SpamAssassin).
- Raw: **18,650** rows (Safe 11,322 / Phishing 7,328). Removed 16 null texts, 3 empty, 1,112 duplicate texts, 0 invalid labels.
- After cleaning + dedup: **17,085** rows (Safe 10,664 / Phishing 6,421).
- Stratified split (seed 42): train 11,959 / val 2,563 / test 2,563 (phishing rate ~0.376 each). No train/val/test text overlap.

## Project structure

```text
phishing_lstm/
├── app/
│   └── app.py                 # Streamlit dashboard
├── src/
│   ├── prepare_data.py        # download + clean + dedup + split
│   ├── train_model.py         # train LSTM, save model/tokenizer/history
│   ├── evaluate_model.py      # test-set metrics + plots
│   ├── predict.py             # inference helper
│   └── utils.py               # shared config/cleaning
├── assets/                    # dashboard screenshots (for README)
├── data/                      # split_stats.json (CSVs regenerated, gitignored)
├── models/                    # lstm_phishing_model.keras + tokenizer.pkl + history.json
├── results/                   # metrics.json + plots + inference_smoke.json
├── requirements.txt
├── INSTALL.md
└── TEST_RESULTS.md
```

## Run locally (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# (optional) regenerate data / retrain
python src\prepare_data.py
python src\train_model.py
python src\evaluate_model.py

# run the dashboard
streamlit run app\app.py
```

> The repo includes the trained model (`models/`) and evaluation artifacts (`results/`), so you can run the dashboard directly after installing requirements.

## Tech stack

- Python, TensorFlow / Keras (LSTM)
- scikit-learn, pandas, NumPy
- Hugging Face `datasets`
- Streamlit

## Notes / limitations

- Confidence is a sigmoid probability, not a safety guarantee.
- "Suspicious terms" in the app are a keyword heuristic, not LSTM token attribution.
- Trained/evaluated on one public dataset (mixed corpora). Novel phishing styles and real-world distribution shift may reduce performance; legitimate security/reset emails can be borderline.
- Training showed an instability dip at epoch 4 then recovered (best checkpoint saved).
