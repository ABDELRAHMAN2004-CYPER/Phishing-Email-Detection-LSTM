# Install / Run (Windows, PowerShell)

## 1) Environment (CPU-only)
Python 3.13.14 was verified compatible with `tensorflow-cpu` (PyPI classifiers include Python 3.13; latest 2.20+ provides cp313 wheels). Use an isolated venv:

```powershell
cd phishing_lstm
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2) Prepare data (downloads HF dataset)
```powershell
python src\prepare_data.py
```

## 3) Train LSTM
```powershell
python src\train_model.py
```

## 4) Evaluate on held-out test set (real metrics + plots)
```powershell
python src\evaluate_model.py
```

## 5) Run the app
```powershell
streamlit run app\app.py
```

Artifacts:
- `data/` raw + cleaned + train/val/test splits + `split_stats.json`
- `models/lstm_phishing_model.keras` + `models/tokenizer.pkl` + `models/history.json`
- `results/metrics.json` + plots (`accuracy_curve.png`, `loss_curve.png`, `confusion_matrix.png`, `roc_curve.png`, `class_distribution.png`)
