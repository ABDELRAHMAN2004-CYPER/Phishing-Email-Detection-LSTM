# Test / Verification Results (actual run)

## Environment
- OS: Windows (win32)
- Python: 3.13.14 (Windows Store)
- TensorFlow (CPU): tensorflow-cpu 2.20.0, Keras 3.16.0
- Other: pandas 3.1.2, scikit-learn 1.10.0, numpy 2.5.5, datasets 5.2.0, matplotlib 3.11.2, streamlit 1.68.0
- TF install note: first attempt failed mid-download due to DNS/network error (147.1 MB / 332.0 MB). Resolved by rerunning with `--resume-retries 10` inside the existing venv; install completed successfully.

## Dataset (Hugging Face: zefang-liu/phishing-email-dataset)
- Raw rows: 18,650 (columns: Unnamed: 0, Email Text, Email Type)
- Null Email Text: 16
- Empty/placeholder text strings: 3
- Duplicates (by Email Text): 1,112 (1,111 by Email Text+Email Type)
- Invalid labels: 0 (only "Safe Email" / "Phishing Email")
- Class distribution (raw): Safe Email 11,322 / Phishing Email 7,328
- Text length: min 1, max 17,036,692 chars

## Cleaning / split (actual)
- After cleaning + dedup + short-text removal: 17,085 rows (1,004 duplicates removed on cleaned text)
- Class distribution (cleaned): Safe 10,664 / Phishing 6,421
- Stratified split (70/15/15, seed=42):
  - Train: 11,959 (Safe 7,464 / Phishing 4,495, phish rate 0.3759)
  - Val:   2,563  (Safe 1,600 / Phishing   963, phish rate 0.3757)
  - Test:  2,563  (Safe 1,600 / Phishing   963, phish rate 0.3757)
- Leakage check: train/val/test cleaned-text overlap = 0 / 0 / 0
- Tokenizer fit: on training data only (`tokenizer.fit_on_texts(X_train)` in `src/train_model.py`).

## Training (actual)
- Model: Embedding(10000,128,input_length=200) -> SpatialDropout1D(0.2) -> LSTM(64, dropout=0.2) -> Dense(32,relu) -> Dropout(0.3) -> Dense(1,sigmoid)
- Loss/optimizer: binary_crossentropy, Adam (default lr)
- Batch/epochs: 64 / 10 max, EarlyStopping(patience=2, restore_best_weights=True) + ModelCheckpoint
- Epochs run: 9 (best val_loss at epoch 7 = 0.0781, val_acc 0.9762)
- Final history value (epoch 9): val_accuracy 0.9754, val_loss 0.0849
- Note: training showed an instability dip at epoch 4 (acc 0.6736 / val_acc 0.6964) then recovered; best checkpoint restored.

## Held-out test metrics (actual, test set n=2563)
- Accuracy: 0.9762
- Precision (Phishing): 0.9708
- Recall (Phishing): 0.9657
- F1 (Phishing): 0.9682
- ROC-AUC: 0.9939
- Confusion matrix: TN=1572, FP=28, FN=33, TP=930
- Classification report:
  - Safe: precision 0.98, recall 0.98, f1 0.98 (support 1600)
  - Phishing: precision 0.97, recall 0.97, f1 0.97 (support 963)

## Inference smoke tests (saved model, actual)
- Legit meeting email -> LEGITIMATE (conf 99.33%, phish_prob 0.67%) flags=[]
- Phishing credential email -> PHISHING (conf 99.14%, phish_prob 99.14%) flags=[urgent, verify, suspended, click here, password, confirm]
- Legit invoice email -> LEGITIMATE (conf 97.08%, phish_prob 2.92%) flags=[]
- Phishing prize email -> PHISHING (conf 99.10%, phish_prob 99.10%) flags=[act now, confirm, limited time, winner, prize, bank]
- Ambiguous password-reset email -> LEGITIMATE (conf 66.21%, phish_prob 33.79%) flags=[password, reset] (borderline/ambiguous case)

Edge cases (raw predict function): empty/short/very-long inputs still return a model output; the Streamlit app rejects empty/too-short (<10 chars) and too-long (>50k chars) inputs.

## Streamlit smoke test
- `streamlit run app/app.py --server.headless true --server.port 8501` started successfully (local URL responded). Process stopped after smoke test.

## Threshold analysis (validation set only, actual)
- th=0.3: acc=0.9754 prec=0.9678 rec=0.9668 f1=0.9673 (fp=31 fn=32)
- th=0.4: acc=0.9750 prec=0.9717 rec=0.9616 f1=0.9666 (fp=27 fn=37)
- th=0.5: acc=0.9762 prec=0.9757 rec=0.9605 f1=0.9681 (fp=23 fn=38)
- th=0.6: acc=0.9766 prec=0.9778 rec=0.9595 f1=0.9686 (fp=21 fn=39)
- th=0.7: acc=0.9754 prec=0.9808 rec=0.9533 f1=0.9668 (fp=18 fn=45)
- Best val F1 at 0.6 (marginal vs 0.5). Default 0.5 retained; test set NOT used for selection.
- Test check (default 0.5): accuracy 0.9761997658993368 (matches saved metric).

## Leakage / near-duplicate audit (actual)
- Exact cleaned-text overlap: train-val 0, train-test 0, val-test 0.
- Normalized overlap: 0/0/0.
- Conflicting labels across splits: 0.
- 60-char prefix overlap (template/boilerplate indicator): train-val 119, train-test 150, val-test 45. Full cleaned texts differ; noted as mild optimism risk.

## Documentation artifacts
- reports/ACADEMIC_REPORT.md
- reports/PRESENTATION.pptx
- reports/DEFENSE_QA.md
- results/audit.json
- results/streamlit_app.png / results/streamlit_app_loaded.png
