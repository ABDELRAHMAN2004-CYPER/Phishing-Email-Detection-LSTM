# Phishing Email Detection Using Long Short-Term Memory (LSTM) Neural Networks

**Course:** Artificial Neural Networks (ANN)  
**Project type:** Binary text classification (Phishing vs. Legitimate email)  
**Implementation:** Python / TensorFlow-Keras (CPU-only)  
**Note:** All metrics and figures below come from actual execution (see `results/metrics.json`, `results/audit.json`, `TEST_RESULTS.md`).

---

## 1. Abstract
This project implements a phishing-email detector using a Long Short-Term Memory (LSTM) recurrent neural network. Emails are preprocessed and represented as padded token sequences, then classified as *Phishing* (1) or *Safe/Legitimate* (0). Using the Hugging Face dataset `zefang-liu/phishing-email-dataset` (18,650 raw rows; 17,085 after cleaning/dedup), a stratified 70/15/15 train/validation/test split was used. The trained LSTM achieved, on the untouched held-out test set (n=2,563): Accuracy 0.9762, Precision 0.9708, Recall 0.9657, F1 0.9682, ROC-AUC 0.9939 (confusion matrix: TN=1572, FP=28, FN=33, TP=930). Results are strong on this dataset but subject to dataset-bias and distribution-shift limitations.

## 2. Introduction
Phishing emails impersonate trusted entities to steal credentials or money. Rule-based filters struggle with evolving language; neural sequence models can learn discriminative patterns from text. This project uses an LSTM, an ANN variant designed for sequential data, to classify email text.

## 3. Problem Statement
Given an email's text, predict whether it is phishing or legitimate. The task is supervised binary classification with an imbalanced but manageable class distribution.

## 4. Project Objectives
- Use a genuine LSTM ANN as the core classifier (not classical ML).
- Build a reproducible pipeline: data loading, cleaning, stratified split, training, evaluation.
- Report real metrics on a held-out test set and provide a small working demo app.

## 5. Background and Related Work
Phishing detection has used TF-IDF + classical classifiers (NB/SVM) and deep models (CNN/RNN/LSTM/Transformers). LSTMs (Hochreiter & Schmidhuber, 1997) address vanishing gradients in vanilla RNNs via gated memory. The reference repositories inspected (`PrajwalVijaykumar123/AI-phishing-email-detector`, `zirangu/phishing_email_detection`) both use LSTM ideas; the former was selected as the cleaner base (real tokenizer saving, stratified split, early stopping) and was re-implemented/improved in `phishing_lstm/` with proper 3-way split, dedup, saved artifacts, and verified evaluation.

## 6. Artificial Neural Networks (ANN)
An ANN maps inputs to outputs through layers of weighted units and nonlinear activations, trained by minimizing a loss via gradient-based optimization (backpropagation). Here the network maps a token sequence to a phishing probability.

## 7. Recurrent Neural Networks (RNN)
RNNs process sequences step-by-step, maintaining a hidden state \(h_t\) that summarizes prior context: \(h_t = \phi(W_x x_t + W_h h_{t-1} + b)\). Vanilla RNNs suffer vanishing/exploding gradients over long sequences.

## 8. LSTM Architecture
LSTM adds a cell state \(C_t\) and three gates to control information flow.

Let \(x_t\) be the input at time \(t\), \(h_{t-1}\) previous hidden state, \(C_{t-1}\) previous cell state, \(\sigma\) sigmoid, \(\odot\) element-wise product:

**Forget gate** (what to discard from cell state):  
\(f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)\)

**Input gate** (what new info to store):  
\(i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)\)

**Candidate cell state**:  
\(\tilde{C}_t = \tanh(W_C [h_{t-1}, x_t] + b_C)\)

**Cell state update**:  
\(C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t\)

**Output gate** (what to expose):  
\(o_t = \sigma(W_o [h_{t-1}, x_t] + b_o)\)

**Hidden state update**:  
\(h_t = o_t \odot \tanh(C_t)\)

The sigmoid outputs values in (0,1) (gate open/close); tanh provides (-1,1) candidate content. Backpropagation Through Time (BPTT) unrolls the network over sequence steps to compute gradients.

## 9. Dataset Description
- Source: Hugging Face `zefang-liu/phishing-email-dataset` (mirror of Kaggle "Phishing Email Detection", curated by Subhajournal).
- Raw: 18,650 rows; columns `Unnamed: 0`, `Email Text`, `Email Type`.
- Labels: `Safe Email` (11,322) / `Phishing Email` (7,328). No invalid labels.
- Quality issues (observed): 16 null texts, 3 empty/placeholder strings, 1,112 duplicate texts, text length min 1 / max 17,036,692.

## 10. Data Preprocessing
- Dropped index column; kept `Email Text`, `Email Type`.
- Removed null/empty/placeholder texts; normalized labels to 0/1.
- Cleaned text: lowercase, URL -> `url`, email -> `email`, non-alpha removed, whitespace normalized.
- Removed texts with cleaned length <= 10; deduped on `clean_text` (1,004 removed).
- Result: 17,085 rows (Safe 10,664 / Phishing 6,421).
- Stratified split (seed 42): Train 11,959 (70%) / Val 2,563 (15%) / Test 2,563 (15%); class rate ~0.376 phishing in each split.
- Leakage checks: exact cleaned-text overlap train/val/test = 0/0/0; no conflicting labels across splits. (Note: 60-char prefix overlap exists across splits — 119/150/45 for train-val/train-test/val-test — indicating shared templates/boilerplate; full cleaned texts differ.)

## 11. Proposed Architecture (implemented)
| Layer | Config | Purpose |
|---|---|---|
| Embedding | vocab=10,000, dim=128, input_len=200 | dense token vectors |
| SpatialDropout1D | 0.2 | regularize feature maps |
| LSTM | 64 units, dropout=0.2 | sequence memory |
| Dense | 32, ReLU | nonlinear combination |
| Dropout | 0.3 | regularization |
| Dense | 1, Sigmoid | P(phishing) |

Loss: binary cross-entropy \(L = -[y\log(p) + (1-y)\log(1-p)]\). Optimizer: Adam (default lr). Tokenizer fit on training data only; sequences padded/truncated to length 200.

## 12. Training Methodology
- Environment: Python 3.13.14, tensorflow-cpu 2.20.0 (Keras 3.16.0), CPU-only, Windows.
- Batch 64, max 10 epochs, EarlyStopping(patience=2, restore_best_weights=True), ModelCheckpoint (best val_loss).
- Actual history (9 epochs run; best epoch 7 by val_loss):

| Epoch | loss | val_loss | acc | val_acc |
|---:|---:|---:|---:|---:|
| 1 | 0.6071 | 0.6379 | 0.6400 | 0.6453 |
| 2 | 0.4648 | 0.3249 | 0.7714 | 0.8845 |
| 3 | 0.3028 | 0.3233 | 0.8989 | 0.8966 |
| 4 | 0.5598 | 0.5176 | 0.6736 | 0.6964 |
| 5 | 0.4059 | 0.1740 | 0.8005 | 0.9508 |
| 6 | 0.1971 | 0.1503 | 0.9457 | 0.9536 |
| 7 | 0.0908 | 0.0781 | 0.9782 | 0.9762 |
| 8 | 0.0476 | 0.0881 | 0.9880 | 0.9719 |
| 9 | 0.0287 | 0.0849 | 0.9936 | 0.9754 |

- Instability audit: epoch 4 shows a transient loss/accuracy regression (likely optimizer variance / noisy batches / no gradient clipping). Recovery followed; EarlyStopping+checkpoint preserved best weights (epoch 7).

## 13. Experimental Results (held-out test set, n=2,563)
- Accuracy: 0.9762
- Precision (phishing): 0.9708
- Recall (phishing): 0.9657
- F1 (phishing): 0.9682
- ROC-AUC: 0.9939
- Confusion matrix (rows=true Safe/Phishing, cols=pred Safe/Phishing): TN=1572, FP=28, FN=33, TP=930

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Safe | 0.98 | 0.98 | 0.98 | 1600 |
| Phishing | 0.97 | 0.97 | 0.97 | 963 |

Threshold analysis (validation set only, not test): thresholds 0.3–0.7 gave F1 0.9666–0.9686; best val F1 at 0.6 (0.9686) vs 0.5 (0.9681) — marginal; default 0.5 retained. Test was not used for threshold selection.

## 14. Performance Evaluation
- Metrics verified by recomputation from the confusion matrix (match=True).
- Balanced precision/recall for phishing (FN=33 missed, FP=28 false alarms).
- ROC-AUC 0.9939 indicates strong separation on this split.
- Caution: high scores reflect this dataset; not a guarantee of real-world performance.

## 15. Application Implementation
A Streamlit app (`app/app.py`) loads the saved `.keras` model and `tokenizer.pkl` (no retraining). It accepts subject+body, validates input (rejects empty/very short/very long), outputs PHISHING/LEGITIMATE with confidence and phishing probability, and lists heuristic keyword flags (explicitly labeled as not LSTM attribution). Smoke-tested (HTTP 200 served).

## 16. Limitations
- Dataset bias / distribution shift: mixed public corpora; novel phishing tactics may evade detection.
- Template/prefix overlap exists across splits (full cleaned texts unique) — slight optimism risk.
- Epoch-4 training instability observed; training not fully deterministic across hardware.
- Keyword flags are heuristic, not model explainability.
- No cross-dataset evaluation; no adversarial robustness testing.

## 17. Future Improvements
- Add gradient clipping / lower LR / deterministic TF settings for stability.
- Cross-dataset evaluation and calibration.
- Token-level attribution (integrated gradients) if explainability is required.
- Lightweight transformer baseline for comparison (separately, not replacing LSTM core).

## 18. Conclusion
A genuine LSTM-based ANN was implemented, trained, and verified on a real phishing-email dataset with a clean stratified split. Actual held-out test performance was strong (F1 0.9682, ROC-AUC 0.9939). The deliverable includes reproducible code, saved artifacts, a demo app, and an honest limitations analysis.

## 19. References
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Zefang Liu. *Phishing Email Dataset* (Hugging Face). https://huggingface.co/datasets/zefang-liu/phishing-email-dataset (mirror of Kaggle "Phishing Email Detection" by Subhajournal).
- TensorFlow/Keras documentation. https://www.tensorflow.org/ / https://keras.io/
- Reference repos inspected (not trusted without verification): https://github.com/PrajwalVijaykumar123/AI-phishing-email-detector ; https://github.com/zirangu/phishing_email_detection

## Appendix: Generated artifacts (actual)
- `results/metrics.json`, `results/audit.json`
- `results/accuracy_curve.png`, `results/loss_curve.png`, `results/confusion_matrix.png`, `results/roc_curve.png`, `results/class_distribution.png`
- `results/streamlit_app_loaded.png` (smoke-test screenshot)
- `models/lstm_phishing_model.keras`, `models/tokenizer.pkl`, `models/history.json`
