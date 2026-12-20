# Defense Q&A (15 technical questions)

**1. Why LSTM instead of a plain RNN?**  
A plain RNN suffers from vanishing/exploding gradients over long sequences, making it hard to learn long-range dependencies. LSTM adds a cell state and forget/input/output gates that control information flow, allowing gradients to pass more stably through time (BPTT).

**2. What does the forget gate do?**  
It computes \(f_t=\sigma(W_f[h_{t-1},x_t]+b_f)\), a vector in (0,1) that decides how much of the previous cell state \(C_{t-1}\) to keep. Values near 0 discard, near 1 retain.

**3. What is the difference between cell state and hidden state?**  
The cell state \(C_t\) is the long-term memory highway updated by gated additions. The hidden state \(h_t=o_t\odot\tanh(C_t)\) is the filtered output exposed to the next step/layers.

**4. Why use sigmoid on the output layer?**  
This is binary classification. Sigmoid maps the logit to (0,1), interpreted as \(P(\text{phishing})\). The decision threshold (default 0.5) converts it to a class.

**5. What loss function did you use and why?**  
Binary cross-entropy: \(L=-[y\log(p)+(1-y)\log(1-p)]\). It penalizes confident wrong predictions and is the standard loss for binary probabilistic classification.

**6. How did you prevent data leakage?**  
Stratified 70/15/15 split first; tokenizer was fit on training text only (`fit_on_texts(X_train)`). Evaluation used an untouched test set. We verified zero exact/normalized cleaned-text overlap across splits and no conflicting labels.

**7. Why stratified splitting?**  
The classes are imbalanced (Safe ~62.4%, Phishing ~37.6%). Stratification preserves the same class proportion in train/val/test, avoiding skewed splits.

**8. What did preprocessing do?**  
Dropped index column, removed null/empty/placeholder rows, normalized labels to 0/1, lowercased, replaced URLs/emails with tokens, removed non-alpha chars, removed very short cleaned texts, and deduped on cleaned text (18,650 -> 17,085).

**9. What happened at epoch 4 and why?**  
Training showed a transient dip (loss 0.5598, val_acc 0.6964) after improving epochs 1-3. Likely causes: optimizer variance/noisy mini-batches and no gradient clipping. It recovered; EarlyStopping+ModelCheckpoint kept the best epoch-7 weights (val_loss 0.0781).

**10. Why not select the threshold on the test set?**  
Choosing a threshold on test data leaks test information into model decisions and inflates reported performance. We analyzed thresholds on the validation set only (best F1 at 0.6 was marginal vs 0.5) and kept default 0.5.

**11. What do your test metrics mean?**  
On held-out test (n=2,563): Accuracy 0.9762, Precision 0.9708, Recall 0.9657, F1 0.9682, ROC-AUC 0.9939. Precision means few false phishing alarms (FP=28); recall means few missed phishing emails (FN=33).

**12. Is 97.6% accuracy "safe to deploy"?**  
No. It's performance on one public mixed corpus. Real phishing evolves (distribution shift), and templates/prefix overlap suggests slight optimism. The app shows confidence as a model estimate, not a safety guarantee.

**13. Why did you keep LSTM as the core instead of BERT/TF-IDF+SVM?**  
The course/project requirement is an ANN/LSTM core. BERT/TF-IDF+SVM can be baselines, but replacing the core would violate the ANN objective.

**14. How are "suspicious terms" produced?**  
By a simple keyword heuristic in the app (e.g., "urgent", "verify"). This is explicitly not LSTM token attribution; true attribution would require methods like integrated gradients.

**15. What would you improve next (technically)?**  
Add gradient clipping/lower LR for stability, test on an external dataset for generalization, calibrate probabilities, and optionally add token-level attribution. I would not replace the verified baseline without evidence.
