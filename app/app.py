import os
import sys
import streamlit as st

# allow running from project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from predict import load_artifacts, predict_email  # noqa: E402

st.set_page_config(
    page_title="Phishing Email Detection",
    page_icon=":material/shield:",
    layout="wide",
)

st.markdown(
    """
<style>
.stApp { background: linear-gradient(180deg, #f7faff 0%, #eef4fb 100%); }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1180px; }
.hero { background: #ffffff; border: 1px solid #d7e3f3; border-radius: 16px; padding: 1.4rem 1.6rem; box-shadow: 0 6px 24px rgba(15, 39, 68, 0.06); margin-bottom: 1rem; }
.hero-title { font-size: 2rem; font-weight: 700; color: #0f2744; margin: 0; line-height: 1.2; }
.hero-sub { color: #3d5f85; font-size: 1.02rem; margin-top: 0.35rem; }
.status-pill { display: inline-block; background: #ecf8f1; color: #1a7a52; border: 1px solid #bfe6d1; padding: 0.28rem 0.7rem; border-radius: 999px; font-size: 0.86rem; font-weight: 600; }
.result-card { border-radius: 16px; padding: 1.25rem 1.3rem; margin: 0.5rem 0 1rem 0; box-shadow: 0 6px 20px rgba(15,39,68,0.06); }
.result-phish { background: #fff6f6; border: 1px solid #f2c9cd; }
.result-safe { background: #f4fbf7; border: 1px solid #cce8d8; }
.result-label { font-size: 1.6rem; font-weight: 800; margin: 0.1rem 0 0.2rem 0; letter-spacing: 0.02em; }
.phish { color: #c73745; }
.safe { color: #1a7a52; }
.muted { color: #4f6785; font-size: 0.95rem; }
.section-note { color: #5a7190; font-size: 0.88rem; }
</style>
""",
    unsafe_allow_html=True,
)

# Header
st.markdown(
    """
<div class="hero">
  <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap;">
    <div style="display:flex; gap:0.9rem; align-items:flex-start;">
      <div style="font-size:2rem; line-height:1; background:#eaf2ff; color:#1a73e8; border-radius:12px; padding:0.55rem 0.7rem; border:1px solid #d4e4fb;">&#128737;</div>
      <div>
        <p class="hero-title">Phishing Email Detection</p>
        <div class="hero-sub">AI-Powered Email Security | LSTM Deep Learning</div>
      </div>
    </div>
    <div class="status-pill">&#9679; Detection engine ready</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_artifacts():
    return load_artifacts()


load_error = None
model = tokenizer = None
try:
    model, tokenizer = get_artifacts()
except Exception as e:
    load_error = str(e)

if load_error:
    st.error(f"Could not load the detection engine: {load_error}")
    st.info("Run training first: `python src/prepare_data.py` then `python src/train_model.py`")
    st.stop()

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    with st.container(border=True):
        st.subheader("Analyze an email", anchor=False)
        st.caption("Paste the email content below. The LSTM model evaluates the message text and estimates phishing risk.")
        subject = st.text_input("Email subject (optional)", placeholder="e.g., Urgent: verify your account now")
        body = st.text_area(
            "Email body",
            height=260,
            placeholder="Paste the full email body here, including any message text you want the model to analyze...",
        )
        analyze = st.button("Analyze Email", type="primary", width="stretch")

    if analyze:
        text = (subject or "").strip() + "\n" + (body or "").strip()
        if len(text.strip()) < 10:
            st.warning("Please enter an email subject/body (at least a few words).")
        elif len(text) > 50000:
            st.warning("Input is very long. Please paste a shorter email (under 50k characters).")
        else:
            with st.spinner("Analyzing email with the LSTM model..."):
                result = predict_email(text, model, tokenizer)
            st.session_state["last_result"] = result
            st.session_state["last_input"] = {"subject": subject, "body": body}

with right:
    with st.container(border=True):
        st.subheader("Detection result", anchor=False)
        result = st.session_state.get("last_result")
        if not result:
            st.info("No analysis yet. Enter an email and select **Analyze Email** to see the result.")
            st.markdown('<p class="section-note">The result will show the predicted class, confidence, and a supplementary keyword indicator.</p>', unsafe_allow_html=True)
        else:
            label = result["label"]
            confidence = float(result["confidence"])
            phish_prob = float(result["phishing_probability"])
            is_phish = label == "PHISHING"
            card_class = "result-phish" if is_phish else "result-safe"
            label_class = "phish" if is_phish else "safe"
            icon = "&#9888;" if is_phish else "&#10003;"
            explanation = (
                "This message shows patterns commonly associated with phishing. Avoid clicking links, opening attachments, or sharing credentials."
                if is_phish
                else "This message looks legitimate based on patterns learned by the model. Still verify unexpected requests through a trusted channel."
            )
            st.markdown(
                f"""
<div class="result-card {card_class}">
  <div class="muted">Prediction</div>
  <div class="result-label {label_class}">{icon} {label}</div>
  <div class="muted">{explanation}</div>
</div>
""",
                unsafe_allow_html=True,
            )

            m1, m2 = st.columns(2)
            m1.metric("Model confidence", f"{confidence:.2f}%")
            m2.metric("Phishing probability", f"{phish_prob:.2f}%")
            st.progress(min(max(confidence / 100.0, 0.0), 1.0), text=f"Confidence: {confidence:.2f}%")
            st.caption("Confidence is the model's estimated probability for the predicted class (not a safety guarantee).")

            st.markdown("**Suspicious keyword indicator (supplementary heuristic)**")
            st.caption("These keywords are matched by a simple rule-based list for context. They are not an explanation produced by the LSTM model.")
            if result["suspicious_terms"]:
                st.markdown(" ".join(f"`{t}`" for t in result["suspicious_terms"]))
            else:
                st.markdown("_No heuristic keywords flagged._")

            with st.expander("Preprocessed text preview"):
                st.code(result["cleaned_preview"] or "(empty after cleaning)")

st.divider()
st.subheader("Model performance (held-out test set)", anchor=False)
st.caption("Metrics below are from the saved model's evaluation on an untouched test split (n=2,563). They are not live operational statistics.")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Accuracy", "97.62%", border=True)
k2.metric("Precision", "97.08%", border=True)
k3.metric("Recall", "96.57%", border=True)
k4.metric("F1-Score", "96.82%", border=True)
k5.metric("ROC-AUC", "99.39%", border=True)

with st.expander("About this demo"):
    st.markdown(
        """
- **Model:** LSTM neural network (TensorFlow/Keras), trained on the `zefang-liu/phishing-email-dataset`.
- **Evaluation:** Stratified held-out test set (2,563 emails). Metrics shown above are from that evaluation.
- **Limitations:** Performance reflects this dataset; novel phishing tactics may evade detection. Use as a decision aid, not a sole security control.
"""
    )

st.caption("Phishing Email Detection | LSTM ANN project demo | Confidence is a model estimate, not a guarantee.")
