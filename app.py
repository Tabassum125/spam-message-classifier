import json, re, html
import joblib
import pandas as pd
import streamlit as st
from preprocess import clean_text

st.set_page_config(page_title="Spam Shield", page_icon="🛡️")

# ---------- Styling ----------
st.markdown("""
<style>
.hero {background: linear-gradient(135deg, #4f46e5, #7c3aed); padding: 2rem;
       border-radius: 16px; text-align: center; margin-bottom: 1.5rem;}
.hero h1 {color: white; margin: 0;}
.hero p {color: #e0e7ff; margin: .4rem 0 0 0;}
.card {padding: 1.5rem; border-radius: 14px; text-align: center;
       margin: 1rem 0; border: 2px solid;}
.card h2 {margin: 0;}
.card p {margin: .3rem 0 0 0; font-size: 1.1rem;}
.spam {background: #fef2f2; border-color: #ef4444; color: #b91c1c;}
.ham {background: #f0fdf4; border-color: #22c55e; color: #15803d;}
.warn {background: #fffbeb; border-color: #f59e0b; color: #b45309;}
.tag-spam {background:#fee2e2; color:#b91c1c; padding:4px 12px; border-radius:999px;
           margin-right:6px; font-weight:600; display:inline-block;}
.tag-ham {background:#dcfce7; color:#15803d; padding:4px 12px; border-radius:999px;
          margin-right:6px; font-weight:600; display:inline-block;}
.hl {background:#fecaca; color:#7f1d1d; padding:1px 4px; border-radius:4px; font-weight:600;}
.msgbox {padding:1rem; border-radius:10px; border:1px solid #d1d5db; line-height:1.8;}
</style>
""", unsafe_allow_html=True)

# ---------- Load model once ----------
@st.cache_resource
def load_model():
    return joblib.load("model/model.pkl"), joblib.load("model/vectorizer.pkl")

model, vectorizer = load_model()

# ---------- Model prediction ----------
def predict(text):
    """Probability (0 to 1) that the message is spam, from the trained model."""
    vec = vectorizer.transform([clean_text(text)])
    return float(model.predict_proba(vec)[0][1])

# ---------- Rule-based scam signals ----------
SIGNALS = {
    "Contains a link": r"http\S+|www\.|\b\S+\.(?:com|net|org|info|xyz|in)\b",
    "Asks for a payment or fee": r"[$£€₹]\s?\d|\b(pay|payment|fee|refund)\b",
    "Urgent or pressure wording": r"\b(urgent|immediately|expires?|suspended|final notice|last chance|within 24 hours)\b",
    "Asks you to confirm or verify details": r"\b(confirm|verify|update)\b.{0,30}\b(address|account|details|kyc|card|password|identity)\b",
    "Pretends to be a known brand": r"\b(usps|fedex|dhl|amazon|paypal|netflix|irs|bank)\b",
    "Mentions OTP, PIN or password": r"\b(otp|pin|cvv|password)\b",
    "Asks you to keep money or cash ready": r"\b(keep|have|arrange)\b.{0,20}\b(money|cash|payment)\b.{0,15}\bready\b",
}

def scam_signals(text):
    """List of scam warning signs found in the message."""
    return [name for name, pattern in SIGNALS.items()
            if re.search(pattern, text, re.IGNORECASE)]

def final_score(text):
    """Combine the model with the rules (hybrid approach)."""
    prob = predict(text)
    signals = scam_signals(text)
    if len(signals) >= 3:
        prob = max(prob, 0.75)      # many warning signs: treat as spam
    elif len(signals) == 2:
        prob = max(prob, 0.45)      # some warning signs: suspicious
    elif "Asks you to keep money or cash ready" in signals:
        prob = max(prob, 0.45)      # asking for money up front: suspicious
    return prob, signals

def verdict(prob):
    if prob >= 0.70:
        return "Spam"
    if prob >= 0.40:
        return "Suspicious"
    return "Not Spam"

# ---------- Explanation helpers ----------
PRETTY = {"urltoken": "link", "moneytoken": "money amount", "longnumtoken": "long number"}

def explain(text, top_n=8):
    """Find which words pushed the model toward spam or not spam."""
    vec = vectorizer.transform([clean_text(text)])
    names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    scores = [(names[i], vec[0, i] * coefs[i]) for i in vec.nonzero()[1]]
    spam_words = sorted([s for s in scores if s[1] > 0], key=lambda s: -s[1])[:top_n]
    ham_words = sorted([s for s in scores if s[1] < 0], key=lambda s: s[1])[:top_n]
    return spam_words, ham_words

def highlight(text, spam_words):
    """Original message with spam-trigger words highlighted."""
    bad = {w for w, _ in spam_words}
    parts = []
    for token in re.findall(r"\S+|\s+", text):
        safe = html.escape(token)
        parts.append(f'<mark class="hl">{safe}</mark>' if clean_text(token) in bad else safe)
    return "".join(parts).replace("\n", "<br>")

def tags(words, css):
    return " ".join(f'<span class="{css}">{PRETTY.get(w, w)}</span>' for w, _ in words)

# ---------- Sidebar: model scores ----------
with open("model/metrics.json") as f:
    metrics = json.load(f)
st.sidebar.title("📊 Model Performance")
st.sidebar.metric("Accuracy", f"{metrics['accuracy']}%")
st.sidebar.metric("Precision", f"{metrics['precision']}%")
st.sidebar.metric("Recall", f"{metrics['recall']}%")
st.sidebar.metric("F1-Score", f"{metrics['f1']}%")
st.sidebar.caption("Logistic Regression + TF-IDF + scam rules")

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <h1>🛡️ Spam Shield</h1>
  <p>Paste any SMS, email or support message to check if it is spam.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["✉️ Check a Message", "📁 Batch CSV", "ℹ️ About"])

# ---------- Tab 1: single message ----------
with tab1:
    if "msg" not in st.session_state:
        st.session_state.msg = ""

    c1, c2 = st.columns(2)
    if c1.button("🚨 Try a spam example"):
        st.session_state.msg = ("USPS: Your package is waiting for delivery. Confirm your "
                                "address and pay $1.95 shipping fee: suspicious-link.com/usps")
    if c2.button("✅ Try a normal example"):
        st.session_state.msg = "Hey, are we still meeting for lunch tomorrow at 1pm?"

    text = st.text_area("Your message", key="msg", height=150,
                        placeholder="Type or paste a message here...")

    if st.button("🔍 Check Message", type="primary"):
        if not text.strip():
            st.warning("Please enter a message first.")
        else:
            spam_prob, signals = final_score(text)

            if spam_prob >= 0.70:
                css, title, note = "spam", "🚨 SPAM", f"Spam probability: {spam_prob:.1%}"
            elif spam_prob >= 0.40:
                css, title, note = "warn", "⚠️ SUSPICIOUS", f"Spam probability: {spam_prob:.1%}. Be careful"
            else:
                css, title, note = "ham", "✅ NOT SPAM", f"Not-spam probability: {1 - spam_prob:.1%}"

            st.markdown(f'<div class="card {css}"><h2>{title}</h2><p>{note}</p></div>',
                        unsafe_allow_html=True)

            st.write(f"**Spam probability:** {spam_prob:.1%}")
            st.progress(spam_prob)
            st.write(f"**Not spam probability:** {1 - spam_prob:.1%}")
            st.progress(1 - spam_prob)

            if signals:
                st.markdown("**⚠️ Scam warning signs found**")
                for s in signals:
                    st.write("•", s)

            spam_words, ham_words = explain(text)
            st.subheader("🔎 Why this result?")
            if spam_words:
                st.markdown("**Words pushing toward spam**")
                st.markdown(tags(spam_words, "tag-spam"), unsafe_allow_html=True)
                st.markdown("**Your message with trigger words highlighted**")
                st.markdown(f'<div class="msgbox">{highlight(text, spam_words)}</div>',
                            unsafe_allow_html=True)
            if ham_words:
                st.markdown("**Words pushing toward not spam**")
                st.markdown(tags(ham_words, "tag-ham"), unsafe_allow_html=True)

# ---------- Tab 2: batch CSV ----------
with tab2:
    st.write("Upload a CSV file that has a column of messages.")
    file = st.file_uploader("Choose a CSV file", type="csv")
    if file:
        data = pd.read_csv(file, encoding="latin-1")
        column = st.selectbox("Which column has the messages?", data.columns)
        if st.button("Run batch check"):
            probs = [final_score(str(m))[0] for m in data[column]]
            data["Spam Probability"] = [round(p, 3) for p in probs]
            data["Prediction"] = [verdict(p) for p in probs]
            a, b, c = st.columns(3)
            a.metric("Total messages", len(data))
            b.metric("Spam", int((data["Prediction"] == "Spam").sum()))
            c.metric("Suspicious", int((data["Prediction"] == "Suspicious").sum()))
            st.dataframe(data)
            st.download_button("⬇️ Download results",
                               data.to_csv(index=False).encode("utf-8"),
                               "spam_results.csv", "text/csv")

# ---------- Tab 3: about ----------
with tab3:
    st.markdown("""
**How it works**
1. The message is cleaned (lowercase, links and money become marker words, stop words removed, lemmatized).
2. TF-IDF turns the words into numbers.
3. Logistic Regression predicts a spam probability.
4. Rule-based scam signals (links, fees, urgency, brand names) can raise the score for modern scams.

**Dataset:** SMS Spam Collection (UCI / Kaggle) plus a few modern scam examples.

**Limitation:** the dataset is old, so new scam styles can be harder for the model. The rules help cover this.
    """)
    st.image("model/confusion_matrix.png", caption="Confusion matrix on the test set")