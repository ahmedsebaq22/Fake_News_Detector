import json
import pickle
from pathlib import Path
import re
import streamlit as st
import random
from tensorflow.keras.models import load_model

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"


@st.cache_resource
def load_artifacts():
    config_path = ARTIFACTS_DIR / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    with open(ARTIFACTS_DIR / "tfidf_vectorizer.pkl", "rb") as f:
        tfidf_vectorizer = pickle.load(f)

    with open(ARTIFACTS_DIR / "lr_model.pkl", "rb") as f:
        lr_model = pickle.load(f)

    with open(ARTIFACTS_DIR / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    lstm_model = load_model(ARTIFACTS_DIR / "lstm_model.keras")

    return config, tfidf_vectorizer, lr_model, tokenizer, lstm_model

from tensorflow.keras.preprocessing.sequence import pad_sequences

def contains_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text))

def prepare_tfidf_input(text: str, tfidf_vectorizer):
    return tfidf_vectorizer.transform([text])


def prepare_lstm_input(text: str, tokenizer, config: dict):
    max_len = config.get("max_len", 543)
    sequences = tokenizer.texts_to_sequences([text])
    return pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")

def predict_news(text: str, config: dict, tfidf_vectorizer, lr_model, tokenizer, lstm_model):
    threshold = config.get("threshold", 0.5)

    x_tfidf = prepare_tfidf_input(text, tfidf_vectorizer)
    lr_prob = float(lr_model.predict_proba(x_tfidf)[0][1])

    x_lstm = prepare_lstm_input(text, tokenizer, config)
    lstm_prob = float(lstm_model.predict(x_lstm, verbose=0)[0][0])

    lr_pred = "Real" if lr_prob >= threshold else "Fake"
    lstm_pred = "Real" if lstm_prob >= threshold else "Fake"

    return {
        "lr_label": lr_pred,
        "lr_prob": lr_prob,
        "lstm_label": lstm_pred,
        "lstm_prob": lstm_prob,
    }


REAL_SAMPLES = [
    "WASHINGTON (Reuters) - The U.S. Federal Reserve kept interest rates unchanged on Wednesday as policymakers signaled they are awaiting further evidence that inflation is moving sustainably toward their 2 percent target.",
    "LONDON (Reuters) - Britain's economy grew faster than expected in the first quarter of the year, boosted by strong performance in the services sector and higher household spending, official data showed on Friday.",
    "GENEVA (Reuters) - The World Health Organization urged countries on Tuesday to strengthen routine immunization programs after global vaccination rates showed uneven recovery following recent supply chain disruptions.",
    "BRUSSELS (Reuters) - European Union energy ministers agreed on Monday to extend voluntary gas demand reduction targets through next winter to safeguard regional storage levels against potential supply shocks.",
    "NEW YORK (Reuters) - Major technology shares rose on Thursday after several semiconductor manufacturers reported stronger-than-anticipated quarterly revenue driven by increased enterprise cloud investment.",
    "TOKYO (Reuters) - Japan's central bank maintained its ultra-low interest rate policy on Friday while revising its core consumer inflation forecast slightly upward for the current fiscal year.",
    "OTTAWA (Reuters) - Canada's parliament passed a new bill on Wednesday aimed at expanding federal funding for clean energy infrastructure and electric vehicle battery manufacturing plants.",
    "BERLIN (Reuters) - German industrial output edged higher last month, supported by a rebound in automotive production and steady export orders from neighboring European markets."
]

FAKE_SAMPLES = [
    "BREAKING: Scientists finally admit that drinking 5 cups of coffee every morning completely cures all types of cancer within 48 hours, doctors are furious this secret leaked!",
    "SHOCKING REPORT: Secret documents prove that putting your smartphone inside the microwave for 10 seconds charges the battery to 100 percent instantly!",
    "EXPOSED: Leaked memo reveals that the government is planning to ban all private cars by next Tuesday and force citizens to use electric scooters everywhere!",
    "UNBELIEVABLE: Billionaire tech CEO announces he is giving away 50,000 dollars to every person who shares this post before midnight tonight!",
    "BOMBSHELL: Doctors hate this one weird kitchen spice that melts away 30 pounds of body fat overnight without any diet or exercise!",
    "ALERT: NASA insiders confirm that a giant asteroid made of pure gold will land in the Pacific Ocean this weekend and make everyone on Earth rich!",
    "EXCLUSIVE: Secret underground city discovered beneath the Sahara Desert with advanced alien technology hidden from the public for centuries!",
    "WAKE UP PEOPLE: Drinking tap water on Mondays has been secretly proven to erase your short-term memory, mainstream media refuses to report this!"
]

if "news_input" not in st.session_state:
    st.session_state["news_input"] = ""

def pick_new_sample(samples_list):
    current_text = st.session_state.get("news_input", "")
    candidates = [s for s in samples_list if s != current_text]
    st.session_state["news_input"] = random.choice(candidates)
with st.sidebar:
    st.header("About This App")
    st.write(
        "This tool analyzes English news text using two models to evaluate "
        "writing and credibility patterns."
    )

    st.divider()

    st.subheader("Try Sample News")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("Load True Sample", use_container_width=True):
            pick_new_sample(REAL_SAMPLES)
    with col_s2:
        if st.button("Load Fake Sample", use_container_width=True):
            pick_new_sample(FAKE_SAMPLES)

    st.divider()

    st.subheader("Models Used")
    st.markdown(
        "- **Logistic Regression (TF-IDF):** Evaluates word importance and statistical frequency.\n"
        "- **LSTM Deep Learning:** Captures word sequence and sentence context."
    )

    st.divider()

    st.caption(
        "⚠️ English text only. Evaluates text patterns, not real-world fact accuracy."
    )

st.write('## Welcome !')
st.write(' Doubtful about a claim and need to verify it? This app is here to help.')
st.write('# Fake News Detection App ⚠️')

config, tfidf_vectorizer, lr_model, tokenizer, lstm_model = load_artifacts()

news_text = st.text_area(
    "News Text",
    key="news_input",
    placeholder="Paste or type the news article/headline here...",
    height=180
)
if st.button("Analyze News"):
    if not news_text.strip():
        st.warning("Please enter some news text first.", icon="⚠️")
    elif contains_arabic(news_text):
        st.warning("Arabic language is not supported yet. Please enter the news text in English.", icon="⚠️")
    else:

        res = predict_news(news_text, config, tfidf_vectorizer, lr_model, tokenizer, lstm_model)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Logistic Regression (TF-IDF)")
            st.write(f"**Prediction:** {res['lr_label']}")
            st.write(f"**Probability Score:** `{res['lr_prob']:.4f}`")

        with col2:
            st.subheader("LSTM Deep Learning")
            st.write(f"**Prediction:** {res['lstm_label']}")
            st.write(f"**Probability Score:** `{res['lstm_prob']:.4f}`")

        st.divider()
        st.caption(
            "⚠️ **Disclaimer:** This application evaluates text patterns and language quality, not the factual truth of the news."
        )
