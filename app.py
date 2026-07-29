# Fake Review Detection System - Streamlit App

import os
import re
import string
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
from PIL import Image

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

# Page Config
st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
css = """
<style>
html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}
.main-header {
    background: #0D1B2A;
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    text-align: center;
    border-left: 6px solid #0A9396;
}
.main-header h1 {
    color: #ffffff;
    font-size: 2.2rem;
    margin: 0;
}
.main-header p {
    color: #94A3B8;
    margin: 0.5rem 0 0;
    font-size: 1rem;
}
.result-card {
    padding: 1.5rem 2rem;
    border-radius: 14px;
    margin-top: 1.5rem;
    font-size: 1.4rem;
    font-weight: 700;
    text-align: center;
}
.fake-card    { background: #fff0f0; border: 2px solid #e74c3c; color: #c0392b; }
.genuine-card { background: #f0fff4; border: 2px solid #2ecc71; color: #1a7a42; }
.metric-box {
    background: #f8f9ff;
    border: 1px solid #e0e4f5;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-box h3 { margin: 0; font-size: 1.8rem; color: #0D1B2A; }
.metric-box p  { margin: 0; font-size: 0.85rem; color: #666; }
.tip-box {
    background: #fffbe6;
    border-left: 4px solid #f39c12;
    padding: 1rem 1.2rem;
    border-radius: 0 10px 10px 0;
    margin-top: 1rem;
    font-size: 0.9rem;
    color: #7d6608;
}
.stButton > button {
    background: #0A9396;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-weight: 700;
    font-size: 0.95rem;
    width: 100%;
}
.stButton > button:hover {
    background: #0D1B2A;
}
</style>
"""
st.markdown(css, unsafe_allow_html=True)


# Helpers
def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    tokens = text.split()
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)


@st.cache_resource
def load_model():
    path = "models/best_model.pkl"
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def heuristic_score(text):
    upper_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    excl_count  = text.count("!")
    word_count  = len(text.split())
    superlatives = ["best", "amazing", "perfect", "incredible", "outstanding",
                    "fantastic", "brilliant", "superb", "exceptional", "greatest"]
    sup_count = sum(text.lower().count(w) for w in superlatives)
    return {
        "caps_ratio"  : round(upper_ratio * 100, 1),
        "exclamations": excl_count,
        "word_count"  : word_count,
        "superlatives": sup_count,
    }


def gauge_chart(confidence, label):
    fig, ax = plt.subplots(figsize=(4, 2.2), subplot_kw={"projection": "polar"})
    theta = np.linspace(0, np.pi, 200)
    ax.plot(theta, [1] * 200, color="#e0e4f5", linewidth=10, solid_capstyle="round")
    fill_end = int(confidence * 200)
    color = "#e74c3c" if label == "Fake" else "#2ecc71"
    ax.plot(theta[:fill_end], [1] * fill_end, color=color, linewidth=10, solid_capstyle="round")
    ax.set_ylim(0, 1.5)
    ax.set_theta_zero_location("W")
    ax.set_theta_direction(-1)
    ax.axis("off")
    ax.text(np.pi / 2, 0.2, f"{confidence*100:.1f}%", ha="center", va="center",
            fontsize=18, fontweight="bold", color=color)
    ax.text(np.pi / 2, -0.35, "Confidence", ha="center", va="center",
            fontsize=9, color="#666")
    fig.patch.set_facecolor("none")
    return fig


# Sidebar
with st.sidebar:
    st.markdown("### About")
    st.write("This tool uses Machine Learning + NLP to classify product reviews as Fake or Genuine.")
    st.divider()
    st.markdown("### How It Works")
    st.markdown("""
1. Preprocess - lowercase, remove punctuation, stopwords, lemmatize
2. TF-IDF - extract text features (unigrams + bigrams)
3. ML Model - classify with the best trained model
4. Explain - heuristic signals for transparency
    """)
    st.divider()
    st.markdown("### Models Trained")
    st.markdown("""
- Logistic Regression
- Naive Bayes
- SVM (LinearSVC)
    """)
    st.divider()
    st.caption("Built as a college mini project - Python + Streamlit")


# Header
st.markdown("""
<div class="main-header">
  <h1>Fake Review Detection System</h1>
  <p>NLP-powered classifier to identify deceptive product reviews using Machine Learning</p>
</div>
""", unsafe_allow_html=True)


# Tabs
tab1, tab2, tab3 = st.tabs(["Classify Review", "Model Analytics", "How It Works"])


# TAB 1: CLASSIFY
with tab1:
    model = load_model()
    if model is None:
        st.error("No trained model found. Please run python train_model.py first.")
        st.stop()

    col_input, col_result = st.columns([1.1, 0.9], gap="large")

    with col_input:
        st.markdown("#### Enter a Product Review")

        input_mode = st.radio(
            "Input mode:",
            ["Use a sample review", "Type my own review"],
            horizontal=True,
        )

        examples = {
            "-- choose a sample --": "",
            "Genuine (positive)": "I purchased this item two weeks ago and it works exactly as described. The build quality is solid and delivery was fast. Minor packaging issue but overall happy with the purchase.",
            "Fake (over-the-top)": "ABSOLUTELY THE BEST PRODUCT EVER CREATED!!! UNBELIEVABLE QUALITY!!! MY WHOLE FAMILY BOUGHT 5 EACH!!! PERFECT PERFECT PERFECT!!!",
            "Genuine (mixed)": "Decent product for the price. Setup took longer than expected and the instructions could be clearer. Performance has been consistent so far. Would recommend for basic use.",
            "Fake (suspicious)": "WOW! Changed my life completely! Every single person on earth must buy this immediately! OUTSTANDING BEYOND BELIEF! Five stars is not enough!!!",
        }

        if input_mode == "Use a sample review":
            choice = st.selectbox(
                "Choose a sample review:",
                list(examples.keys()),
                label_visibility="visible",
            )
            prefill = examples[choice]
            review_input = st.text_area(
                "Selected review:",
                value=prefill,
                height=160,
                placeholder="Select a sample above to populate this box...",
                label_visibility="visible",
            )
        else:
            st.info("Type any product review below and click Detect Review.")
            review_input = st.text_area(
                "Enter your review:",
                value="",
                height=160,
                placeholder="e.g. This product stopped working after 2 days. Very disappointed with the quality...",
                label_visibility="visible",
            )

        detect_btn = st.button("Detect Review", use_container_width=True)

    with col_result:
        st.markdown("#### Detection Result")

        if detect_btn:
            if not review_input.strip():
                st.warning("Please enter a review to classify.")
            else:
                clean = preprocess_text(review_input)
                prediction = model.predict([clean])[0]
                label = "Fake" if prediction == 1 else "Genuine"

                try:
                    proba = model.predict_proba([clean])[0]
                    confidence = proba[prediction]
                except AttributeError:
                    df_val = model.decision_function([clean])[0]
                    confidence = 1 / (1 + np.exp(-abs(df_val)))

                card_class = "fake-card" if label == "Fake" else "genuine-card"
                icon = "FAKE" if label == "Fake" else "GENUINE"
                st.markdown(
                    f'<div class="result-card {card_class}">This review appears to be {icon}</div>',
                    unsafe_allow_html=True
                )

                st.pyplot(gauge_chart(confidence, label))

                signals = heuristic_score(review_input)
                st.markdown("**Text Signals**")
                c1, c2, c3, c4 = st.columns(4)
                for col, (val, lbl) in zip(
                    [c1, c2, c3, c4],
                    [
                        (signals["caps_ratio"],   "CAPS %"),
                        (signals["exclamations"], "Exclamations"),
                        (signals["word_count"],   "Word Count"),
                        (signals["superlatives"], "Superlatives"),
                    ],
                ):
                    with col:
                        st.markdown(
                            f'<div class="metric-box"><h3>{val}</h3><p>{lbl}</p></div>',
                            unsafe_allow_html=True
                        )

                st.markdown(
                    '<div class="tip-box"><b>Tip:</b> Fake reviews often use ALL-CAPS, excessive exclamation marks, extreme superlatives, and very high confidence scores.</div>',
                    unsafe_allow_html=True
                )
        else:
            st.info("Enter a review and click Detect Review to see the result.")


# TAB 2: ANALYTICS
with tab2:
    st.markdown("#### Training and Evaluation Results")

    plots_dir = "static/plots"
    plot_files = {
        "Class Distribution":        f"{plots_dir}/class_distribution.png",
        "Model Accuracy Comparison":  f"{plots_dir}/model_comparison.png",
        "Confusion Matrices":         f"{plots_dir}/confusion_matrices.png",
        "Review Length Distribution": f"{plots_dir}/length_distribution.png",
    }

    has_plots = all(os.path.exists(p) for p in plot_files.values())

    if has_plots:
        r1c1, r1c2 = st.columns(2)
        r2c1, r2c2 = st.columns(2)
        for col, (title, path) in zip([r1c1, r1c2, r2c1, r2c2], plot_files.items()):
            with col:
                st.markdown(f"**{title}**")
                st.image(path, use_container_width=True)
    else:
        st.warning("Plots not found. Run python train_model.py to generate them.")

    st.divider()
    results_csv = "models/results_summary.csv"
    if os.path.exists(results_csv):
        df_res = pd.read_csv(results_csv)
        st.markdown("#### Model Leaderboard")
        st.dataframe(df_res.style.highlight_max(subset=["Test Accuracy"], color="#d4edda"), use_container_width=True)
    else:
        st.info("Run training first to see the leaderboard.")


# TAB 3: HOW IT WORKS
with tab3:
    st.markdown("#### System Architecture")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
**1. Data Collection**

A synthetic labelled dataset of genuine and fake reviews is generated, capturing realistic patterns in both categories.

**2. Text Preprocessing**
- Convert to lowercase
- Remove punctuation and digits
- Remove English stopwords
- Lemmatize tokens (WordNet)

**3. Feature Extraction (TF-IDF)**

TF-IDF converts cleaned text into numerical vectors. Bigrams are included to capture phrase-level patterns.
        """)
    with col_b:
        st.markdown("""
**4. Model Training**

Three classifiers are trained and compared:
- Logistic Regression - interpretable, strong baseline
- Naive Bayes - fast, works well on sparse text
- SVM (LinearSVC) - high-margin, excels on text

**5. Evaluation**

Each model is evaluated on:
- Held-out test accuracy
- 5-fold cross-validation
- Confusion matrix
- Classification report (precision, recall, F1)

**6. Deployment**

The best model is saved with joblib and served via this Streamlit app.
        """)

    st.divider()
    st.markdown("#### Key Signals of Fake Reviews")
    signals_data = pd.DataFrame({
        "Signal": ["Excessive CAPS", "Exclamation marks", "Superlatives", "Short vague text", "Repeat purchases"],
        "Description": [
            "Fake reviews use shouting to seem emphatic",
            "Over-excitement to seem enthusiastic",
            "Words like BEST, PERFECT, AMAZING overused",
            "Generic praise without specific details",
            "Bought 10 of them - often fabricated",
        ],
        "Fake Weight": ["High", "High", "High", "Medium", "Medium"],
    })
    st.dataframe(signals_data, use_container_width=True, hide_index=True)
