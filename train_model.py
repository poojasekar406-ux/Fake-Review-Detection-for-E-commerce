"""
Fake Review Detection System
Train and evaluate multiple ML models, save the best one.
"""

import os
import re
import string
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

warnings.filterwarnings("ignore")

# ─── NLTK Downloads ──────────────────────────────────────────────────────────
for pkg in ["stopwords", "wordnet", "omw-1.4", "punkt"]:
    nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


# ─── Text Preprocessing ──────────────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """Lowercase → remove punctuation → remove stopwords → lemmatize."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    tokens = text.split()
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)


# ─── Synthetic Dataset ───────────────────────────────────────────────────────
def generate_dataset(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Generate a labelled dataset of genuine (0) and fake (1) reviews."""
    rng = np.random.default_rng(seed)

    genuine_templates = [
        "I bought this product last month and it works exactly as described. Very happy with the quality.",
        "The delivery was on time and the packaging was intact. Product quality matches the description.",
        "Used this for three weeks now. Some minor issues but overall solid value for money.",
        "Good product, arrived quickly. Instructions were clear and setup was straightforward.",
        "After using for a month I can say the quality is decent. Would recommend for casual use.",
        "Satisfied with the purchase. Build quality feels durable and it functions as advertised.",
        "Decent product for the price. Customer support was helpful when I had a question.",
        "Works as expected. Nothing extraordinary but gets the job done reliably.",
        "The item looks and feels exactly like the photos. Performance has been consistent.",
        "Great purchase overall. A few small flaws but nothing that affects usability.",
    ]

    fake_templates = [
        "ABSOLUTELY AMAZING!!! BEST PRODUCT EVER MADE IN THE HISTORY OF THE UNIVERSE!!!",
        "WOW WOW WOW! This changed my life completely! Every single person must buy this NOW!",
        "PERFECT PERFECT PERFECT! Five stars is not enough!! HUNDRED STARS!!!",
        "This is the GREATEST thing I have ever purchased! UNBELIEVABLE quality! BUY IT NOW!",
        "OUTSTANDING! My whole family loves it! We bought ten of them already! AMAZING DEAL!",
        "I cannot believe how incredible this is! BEST SELLER for a reason! DO NOT HESITATE!",
        "LOVE LOVE LOVE this product so much! Changed everything for me! HIGHLY RECOMMEND!!!",
        "Beyond perfect! Superior to every competitor! Nothing compares! MUST HAVE ITEM!",
        "Exceeded every expectation imaginable! Absolutely flawless! Will buy again and again!!!",
        "SPECTACULAR product! Every feature works perfectly! This seller deserves 1000 stars!!!",
    ]

    records = []
    for _ in range(n // 2):
        tmpl = rng.choice(genuine_templates)
        noise = " ".join(rng.choice(["good", "fine", "okay", "decent", "solid",
                                      "reliable", "useful", "fair", "nice", "average"],
                                     size=rng.integers(0, 4)))
        records.append({"review": tmpl + " " + noise, "label": 0})

    for _ in range(n // 2):
        tmpl = rng.choice(fake_templates)
        noise = " ".join(rng.choice(["amazing", "incredible", "fantastic", "superb",
                                      "wonderful", "excellent", "perfect", "brilliant"],
                                     size=rng.integers(0, 4)))
        records.append({"review": tmpl + " " + noise, "label": 1})

    df = pd.DataFrame(records).sample(frac=1, random_state=seed).reset_index(drop=True)
    df["label_name"] = df["label"].map({0: "Genuine", 1: "Fake"})
    return df


# ─── Model Training & Evaluation ─────────────────────────────────────────────
def build_pipelines() -> dict:
    tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
    return {
        "Logistic Regression": Pipeline([
            ("tfidf", tfidf),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]),
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", MultinomialNB(alpha=0.1)),
        ]),
        "SVM": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LinearSVC(max_iter=2000, C=1.0, random_state=42)),
        ]),
    }


def evaluate_models(pipelines, X_train, X_test, y_train, y_test):
    results = {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
        results[name] = {
            "pipeline": pipe,
            "accuracy": accuracy_score(y_test, y_pred),
            "cv_mean": cv.mean(),
            "cv_std": cv.std(),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "report": classification_report(y_test, y_pred, target_names=["Genuine", "Fake"]),
            "y_pred": y_pred,
        }
        print(f"\n{'='*50}")
        print(f"  {name}")
        print(f"{'='*50}")
        print(f"  Test Accuracy : {results[name]['accuracy']:.4f}")
        print(f"  CV Accuracy   : {cv.mean():.4f} ± {cv.std():.4f}")
        print(f"\n{results[name]['report']}")
    return results


# ─── Visualisations ───────────────────────────────────────────────────────────
def save_visualisations(results, df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    palette = {"Genuine": "#2ecc71", "Fake": "#e74c3c"}

    # 1 – Class distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = df["label_name"].value_counts()
    bars = ax.bar(counts.index, counts.values,
                  color=[palette[c] for c in counts.index], edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(val), ha="center", fontweight="bold", fontsize=12)
    ax.set_title("Class Distribution", fontsize=15, fontweight="bold", pad=12)
    ax.set_ylabel("Count"); ax.set_xlabel("Review Type")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/class_distribution.png", dpi=150)
    plt.close()

    # 2 – Model accuracy comparison
    names = list(results.keys())
    accs = [results[n]["accuracy"] for n in names]
    cv_means = [results[n]["cv_mean"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - 0.2, accs, 0.35, label="Test Accuracy", color="#3498db", alpha=0.9)
    bars2 = ax.bar(x + 0.2, cv_means, 0.35, label="CV Accuracy", color="#9b59b6", alpha=0.9)
    for b in list(bars1) + list(bars2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002,
                f"{b.get_height():.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0.7, 1.05); ax.set_ylabel("Accuracy"); ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/model_comparison.png", dpi=150)
    plt.close()

    # 3 – Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (name, res) in zip(axes, results.items()):
        cm = res["confusion_matrix"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Genuine", "Fake"], yticklabels=["Genuine", "Fake"],
                    linewidths=0.5, cbar=False)
        ax.set_title(f"{name}\nAcc: {res['accuracy']:.3f}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.suptitle("Confusion Matrices", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4 – Review length distribution
    df["review_length"] = df["review"].apply(lambda x: len(x.split()))
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, color in palette.items():
        subset = df[df["label_name"] == label]["review_length"]
        ax.hist(subset, bins=30, alpha=0.6, label=label, color=color, edgecolor="white")
    ax.set_title("Review Length Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Word Count"); ax.set_ylabel("Frequency"); ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/length_distribution.png", dpi=150)
    plt.close()

    print(f"\n✅  Saved 4 visualisations to '{output_dir}/'")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("🔍  Fake Review Detection System – Model Training\n")

    df = generate_dataset(n=1500)
    print(f"Dataset: {len(df)} samples  |  Fake: {df['label'].sum()}  |  Genuine: {(df['label']==0).sum()}")

    df["clean_review"] = df["review"].apply(preprocess_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    pipelines = build_pipelines()
    results = evaluate_models(pipelines, X_train, X_test, y_train, y_test)

    best_name = max(results, key=lambda n: results[n]["accuracy"])
    best_pipe = results[best_name]["pipeline"]
    print(f"\n🏆  Best model: {best_name}  (accuracy={results[best_name]['accuracy']:.4f})")

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_pipe, "models/best_model.pkl")
    print("💾  Saved to models/best_model.pkl")

    save_visualisations(results, df, "static/plots")

    # Save summary CSV
    summary = pd.DataFrame([
        {"Model": n, "Test Accuracy": f"{r['accuracy']:.4f}", "CV Accuracy": f"{r['cv_mean']:.4f} ± {r['cv_std']:.4f}"}
        for n, r in results.items()
    ])
    summary.to_csv("models/results_summary.csv", index=False)
    print("📊  Results saved to models/results_summary.csv")


if __name__ == "__main__":
    main()
