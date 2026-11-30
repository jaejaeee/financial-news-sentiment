"""Compare sentiment models on financial news and save the best one.

Models
1. VADER            - general-purpose social-media lexicon, no training (baseline)
2. Naive Bayes      - TF-IDF word/bigram features
3. Logistic Reg.    - TF-IDF features, class-balanced
4. Linear SVM       - TF-IDF features, class-balanced
5. VADER + LogReg   - hybrid: TF-IDF features plus VADER scores (same idea as my FYP)

Evaluation: stratified 80/20 split, macro-F1 (treats all 3 classes equally, important
because 'neutral' dominates), plus 5-fold cross-validation on the training set.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.data import LABELS, ROOT, load

SEED = 42
MODEL_FILE = ROOT / "models" / "best_model.joblib"
FIG = ROOT / "reports" / "figures"
_vader = SentimentIntensityAnalyzer()


def vader_label(text: str, band: float = 0.05) -> str:
    c = _vader.polarity_scores(text)["compound"]
    return "positive" if c >= band else "negative" if c <= -band else "neutral"


class VaderFeatures(BaseEstimator, TransformerMixin):
    """Turns each sentence into its 4 VADER scores so a classifier can use them."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = [[s["neg"], s["neu"], s["pos"], s["compound"]]
                for s in (_vader.polarity_scores(t) for t in X)]
        return csr_matrix(np.array(rows))


def tfidf():
    # Word unigrams + bigrams ("profit rose", "loss widened"); keep numbers and % signs
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w[\w.%]*\b")


def build_models():
    return {
        "Naive Bayes": make_pipeline(tfidf(), ComplementNB()),
        "Logistic Regression": make_pipeline(tfidf(), LogisticRegression(max_iter=3000, C=10, class_weight="balanced")),
        "Linear SVM": make_pipeline(tfidf(), LinearSVC(C=1.0, class_weight="balanced")),
        "VADER + Logistic Regression": make_pipeline(
            FeatureUnion([("tfidf", tfidf()), ("vader", VaderFeatures())]),
            LogisticRegression(max_iter=3000, C=10, class_weight="balanced")),
    }


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    df = load()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=SEED)
    print(f"{len(df)} sentences: train {len(X_train)}, test {len(X_test)}")

    results = {}
    vader_pred = [vader_label(t) for t in X_test]
    results["VADER (no training)"] = {
        "test_macro_f1": round(f1_score(y_test, vader_pred, average="macro"), 4),
        "test_accuracy": round(float(np.mean(np.array(vader_pred) == y_test.to_numpy())), 4),
    }

    fitted = {}
    for name, model in build_models().items():
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_macro")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name] = (model, pred)
        results[name] = {
            "cv_macro_f1_mean": round(cv.mean(), 4), "cv_macro_f1_std": round(cv.std(), 4),
            "test_macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
            "test_accuracy": round(float(np.mean(pred == y_test.to_numpy())), 4),
        }
        print(name, results[name])

    # Pick the best model by CROSS-VALIDATION score (not by test score, to stay honest)
    best_name = max(fitted, key=lambda n: results[n]["cv_macro_f1_mean"])
    best_model, best_pred = fitted[best_name]
    joblib.dump(best_model, MODEL_FILE)

    report = classification_report(y_test, best_pred, digits=3)
    print(f"\nBest: {best_name}\n{report}")
    summary = {"n_sentences": len(df), "label_share": df["label"].value_counts(normalize=True).round(3).to_dict(),
               "best_model": best_name, "results": results}
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "reports" / "classification_report.txt").write_text(f"{best_name}\n\n{report}")

    # Charts
    res = pd.Series({k: v["test_macro_f1"] for k, v in results.items()}).sort_values()
    plt.figure(figsize=(7, 4)); res.plot.barh(color=["#999999" if "VADER (" in k else "#1f4e79" for k in res.index])
    plt.xlabel("Macro-F1 on test set"); plt.title("Model comparison"); plt.xlim(0, 1); plt.tight_layout()
    plt.savefig(FIG / "model_comparison.png", dpi=150); plt.close()

    ConfusionMatrixDisplay.from_predictions(y_test, best_pred, labels=LABELS, cmap="Blues")
    plt.title(f"Confusion matrix: {best_name}"); plt.tight_layout()
    plt.savefig(FIG / "confusion_matrix.png", dpi=150); plt.close()

    # Most informative words for the logistic regression model
    lr = fitted["Logistic Regression"][0]
    vec, clf = lr.named_steps["tfidfvectorizer"], lr.named_steps["logisticregression"]
    words = np.array(vec.get_feature_names_out())
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, cls in zip(axes, clf.classes_):
        coefs = clf.coef_[list(clf.classes_).index(cls)]
        top = np.argsort(coefs)[-12:]
        ax.barh(words[top], coefs[top], color="#1f4e79"); ax.set_title(f"Top words: {cls}")
    plt.tight_layout(); plt.savefig(FIG / "top_words.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
