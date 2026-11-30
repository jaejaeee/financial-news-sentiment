# Financial News Sentiment Classifier

Classifies sentences from financial news as **positive, neutral or negative**. It compares a general-purpose
lexicon (VADER) against four trained models, including a **TF-IDF + VADER hybrid**. The project extends my
final-year NLP research on social-media sentiment to the finance domain.

**Stack:** Python, scikit-learn, VADER, pandas, Matplotlib, joblib, pytest

## Results (held-out 20% test set)

3,448 sentences (neutral 62%, positive 26%, negative 12%).

| Model | 5-fold CV macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|
| VADER (no training) | — (no training) | 0.518 | 57.5% |
| Naive Bayes | 0.734 ± 0.017 | 0.772 | 83.0% |
| Logistic Regression | 0.799 ± 0.019 | 0.821 | 86.5% |
| Linear SVM | 0.807 ± 0.011 | 0.819 | 86.8% |
| **VADER + Logistic Regression** | 0.820 ± 0.013 | 0.850 | 88.1% |

The best model is the **VADER + Logistic Regression** hybrid, chosen by CV score. It is the same hybrid idea as my final-year project.
VADER is weak on its own, but its scores add signal when used as extra features inside a trained model.
The full per-class report is in [`reports/classification_report.txt`](reports/classification_report.txt).

| Model comparison | Confusion matrix (best model) |
|---|---|
| ![](reports/figures/model_comparison.png) | ![](reports/figures/confusion_matrix.png) |

![Top words](reports/figures/top_words.png)

**Key finding:** VADER was built for social media and has no finance context. For example, "costs fell" is good
news but "sales fell" is bad news. Models trained on finance text are far more accurate.

## What the project does

1. [`src/data.py`](src/data.py) loads the Financial PhraseBank (the sentences where ≥75% of annotators
   agreed). It handles the Latin-1 file encoding and removes duplicate sentences.
2. [`src/train.py`](src/train.py) compares five approaches:
   - VADER on its own, with no training (the baseline).
   - Complement Naive Bayes, Logistic Regression and Linear SVM, each on TF-IDF word and bigram features with class balancing.
   - A VADER + Logistic Regression hybrid: TF-IDF features plus VADER scores, built with a custom scikit-learn transformer.

   Each model gets 5-fold cross-validated **macro-F1**. The winner is chosen **by CV score, not by test score**.
3. [`src/predict.py`](src/predict.py) is a command-line tool that scores new headlines with the saved model.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# download the dataset
curl -L -o data/fpb.zip https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip
unzip data/fpb.zip -d data && rm data/fpb.zip

python -m src.train            # trains, evaluates, saves models/best_model.joblib
python -m pytest -q
python -m src.predict "Maybank quarterly profit rises 12% on higher loan growth"
```

## Next steps

- Fine-tune FinBERT (a transformer trained on financial text).
- Add the Loughran-McDonald finance dictionary as features.
- Test whether daily news sentiment predicts next-day stock returns.

## Data

Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting
semantic orientations in economic texts.* JASIST. Licence: CC BY-NC-SA 3.0 (the dataset is not redistributed
in this repo).
