"""Load the Financial PhraseBank (Malo et al., 2014).

~4,800 English sentences from financial news, each labelled positive / neutral / negative
by 5-8 annotators with finance backgrounds. We use the subset where at least 75% agreed.
Licence: CC BY-NC-SA 3.0 (non-commercial). Download: see README.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "FinancialPhraseBank-v1.0"
LABELS = ["negative", "neutral", "positive"]


def load(agreement: str = "75Agree") -> pd.DataFrame:
    path = DATA_DIR / f"Sentences_{agreement}.txt"
    rows = []
    # File is Latin-1 encoded; each line is "sentence@label"
    for line in path.read_text(encoding="latin-1").splitlines():
        if "@" not in line:
            continue
        text, label = line.rsplit("@", 1)
        rows.append({"text": text.strip(), "label": label.strip()})
    df = pd.DataFrame(rows).drop_duplicates("text").reset_index(drop=True)
    return df[df["label"].isin(LABELS)]


if __name__ == "__main__":
    d = load()
    print(len(d))
    print(d["label"].value_counts(normalize=True).round(3))
