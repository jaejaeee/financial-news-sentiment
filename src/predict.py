"""Score new headlines with the saved model.

Examples
  python -m src.predict "Maybank quarterly profit rises 12% on higher loan growth"
  python -m src.predict --file headlines.txt      (one headline per line)
"""
import argparse
import sys

import joblib

from src.train import MODEL_FILE, VaderFeatures  # noqa: F401  (needed to unpickle the hybrid model)


def predict(texts: list[str]) -> list[str]:
    model = joblib.load(MODEL_FILE)
    return list(model.predict(texts))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Financial news sentiment")
    ap.add_argument("text", nargs="*", help="headline(s) to score")
    ap.add_argument("--file", help="text file with one headline per line")
    args = ap.parse_args(argv)
    texts = list(args.text)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            texts += [line.strip() for line in f if line.strip()]
    if not texts:
        ap.print_help()
        sys.exit(1)
    for t, label in zip(texts, predict(texts)):
        print(f"{label:>8}  |  {t}")


if __name__ == "__main__":
    main()
