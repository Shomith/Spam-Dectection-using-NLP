"""
Standalone inference script for the trained spam classifier.

Usage:
    python predict.py "Congratulations! You've won a free prize, call now!"
    python predict.py --file messages.txt

Requires spam_classifier_pipeline.joblib (produced by spam_detection.ipynb, section 9)
to be present in the same directory.
"""

import argparse
import string
import sys

import joblib
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))

MODEL_PATH = "spam_classifier_pipeline.joblib"


def text_process(message: str) -> list[str]:
    """Remove punctuation and stopwords, return a list of cleaned tokens.

    NOTE: This must stay identical to the version used in spam_detection.ipynb —
    the saved pipeline references this function by name when unpickling.
    """
    no_punc = "".join(ch for ch in message if ch not in string.punctuation)
    return [word for word in no_punc.split() if word.lower() not in STOPWORDS]


def load_model(path: str = MODEL_PATH):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        sys.exit(
            f"Could not find '{path}'. Run spam_detection.ipynb first to train "
            "and save the model."
        )


def predict(pipeline, messages: list[str]) -> list[str]:
    labels = {0: "ham", 1: "spam"}
    preds = pipeline.predict(messages)
    return [labels[p] for p in preds]


def main():
    parser = argparse.ArgumentParser(description="Classify SMS messages as spam or ham.")
    parser.add_argument("message", nargs="?", help="A single message to classify.")
    parser.add_argument("--file", help="Path to a text file with one message per line.")
    args = parser.parse_args()

    if not args.message and not args.file:
        parser.error("Provide a message as an argument, or a file with --file.")

    pipeline = load_model()

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            messages = [line.strip() for line in f if line.strip()]
    else:
        messages = [args.message]

    for msg, label in zip(messages, predict(pipeline, messages)):
        print(f"[{label.upper():4}] {msg}")


if __name__ == "__main__":
    main()
