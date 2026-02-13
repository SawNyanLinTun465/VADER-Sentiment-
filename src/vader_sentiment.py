import argparse
import os
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer


def ensure_vader_lexicon():
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon")


def label_from_compound(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def run(input_path: str, output_path: str):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)
    if "text" not in df.columns:
        raise ValueError("CSV must contain a 'text' column.")

    ensure_vader_lexicon()
    sia = SentimentIntensityAnalyzer()

    scores = df["text"].fillna("").apply(sia.polarity_scores)
    scores_df = pd.DataFrame(list(scores))

    out = pd.concat([df, scores_df], axis=1)
    out["label"] = out["compound"].apply(label_from_compound)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out.to_csv(output_path, index=False)

    print("Saved:", output_path)
    print("\nLabel counts:")
    print(out["label"].value_counts())


def main():
    parser = argparse.ArgumentParser(description="Run VADER sentiment analysis on a CSV file.")
    parser.add_argument("--input", default="data/test_dataset.csv", help="Path to input CSV (must have 'text' column)")
    parser.add_argument("--output", default="data/results.csv", help="Path to output CSV")

    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
