import re
import argparse
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

import joblib


def clean_text(s: str) -> str:
    """Minimal cleaning: lower + remove extra whitespace."""
    s = str(s).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_data(csv_path: str, text_col: str, label_col: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"CSV must contain columns: '{text_col}' and '{label_col}'. Found: {list(df.columns)}")
    df = df[[text_col, label_col]].dropna()
    df[text_col] = df[text_col].apply(clean_text)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to CSV file")
    parser.add_argument("--text_col", default="text", help="Text column name")
    parser.add_argument("--label_col", default="label", help="Label column name (spam/ham or 1/0)")
    parser.add_argument("--model_out", default="model.joblib", help="Where to save the trained model")
    args = parser.parse_args()

    df = load_data(args.csv, args.text_col, args.label_col)

    X = df[args.text_col].values
    y = df[args.label_col].values


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    
    clf = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=30000,
            ngram_range=(1, 2),
            min_df=2
        )),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced"  
        ))
    ])

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))

    joblib.dump(clf, args.model_out)
    print(f"\nSaved model to: {args.model_out}")


if __name__ == "__main__":
    main()
