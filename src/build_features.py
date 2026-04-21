# build_features.py

import pandas as pd
import joblib
import os
import sys

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.clean_text import full_clean

DATASET_PATH = os.path.join(os.path.dirname(__file__), "../data/spam_ham_dataset.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "../saved_models")


def load_and_prepare_data():

    df = pd.read_csv(DATASET_PATH)

    if "Category" in df.columns and "Message" in df.columns:
        df = df.rename(columns={"Category": "label", "Message": "message"})
    elif "v1" in df.columns and "v2" in df.columns:
        df = df.rename(columns={"v1": "label", "v2": "message"})

    print(f"Loaded {len(df)} messages.")

    # Clean text
    print("Cleaning text... (this takes a few seconds)")
    df["cleaned"] = df["message"].astype(str).apply(full_clean)

    # Encode labels
    df["label_encoded"] = df["label"].map({"ham": 0, "spam": 1})

    return df


def split_data(df, test_size=0.2, random_state=42):
    X = df["cleaned"]
    y = df["label_encoded"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print(f"Training samples : {len(X_train)}")
    print(f"Test samples     : {len(X_test)}")
    return X_train, X_test, y_train, y_test


def build_bow_features(X_train, X_test, max_features=5000):
    vectorizer = CountVectorizer(max_features=max_features)

    X_train_bow = vectorizer.fit_transform(X_train)
    X_test_bow  = vectorizer.transform(X_test)

    print(f"BoW vocabulary size: {len(vectorizer.vocabulary_)}")
    return X_train_bow, X_test_bow, vectorizer


def build_tfidf_features(X_train, X_test, max_features=8000):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 3),
        analyzer="word",
        sublinear_tf=True,
        min_df=1,
        max_df=0.95
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)

    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    return X_train_tfidf, X_test_tfidf, vectorizer


def save_vectorizer(vectorizer, name="tfidf_vectorizer"):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, f"{name}.joblib")
    joblib.dump(vectorizer, path)
    print(f"Vectorizer saved: {path}")


if __name__ == "__main__":
    df = load_and_prepare_data()
    X_train, X_test, y_train, y_test = split_data(df)

    print("\n--- Bag of Words ---")
    X_train_bow, X_test_bow, bow_vec = build_bow_features(X_train, X_test)

    print("\n--- TF-IDF ---")
    X_train_tfidf, X_test_tfidf, tfidf_vec = build_tfidf_features(X_train, X_test)

    save_vectorizer(tfidf_vec, "tfidf_vectorizer")
    print("Feature building done.")