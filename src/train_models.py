
import joblib
import os
import sys

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.build_features import (
    load_and_prepare_data,
    split_data,
    build_tfidf_features,
    save_vectorizer
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../saved_models")


def train_naive_bayes(X_train, y_train):

    print("Training Naive Bayes...")
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train, y_train)
    print("Naive Bayes trained.")
    return model


def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(
        max_iter=1000,
        class_weight={0: 1, 1: 3},   # was "balanced" — manually force spam to weigh 3x more
        solver="lbfgs",
        C=0.5                         # was 1.0 — stronger regularization, less overfitting to ham
    )
    model.fit(X_train, y_train)
    print("Logistic Regression trained.")
    return model
def save_model(model, name):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, f"{name}.joblib")
    joblib.dump(model, path)
    print(f"Model saved: {path}")
    return path


if __name__ == "__main__":

    df = load_and_prepare_data()
    X_train_text, X_test_text, y_train, y_test = split_data(df)

    X_train, X_test, tfidf_vec = build_tfidf_features(X_train_text, X_test_text)
    save_vectorizer(tfidf_vec, "tfidf_vectorizer")

    nb_model = train_naive_bayes(X_train, y_train)
    save_model(nb_model, "naive_bayes_model")

    lr_model = train_logistic_regression(X_train, y_train)
    save_model(lr_model, "logistic_regression_model")

    print("\nAll models trained and saved to saved_models/")
    print("Run evaluate_models.py next to see how they perform.")