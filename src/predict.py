
import joblib
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.clean_text import full_clean

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../saved_models")


def load_saved_model(model_name="logistic_regression_model"):
    path = os.path.join(MODELS_DIR, f"{model_name}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at {path}. Run train_models.py first.")
    return joblib.load(path)


def load_saved_vectorizer(vectorizer_name="tfidf_vectorizer"):
    path = os.path.join(MODELS_DIR, f"{vectorizer_name}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Vectorizer not found at {path}. Run train_models.py first.")
    return joblib.load(path)


def predict_message(message: str, model=None, vectorizer=None) -> dict:
    """
    Takes a raw message string and returns a prediction dictionary.
    Loads model + vectorizer from disk if not provided.
    """
    if model is None:
        model = load_saved_model()
    if vectorizer is None:
        vectorizer = load_saved_vectorizer()

    # Apply the same cleaning pipeline used during training
    cleaned = full_clean(message)

    # Transform into TF-IDF features
    features = vectorizer.transform([cleaned])

    # Predict the class (0 = ham, 1 = spam)
    prediction = model.predict(features)[0]

    # Get confidence probabilities
    probabilities = model.predict_proba(features)[0]
    spam_confidence = round(float(probabilities[1]) * 100, 2)
    ham_confidence  = round(float(probabilities[0]) * 100, 2)

    return {
        "original_message" : message,
        "cleaned_message"  : cleaned,
        "prediction"       : "spam" if prediction == 1 else "ham",
        "is_spam"          : bool(prediction == 1),
        "confidence"       : {
            "spam": f"{spam_confidence}%",
            "ham" : f"{ham_confidence}%"
        }
    }


if __name__ == "__main__":
    # Test it right from the terminal
    test_messages = [
        "WINNER! You've been selected for a FREE iPhone. Click now: http://fakewin.com",
        "Hey, are we still on for lunch tomorrow?",
        "URGENT: Your bank account has been compromised. Call 1800-SCAM now.",
        "Can you send me the meeting notes from yesterday?",
        "Congratulations! You won £500 in our weekly lottery. Claim ASAP!",
    ]

    print("Loading model and vectorizer...")
    model = load_saved_model()
    vectorizer = load_saved_vectorizer()

    print("\n" + "=" * 60)
    print("SPAM DETECTOR — TEST PREDICTIONS")
    print("=" * 60)

    for msg in test_messages:
        result = predict_message(msg, model, vectorizer)
        label = "🚨 SPAM" if result["is_spam"] else "✅ Authenic"
        print(f"\nMessage    : {result['original_message'][:70]}...")
        print(f"Prediction : {label}")
        print(f"Confidence : Spam={result['confidence']['spam']}  Ham={result['confidence']['ham']}")