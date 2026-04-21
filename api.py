from flask import Flask, request, jsonify
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.predict import predict_message, load_saved_model, load_saved_vectorizer

app = Flask(__name__)

# Load model once at startup
model = load_saved_model()
vectorizer = load_saved_vectorizer()


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if not data or "message" not in data:
        return jsonify({"error": "Provide a 'message' field"}), 400

    message = data["message"].strip()
    if not message:
        return jsonify({"error": "Message cannot be empty"}), 400

    result = predict_message(message, model=model, vectorizer=vectorizer)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5000)