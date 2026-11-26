from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os

app = Flask(__name__)
CORS(app)

# Load trained ML model
MODEL_PATH = os.path.join("model", "spam_model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found! First run train_model.py"
    )

model = joblib.load(MODEL_PATH)


@app.route("/")
def home():
    return jsonify({
        "message": "MailGuard Backend is Running!"
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}
        message = data.get("message", "").strip()

        if not message:
            return jsonify({
                "error": "Please enter an email message"
            }), 400

        prediction = model.predict([message])[0]

        if int(prediction) == 1:
            result = "SPAM"
        else:
            result = "NOT SPAM"

        return jsonify({
            "message": message,
            "prediction": result
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)