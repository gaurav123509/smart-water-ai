from flask import Flask, render_template, request, jsonify
import os
import pickle
import numpy as np

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "water_model.pkl")


def load_model():
    """Try to load ML model, else use simple rule-based model."""
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                print("Loading ML model from water_model.pkl ...")
                return pickle.load(f)
        except Exception as e:
            print("Could not load water_model.pkl, using DummyModel instead:", e)

    # Fallback dummy model
    class DummyModel:
        def predict(self, X):
            # X: [[required, supply, rainfall, temp, humidity]]
            out = []
            for row in X:
                required, supply, rainfall, temp, humidity = row
                if supply < required:
                    out.append("Yes")   # shortage
                else:
                    out.append("No")    # no shortage
            return out

    print("Using DummyModel (rule-based).")
    return DummyModel()


model = load_model()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    try:
        required = float(data.get("required", 0))
        supply = float(data.get("supply", 0))
        rainfall = float(data.get("rainfall", 0))
        temp = float(data.get("temp", 0))
        humidity = float(data.get("humidity", 0))

        arr = np.array([[required, supply, rainfall, temp, humidity]], dtype=float)
        pred_raw = model.predict(arr)[0]
        pred = str(pred_raw)

        return jsonify({"prediction": pred}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
