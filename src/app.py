from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# load model
with open("../model/rf_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return "Welcome to Restaurant Rating Prediction API"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = np.array(list(data.values())).reshape(1, -1)

    prediction = model.predict(features)

    return jsonify({
    "predicted_rating": float(prediction[0])
})

if __name__ == "__main__":
    app.run(debug=True)
