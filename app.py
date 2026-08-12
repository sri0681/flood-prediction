import utils.transport
import utils.session
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("model/flood_model.pkl")


# Features must be in the same order
# used during model training
features = [
    "Latitude",
    "Longitude",
    "time",
    "Rainfall",
    "Elevation",
    "Slope",
    "distance"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get values from HTML form
    latitude = float(request.form["latitude"])
    longitude = float(request.form["longitude"])
    time = int(request.form["time"])
    rainfall = float(request.form["rainfall"])
    elevation = float(request.form["elevation"])
    slope = float(request.form["slope"])
    distance = float(request.form["distance"])

    # Create input DataFrame
    input_data = pd.DataFrame(
        [[
            latitude,
            longitude,
            time,
            rainfall,
            elevation,
            slope,
            distance
        ]],
        columns=features
    )

    # Prediction
    prediction = model.predict(input_data)[0]

    # Probability of flood
    probability = model.predict_proba(input_data)[0][1]

    probability_percentage = round(
        probability * 100,
        2
    )

    if prediction == 1:
        result = "High Flood Risk"
    else:
        result = "Low Flood Risk"

    return render_template(
        "index.html",
        prediction=result,
        probability=probability_percentage
    )


if __name__ == "__main__":
    app.run(debug=True)