# pip install flask

from flask import Flask, request, jsonify
import joblib
import pandas as pd

# Create Flask application
app = Flask(__name__)

# Load our already trained ML model
model = joblib.load("model.pkl")


# @app.route("/") defines the URL of our home page
# When someone opens the base URL, this function will execute
@app.route("/")
def home():

    # Return a simple message to check whether the API is running
    return "ML Prediction API is Running!"


# @app.route("/predict") creates a prediction endpoint
# methods=["POST"] means this route accepts POST requests
@app.route("/predict", methods=["POST"])
def predict():

    # Get JSON data sent by the user
    data = request.get_json()

    # Extract study hours from the received data
    hours = data["hours"]

    # Convert input into a Pandas DataFrame
    input_data = pd.DataFrame({
        "hours": [hours]
    })

    # Use the trained ML model to predict marks
    prediction = model.predict(input_data)

    # Return the predicted marks in JSON format
    return jsonify({
        "predicted_marks": float(prediction[0])
    })


# This condition checks whether this file is running directly
if __name__ == "__main__":

    # Start the Flask development server
    app.run(debug=True)
