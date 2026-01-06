from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# IMPORTANT FIX: explicitly define templates & static folders
app = Flask(
    __name__,
    template_folder="templates",
    static_folder="Static"
)

# Load dataset
df = pd.read_csv("Dataset/Housing.csv")

X = df[['area', 'bedrooms', 'bathrooms', 'stories']]
y = df['price']

# Train model
model = LinearRegression()
model.fit(X, y)

# Home route
@app.route("/")
def home():
    return render_template("index.html")

# Prediction API
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    area = float(data["area"])
    bedrooms = int(data["bedrooms"])
    bathrooms = int(data["bathrooms"])
    stories = int(data["stories"])

    prediction = model.predict([[area, bedrooms, bathrooms, stories]])[0]

    return jsonify({
        "prediction": f"₹ {prediction:,.2f}"
    })

# Run app
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
