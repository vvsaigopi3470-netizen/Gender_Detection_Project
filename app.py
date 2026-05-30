# app.py

from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("models/gender_model.pkl")
encoder = joblib.load("models/label_encoder.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    name = request.form['name']

    prediction = model.predict([name])

    gender = encoder.inverse_transform(prediction)

    return render_template(
        "result.html",
        name=name,
        gender=gender[0]
    )

if __name__ == "__main__":
    app.run(debug=True)