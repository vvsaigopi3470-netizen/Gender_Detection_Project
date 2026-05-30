# train_model.py

import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

data = pd.read_csv("names_dataset.csv")

X = data["Name"]
y = data["Gender"]

encoder = LabelEncoder()
y = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = Pipeline([
    ("vectorizer", CountVectorizer(analyzer="char")),
    ("classifier", MultinomialNB())
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", round(accuracy*100,2), "%")

joblib.dump(model, "models/gender_model.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")

print("Model Saved Successfully")