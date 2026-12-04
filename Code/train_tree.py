import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score
from Reading_file import load_data
from Reading_file import train_test

"""
This Code trains a CatBoost model that predicts the arrival delay and sorts it
into 6 groups (<5min, 5-10min, 10-15min, 15-30min, 30-60min, >60min).
"""

y = pd.cut(
    load_data()["arr delay"],
    bins=[-float("inf"), 5, 10, 15, 30, 60, float("inf")],
    labels=["< 5 min", "5-10 min", "10-15 min", "15-30 min", "30-60 min", "> 60 min"],
    right=False,
).astype(str)

X = load_data()[["month", "day", "airline", "origin", "dest", "dep time", "distance"]]

train, test = train_test(load_data())
X_train = X[train]
y_train = y[train]
X_test = X[test]
y_test = y[test]

model = CatBoostClassifier(iterations=200, random_seed=42, verbose=False)
model.fit(X_train, y_train, cat_features=["airline", "origin", "dest"])

predictions = model.predict(X_test).flatten()

print("CatBoost:", accuracy_score(y_test, predictions))

all_predictions = model.predict(X).flatten()

for group in model.classes_:
    anzahl = (all_predictions == group).sum()
    real = y_test == group
    correct = (predictions[real] == group).sum()
    percent = round(correct / real.sum() * 100, 1)
    print(anzahl, "Flights: Prediction:", group, "- correct:", percent, "%")
