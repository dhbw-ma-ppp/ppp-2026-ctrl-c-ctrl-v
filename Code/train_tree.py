import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score


"""
This Code trains a CatBoost model that predicts the arrival delay and sorts it
into 4 groups (<15min, 15-30min, 30-60min, >60min).
"""

data = pd.read_csv("data/data.csv", sep=";").dropna()

y = pd.cut(
    data["arr delay"],
    bins=[-float("inf"), 15, 30, 60, float("inf")],
    labels=["< 15 min", "15-30 min", "30-60 min", "> 60 min"],
    right=False,
).astype(str)

X = data[["month", "day", "airline", "origin", "dest", "dep time", "dep delay", "distance"]]

train = data["day"] <= 26
test = data["day"] >= 27

X_train = X[train]
y_train = y[train]
X_test = X[test]
y_test = y[test]

model = CatBoostClassifier(iterations=200, random_seed=42, verbose=False)
model.fit(X_train, y_train, cat_features=["airline", "origin", "dest"])

predictions = model.predict(X_test).flatten()

print("CatBoost:", accuracy_score(y_test, predictions))

all_predictions = model.predict(X).flatten()

for gruppe in model.classes_:
    anzahl = (all_predictions == gruppe).sum()
    print(anzahl, "Flüge: Vorhersage", gruppe)
